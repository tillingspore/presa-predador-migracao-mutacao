"""Execution and provenance for generated and externally supplied terrains."""
from datetime import datetime, timezone
import hashlib
import json
import math
import re
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
import uuid

from . import reproduction
from .telemetry import Telemetry

ROOT = Path(__file__).resolve().parents[1]


def read_metadata(directory):
    path = Path(directory)
    file = path / "ensemble.json" if (path / "ensemble.json").exists() else path / "experiment.json"
    value = json.loads(file.read_text())
    if not isinstance(value, dict) or value.get("schema") not in (1, 2, 3, 4):
        raise ValueError("Formato de experimento não suportado")
    return value


def identity(executable):
    result = subprocess.run([str(executable), "--build-info"], check=True,
                            capture_output=True, text=True)
    return json.loads(result.stdout)


def build(backend):
    targets = ["cpu", "cuda"] if backend == "all" else [backend]
    subprocess.run(["make", "-C", str(ROOT), *targets], check=True)


def executable_for_run(backend, explicit=None):
    if explicit:
        path = Path(explicit).resolve(strict=True)
        if not path.is_file():
            raise ValueError("Executável deve ser um arquivo")
        return path
    # Auto uses a CUDA build if already present; it does not install CUDA or force it.
    name = "pp-cuda" if backend == "cuda" or (backend == "auto" and (ROOT / "bin/pp-cuda").exists()) else "pp"
    target = f"bin/{name}"
    check = subprocess.run(["make", "-C", str(ROOT), "-q", target], capture_output=True)
    if check.returncode == 1:
        build("cuda" if name == "pp-cuda" else "cpu")
    elif check.returncode != 0:
        raise ValueError(check.stderr.decode(errors="replace"))
    return (ROOT / target).resolve(strict=True)


def executable_for_replay(metadata, explicit=None):
    if explicit:
        candidates = [Path(explicit).resolve(strict=True)]
    else:
        preferred = "pp-cuda" if metadata["simulation"]["backend"] == "cuda" else "pp"
        candidates = [ROOT / "bin" / preferred, ROOT / "bin" / ("pp" if preferred == "pp-cuda" else "pp-cuda")]
        candidates += sorted((ROOT / "bin/archive").glob("pp-*"))
    expected = metadata.get("build")
    for path in candidates:
        if not path.is_file():
            continue
        try:
            if expected is None or identity(path) == expected:
                return path.resolve()
        except (OSError, ValueError, subprocess.CalledProcessError):
            continue
    raise ValueError("Programa/bibliotecas diferem do original; não foi encontrado o mesmo programa/ambiente. "
                     "Informe --executable com o binário original; a repetição não recompila automaticamente.")


def sha256_file(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def configuration(args):
    names = ("size", "prey_death", "k", "predator_death", "predator_birth")
    if args.input:
        if any(getattr(args, name) is not None for name in names):
            raise ValueError("Use --input ou os parâmetros biológicos explícitos, sem misturar os dois")
        lines = args.input.read_text().splitlines()
        if len(lines) != 7 or any(not line.strip() for line in lines):
            raise ValueError("A configuração requer exatamente 7 linhas; psmall/v não existem neste modelo")
        values = [int(lines[2]), *map(float, lines[3:])]
        default_terrain = Path(lines[0].strip())
    else:
        missing = ["--" + name.replace("_", "-") for name in names if getattr(args, name) is None]
        if missing:
            raise ValueError("Informe --input ou todos os parâmetros: " + ", ".join(missing))
        values = [getattr(args, name) for name in names]
        default_terrain = None
    side = values[0]
    if not 1 <= side <= 46340:
        raise ValueError("L deve estar entre 1 e 46340")
    # Store exactly the float32 biological parameters consumed by the native simulator.
    try:
        numbers = [struct.unpack("f", struct.pack("f", value))[0] for value in values[1:]]
    except OverflowError as error:
        raise ValueError("Parâmetros excedem o intervalo float32") from error
    if not all(math.isfinite(value) for value in numbers):
        raise ValueError("Parâmetros devem ser finitos")
    biology = dict(zip(("prey_death", "k", "predator_death", "predator_birth"), numbers))
    if biology["k"] < 0 or any(not 0 <= biology[key] <= 1 for key in ("prey_death", "predator_death", "predator_birth")):
        raise ValueError("k deve ser não negativo e probabilidades devem estar em [0,1]")
    generated = args.hurst is not None or args.terrain_seed is not None
    if generated:
        if args.terrain or args.hurst is None or args.terrain_seed is None:
            raise ValueError("Geração requer --hurst e --terrain-seed, sem --terrain")
        if not math.isfinite(args.hurst) or not 0 <= args.hurst <= 1 or biology["k"] <= 0:
            raise ValueError("Geração requer Hurst em [0,1] e k > 0")
        terrain = {"mode": "generated", "hurst": args.hurst, "seed": str(args.terrain_seed),
                   "periodic": args.terrain_periodic, "side": side}
    else:
        if args.terrain_periodic:
            raise ValueError("--terrain-periodic requer geração MBF")
        path = args.terrain or default_terrain
        if path is None:
            raise ValueError("Informe --terrain ARQUIVO ou --hurst H --terrain-seed S")
        path = path.resolve(strict=True)
        if not path.is_file() or "\n" in str(path) or "\r" in str(path):
            raise ValueError("Caminho do relevo inválido")
        terrain = {"mode": "external", "path": str(path), "sha256": sha256_file(path), "side": side}
    return terrain, biology


def population_arguments(settings):
    command = reproduction.storage_arguments(settings) + reproduction.identity_arguments(settings)
    for key, option in [("seed", "--seed"), ("runs", "--runs"), ("steps", "--steps"),
                        ("threads", "--threads"), ("batch_size", "--batch-size"),
                        ("sample_every", "--sample-every"), ("backend", "--backend")]:
        command += [option, str(settings[key])]
    if "gpu_duty_cycle" in settings:
        command += ["--gpu-duty-cycle", str(settings["gpu_duty_cycle"])]
    command += reproduction.network_arguments(settings) + reproduction.evolution_arguments(settings)
    if not settings["output"]:
        command.append("--no-output")
    if settings.get("terrain_per_run"):
        command.append("--terrain-per-run")
    if settings.get("expected_hashes"):
        command += ["--expected-terrain-hashes", settings["expected_hashes"]]
    return command


def execute(command, log, telemetry=None):
    """One child, without a shell; Ctrl-C also terminates the native simulation."""
    with Path(log).open("w") as stream:
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                   text=True, bufsize=1)
        try:
            if telemetry:
                telemetry.start(process.pid)
            for line in process.stdout:
                stream.write(line)
                stream.flush()
                print(line, end="", flush=True)
                if telemetry:
                    telemetry.line(line)
            return process.wait()
        except KeyboardInterrupt:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
            stream.write("Interrompido pelo usuário\n")
            return 130
        finally:
            process.stdout.close()


def records(directory, settings):
    with (directory / "replicates.jsonl").open("w") as stream:
        for run in range(settings["runs"]):
            filename = "population.csv" if settings["runs"] == 1 else f"population.csv.run{run}.csv"
            record = {"run": run, "population_seed": str(settings["seed"]), "rng_stream": run,
                      "experiment": "experiment.json",
                      "csv_sha256": sha256_file(directory / filename) if settings["output"] and settings.get("output_format") != "sqlite" else None}
            if 'experiment_id' in settings:
                record.update(experiment_id=settings['experiment_id'], replica_id=settings.get('replica_offset', 0)+run)
            if "resources" in settings:
                record["resources_sha256"] = sha256_file(directory / "resources.json")
            if settings.get("output_format") == "sqlite":
                from . import storage
                db = storage.database_path(directory, run, settings['runs'])
                storage.embed_metadata(db, directory)
                record['results_sha256'] = storage.scientific_hash(db)
            elif settings.get("track_individuals"):
                db_name = "individuals.sqlite" if settings["runs"] == 1 else f"individuals.run{run}.sqlite"
                record["individuals_sha256"] = sha256_file(directory / db_name)
            stream.write(json.dumps(record) + "\n")


def publish(stage, destination):
    # mkdir is exclusive: never overwrite an experiment, even if another process raced us.
    destination.mkdir(exist_ok=False)
    (destination / "status.txt").write_text("publishing\n")
    for path in stage.iterdir():
        if path.name != "status.txt":
            path.rename(destination / path.name)
    (stage / "status.txt").replace(destination / "status.txt")
    stage.rmdir()


def run_experiment(destination, executable, terrain, biology, settings, ensemble_metadata=None):
    destination = Path(destination).resolve()
    if destination.exists() or any(c in str(destination) for c in "\r\n"):
        raise ValueError("Destino já existe ou contém quebra de linha")
    destination.parent.mkdir(parents=True, exist_ok=True)
    stage = destination.parent / f".{destination.name}-{uuid.uuid4().hex}.working"
    started = datetime.now(timezone.utc).isoformat()
    build_info = identity(executable)
    command_settings = dict(settings)
    if 'experiment_id' in settings and not build_info.get('capabilities', {}).get('global_identity'):
        raise ValueError('Binário antigo não suporta identidade global; compile a versão atual. Replay de experimentos antigos continua disponível.')
    if settings.get("output_format") == "sqlite" and not build_info.get("capabilities", {}).get("sqlite_results"):
        raise ValueError("Binário antigo não suporta resultados SQLite; use --output-format csv ou compile a versão atual")
    if not build_info.get("capabilities", {}).get("sqlite_results"):
        command_settings.pop("output_format", None)
    if "resources" in settings and not build_info.get("capabilities", {}).get("mutation_tradeoff"):
        raise ValueError("Binário antigo não suporta mutação/rastreamento")

    if settings.get("rewire_probability", 0) and not build_info.get("capabilities", {}).get("radial_rewiring"):
        raise ValueError("Binário não suporta reconexão radial")

    if "network" in settings and not build_info.get("capabilities", {}).get("radial_network"):
        raise ValueError("Binário antigo não suporta opções de rede; use a versão atual")

    if "gpu_duty_cycle" in settings and not build_info.get("capabilities", {}).get("gpu_duty_cycle"):
        if settings["backend"] != "cpu" and settings["gpu_duty_cycle"] < 1:
            raise ValueError("Binário antigo não suporta limitação de atividade GPU; compile a versão atual")
        command_settings.pop("gpu_duty_cycle")
    command = [str(executable)]
    external = terrain["mode"] == "external"
    if external:
        if sha256_file(terrain["path"]) != terrain["sha256"]:
            raise ValueError("O relevo externo mudou antes da execução")
        stage.mkdir()
        write_json(stage / "experiment.json", {"schema": 3, "engine": "pp-mbf-2", "build": build_info,
                   "terrain": terrain, "biology": biology, "simulation": settings,
                   "terrain_policy": "external reference; file is not copied"})
        (stage / "status.txt").write_text("running\n")
    else:
        command += ["--generate-terrain", str(stage), "--hurst", str(terrain["hurst"]),
                    "--terrain-seed", str(terrain["seed"])]
        if terrain["periodic"]:
            command.append("--terrain-periodic")
    command += population_arguments(command_settings)
    if external and ("resources" in settings or settings.get("output_format") == "sqlite"):
        command += ["--genealogy-dir", str(stage)]

    code = 1
    with tempfile.TemporaryDirectory(prefix="pp-manager-") as temporary:
        temporary = Path(temporary)
        config = temporary / "input.i"
        lines = [terrain["path"] if external else "generated", str(stage / "population.csv"),
                 terrain["side"], biology["prey_death"], biology["k"],
                 biology["predator_death"], biology["predator_birth"]]
        config.write_text("\n".join(map(str, lines)) + "\n")
        command += ["--input", str(config)]
        log = temporary / "run.log"
        print(f"Executando em {destination} (backend solicitado: {settings['backend']})", flush=True)
        telemetry = Telemetry(destination, terrain, biology, settings)
        try:
            code = execute(command, log, telemetry)
        except OSError as error:
            log.write_text(str(error) + "\n")
        telemetry.finish(code)
        stage.mkdir(exist_ok=True)
        shutil.copyfile(log, stage / "run.log")
        network_match = re.search(r"Rede: (grid|radial); raio=([^;]+); grau=(\d+); conexões direcionadas=(\d+); fingerprint=(\d+)", log.read_text())
        rewiring_match = re.search(r"Reconexão: p=([^;]+); semente=(\d+); trocas aceitas=(\d+)", log.read_text())
        if rewiring_match:
            settings = dict(settings, rewire_probability=settings.get("rewire_probability", 0.0),
                            network_seed=rewiring_match[2], network_swaps=int(rewiring_match[3]))
            if ensemble_metadata is not None:
                ensemble_metadata["simulation"].update({key: settings[key] for key in
                    ("rewire_probability", "network_seed", "network_swaps")})
        if network_match:
            # Recipe uses the full-precision argument; log supplies generated identity/statistics.
            settings = dict(settings, network=network_match[1],
                            neighbor_radius=settings.get("neighbor_radius", 1.0),
                            network_hash=network_match[5], network_generator="periodic-euclidean-swaps-v1",
                            network_degree=int(network_match[3]), network_edges=int(network_match[4]))
            if ensemble_metadata is not None:
                ensemble_metadata["simulation"].update({key: settings[key] for key in
                    ("network", "neighbor_radius", "network_hash", "network_generator", "network_degree", "network_edges")})
        if ensemble_metadata is not None:
            if code == 0:
                actual = read_metadata(stage / "run-000000")["simulation"]["backend"]
                ensemble_metadata["simulation"]["backend"] = actual
            write_json(stage / "ensemble.json", ensemble_metadata)
        if external:
            actual = dict(settings)
            output = log.read_text()
            if code == 0:
                if "Backend: cuda;" in output:
                    actual["backend"] = "cuda"
                elif "Backend: cpu;" in output:
                    actual["backend"] = "cpu"
                else:
                    raise ValueError("O executável não informou o backend utilizado")
                if sha256_file(terrain["path"]) != terrain["sha256"]:
                    code = 1
                    with (stage / "run.log").open("a") as stream:
                        stream.write("Relevo externo alterado durante a execução\n")
            metadata = {"schema": 3, "engine": "pp-mbf-2", "build": build_info,
                        "terrain": terrain, "biology": biology, "simulation": actual,
                        "terrain_policy": "external reference; file is not copied"}
            write_json(stage / "experiment.json", metadata)
            if code == 0:
                records(stage, actual)
        success_status = "aggregating\n" if ensemble_metadata is not None else "complete\n"
        (stage / "status.txt").write_text(success_status if code == 0 else "interrupted\n" if code == 130 else "failed\n")
        write_json(stage / "manager.json", {"started_utc": started, "finished_utc": datetime.now(timezone.utc).isoformat(),
                   "executable": str(executable), "requested_backend": settings["backend"],
                   "returncode": code, "command": command,
                   "note": "Temporary config/path recorded for audit; use replay to repeat"})
    publish(stage, destination)
    print(f"{'Concluído' if code == 0 else 'Falhou'}: {destination}")
    return code


def repeat(source, destination, explicit=None, backend="original", terrain_override=None):
    source = Path(source).resolve(strict=True)
    destination = Path(destination).resolve()
    metadata = read_metadata(source)
    if metadata["schema"] == 4:
        raise ValueError("Use o gerenciador de lotes para repetir este ensemble")
    original_backend = metadata["simulation"]["backend"]
    if backend not in ("original", original_backend):
        raise ValueError(f"Repetição exata usa backend {original_backend}; execute run para um novo experimento")
    executable = executable_for_replay(metadata, explicit)
    print(f"Programa original selecionado: {executable}", flush=True)
    if metadata["schema"] == 3:
        if metadata["engine"] != "pp-mbf-2" or metadata["terrain"].get("mode") != "external":
            raise ValueError("Receita externa inválida")
        terrain = dict(metadata["terrain"])
        if terrain_override:
            terrain["path"] = str(Path(terrain_override).resolve(strict=True))
        if sha256_file(terrain["path"]) != terrain["sha256"]:
            raise ValueError("Relevo externo difere do original; forneça o arquivo correto com --terrain")
        code = run_experiment(destination, executable, terrain, metadata["biology"], metadata["simulation"])
        if code:
            return code
        expected = source / "replicates.jsonl"
        if expected.exists():
            if expected.read_bytes() != (destination / "replicates.jsonl").read_bytes():
                (destination / "status.txt").write_text("verification-failed\n")
                raise ValueError("Resultados regenerados diferem das assinaturas originais")
        else:
            print("Aviso: assinaturas finais originais ausentes; resultados não comparados", file=sys.stderr)
    else:
        if terrain_override:
            raise ValueError("--terrain na repetição é apenas para referências externas (esquema 3)")
        code = reproduction.main([str(source), "--output-dir", str(destination), "--executable", str(executable)])
        if code:
            if destination.exists() and (destination / "status.txt").read_text().strip() == "running":
                (destination / "status.txt").write_text("failed\n")
            return code
    write_json(destination / "replay.json", {"source": str(source), "executable": str(executable),
                "finished_utc": datetime.now(timezone.utc).isoformat(), "backend": original_backend})
    return 0
