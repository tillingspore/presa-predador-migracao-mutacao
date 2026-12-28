"""One independently seeded terrain per simulation, with deterministic aggregation."""
import csv
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import tempfile

from . import core, storage
from contextlib import closing
import sqlite3


def aggregate(directory, metadata):
    """Welford accumulation in replica-index order, with O(number of samples) memory."""
    settings = metadata["simulation"]
    times = list(range(0, settings["steps"] + 1, settings["sample_every"]))
    if times[-1] != settings["steps"]:
        times.append(settings["steps"])
    stats = [[0.0, 0.0, 0.0, 0.0] for _ in times]
    for index in range(settings["runs"]):
        replica = directory / f"run-{index:06d}"
        if (replica / "status.txt").read_text().strip() != "complete":
            raise ValueError(f"Réplica incompleta: {replica}")
        with storage.population_rows(replica, settings) as rows:
            for sample, t in enumerate(times):
                row = next(rows, None)
                if row is None or int(row["time"]) != t:
                    raise ValueError(f"Amostragem incompatível em {replica}")
                for offset, field in [(0, "presa"), (2, "predador")]:
                    value = int(row[field])
                    if value < 0:
                        raise ValueError("População negativa")
                    delta = value - stats[sample][offset]
                    stats[sample][offset] += delta / (index + 1)
                    stats[sample][offset + 1] += delta * (value - stats[sample][offset])
            if next(rows, None) is not None:
                raise ValueError(f"Amostras extras em {replica}")
    count = settings["runs"]
    if settings.get('output_format') == 'sqlite':
        temporary = directory / 'summary.tmp'
        with closing(sqlite3.connect(temporary)) as db, db:
            if 'experiment_id' in settings:
                db.execute('CREATE TABLE experiment_identity(experiment_id TEXT PRIMARY KEY,replica_offset INTEGER NOT NULL,replicas INTEGER NOT NULL)')
                db.execute('INSERT INTO experiment_identity VALUES(?,?,?)', (settings['experiment_id'], settings.get('replica_offset',0), count))
            db.execute('CREATE TABLE summary(time INTEGER PRIMARY KEY,n INTEGER NOT NULL,presa_media REAL NOT NULL,presa_dp REAL,predador_media REAL NOT NULL,predador_dp REAL)')
            db.executemany('INSERT INTO summary VALUES(?,?,?,?,?,?)',
                ((t, count, prey, math.sqrt(max(0, prey_m2)/(count-1)) if count>1 else None,
                  predator, math.sqrt(max(0, predator_m2)/(count-1)) if count>1 else None)
                 for t,(prey,prey_m2,predator,predator_m2) in zip(times,stats)))
        temporary.rename(directory / 'summary.sqlite')
        return core.sha256_file(directory / 'summary.sqlite')
    temporary = directory / "summary.tmp"
    with temporary.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["time", "n", "presa_media", "presa_dp", "predador_media", "predador_dp"])
        for t, (prey, prey_m2, predator, predator_m2) in zip(times, stats):
            writer.writerow([t, count, format(prey, ".17g"),
                             format(math.sqrt(max(0, prey_m2) / (count - 1)), ".17g") if count > 1 else "",
                             format(predator, ".17g"),
                             format(math.sqrt(max(0, predator_m2) / (count - 1)), ".17g") if count > 1 else ""])
    temporary.rename(directory / "summary.csv")
    return core.sha256_file(directory / "summary.csv")


def commands(directory, metadata, executable, source=None, backend="original"):
    terrain, biology, settings = metadata["terrain"], metadata["biology"], metadata["simulation"]
    for index in range(settings["runs"]):
        destination = directory / f"run-{index:06d}"
        command = [sys.executable, str(core.ROOT / "ger_linux.py")]
        if source is not None:
            command += ["replay", str(source / destination.name), "--output-dir", str(destination),
                        "--backend", backend]
            if executable:
                command += ["--executable", str(executable)]
        else:
            command += ["run", "--output-dir", str(destination), "--executable", str(executable),
                        "--size", str(terrain["side"]), "--hurst", str(terrain["hurst"]),
                        "--terrain-seed", str((int(terrain["seed"]) + index) % (2**64))]
            if terrain["periodic"]:
                command.append("--terrain-periodic")
            for name, value in biology.items():
                command += ["--" + name.replace("_", "-"), str(value)]
            single = dict(settings, output_format=settings.get("output_format", "csv"), runs=1, threads=1, batch_size=1,
                          seed=str((int(settings["seed"]) + index) % (2**64)))
            command += core.population_arguments(single)
        yield index, command


def schedule(directory, metadata, executable, jobs, source=None, backend="original"):
    queue = iter(commands(directory, metadata, executable, source, backend))
    active = {}
    failed = False
    exhausted = False
    outcomes = (directory / "outcomes.jsonl").open("w")
    try:
        while active or not exhausted:
            while not failed and not exhausted and len(active) < jobs:
                item = next(queue, None)
                if item is None:
                    exhausted = True
                    break
                index, command = item
                log = (directory / f"run-{index:06d}.launch.log").open("w")
                try:
                    process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                                               start_new_session=True)
                except BaseException:
                    log.close()
                    raise
                active[process] = (index, log)
            if failed:
                exhausted = True  # Do not launch new work after a failed replica.
            for process, (index, log) in list(active.items()):
                code = process.poll()
                if code is None:
                    continue
                log.close()
                del active[process]
                outcomes.write(json.dumps({"index": index, "returncode": code}) + "\n")
                outcomes.flush()
                failed |= code != 0
                print(f"Réplica {index + 1}/{metadata['simulation']['runs']}: "
                      f"{'concluída' if code == 0 else 'falhou'}", flush=True)
            if active:
                time.sleep(0.05)
        return 1 if failed else 0
    finally:
        # Also stop native descendants if Ctrl-C interrupts the parent manager.
        for process in active:
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
        for process, (_, log) in active.items():
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                process.wait()
            log.close()
        outcomes.close()


def _legacy_run(directory, executable, terrain, biology, settings, jobs, source=None, backend="original"):
    if terrain.get("mode") != "generated":
        raise ValueError("--terrain-per-run requer geração MBF, com --hurst e --terrain-seed")
    directory = Path(directory).resolve()
    if any(c in str(directory) for c in "\r\n"):
        raise ValueError("Destino contém quebra de linha")
    metadata = {"schema": 4, "engine": "pp-ensemble-1", "terrain": terrain,
                "biology": biology, "simulation": dict(settings, threads=1, batch_size=1),
                "jobs": min(jobs, settings["runs"]),
                "seed_rule": "replica i uses (base terrain seed + i) and (base population seed + i), modulo 2^64",
                "terrain_policy": "one generated terrain per simulation",
                "aggregation": {"method": "Welford in replica-index order", "ddof": 1,
                                "failed_replicas": "no aggregate unless every replica completes",
                                "extinction": "include zero populations"}}
    if source is not None:
        metadata["replayed_from"] = str(source)
    directory.mkdir(parents=True, exist_ok=False)
    core.write_json(directory / "ensemble.json", metadata)
    status = directory / "status.txt"
    status.write_text("running\n")
    try:
        code = schedule(directory, metadata, executable, jobs, source, backend)
        if code:
            status.write_text("failed\n")
            return code
        if settings["output"]:
            metadata["summary_sha256"] = aggregate(directory, metadata)
            if source is not None:
                expected = core.read_metadata(source).get("summary_sha256")
                if expected is not None and expected != metadata["summary_sha256"]:
                    status.write_text("verification-failed\n")
                    raise ValueError("Resumo regenerado difere do original")
        core.write_json(directory / "ensemble.json", metadata)
        status.write_text("complete\n")
        print(f"Lote completo: {directory}", flush=True)
        return 0
    except KeyboardInterrupt:
        status.write_text("interrupted\n")
        raise
    except Exception:
        if status.read_text().strip() != "verification-failed":
            status.write_text("failed\n")
        raise


def run(directory, executable, terrain, biology, settings, jobs, source=None, hashes=None):
    capabilities = core.identity(executable).get("capabilities", {})
    if "resources" in settings and not capabilities.get("mutation_tradeoff"):
        raise ValueError("Binário antigo não suporta mutação/rastreamento")

    if "network" in settings and not capabilities.get("radial_network"):
        raise ValueError("Binário antigo não suporta opções de rede; use a versão atual")

    if "gpu_duty_cycle" in settings and not capabilities.get("gpu_duty_cycle"):
        if settings["backend"] != "cpu" and settings["gpu_duty_cycle"] < 1:
            raise ValueError("Binário antigo não suporta limitação de atividade GPU; compile a versão atual")
        settings = dict(settings)
        settings.pop("gpu_duty_cycle")
    if not capabilities.get("independent_terrain_batch"):
        return _legacy_run(directory, executable, terrain, biology, settings, jobs, source=source)
    if terrain.get("mode") != "generated":
        raise ValueError("Lote nativo requer geração MBF")
    directory = Path(directory).resolve()
    workers = max(settings["threads"], jobs)
    native = dict(settings, threads=workers, terrain_per_run=True)
    if hashes:
        native["expected_hashes"] = str(hashes)
    metadata = {"schema": 4, "engine": "pp-ensemble-1", "execution": "native-batch-v1",
                "terrain": terrain, "biology": biology,
                "simulation": dict(settings, threads=workers), "workers": workers,
                "seed_rule": "replica i uses (base terrain seed + i) and (base population seed + i), modulo 2^64",
                "terrain_policy": "one generated terrain per simulation",
                "aggregation": {"method": "Welford in replica-index order", "ddof": 1,
                                "failed_replicas": "no aggregate unless every replica completes",
                                "extinction": "include zero populations"}}
    if source is not None:
        metadata["replayed_from"] = str(source)
    code = core.run_experiment(directory, executable, terrain, biology, native, ensemble_metadata=metadata)
    if code:
        return code
    status = directory / "status.txt"
    status.write_text("aggregating\n")
    try:
        if source is not None:
            # Signatures exist even when the original population CSVs have been removed.
            for index in range(settings["runs"]):
                name = f"run-{index:06d}"
                expected = source / name / "replicates.jsonl"
                if expected.exists() and expected.read_bytes() != (directory / name / "replicates.jsonl").read_bytes():
                    raise ValueError(f"Resultados regenerados diferem na réplica {index}")
        if settings["output"]:
            metadata["summary_sha256"] = aggregate(directory, metadata)
            if source is not None:
                expected = core.read_metadata(source).get("summary_sha256")
                if expected is not None and expected != metadata["summary_sha256"]:
                    raise ValueError("Resumo regenerado difere do original")
        core.write_json(directory / "ensemble.json", metadata)
        status.write_text("complete\n")
        print(f"Lote nativo completo: {directory}", flush=True)
        return 0
    except Exception:
        status.write_text("verification-failed\n" if source is not None else "failed\n")
        raise


def repeat(source, destination, explicit, backend, jobs):
    metadata = core.read_metadata(source)
    if metadata["engine"] != "pp-ensemble-1":
        raise ValueError("Versão de lote não suportada")
    terrain, biology, settings = metadata["terrain"], metadata["biology"], metadata["simulation"]
    selected, actual_backend, fingerprints = None, None, []
    fast = True
    cached_build, cached_executable = None, None
    for index in range(settings["runs"]):
        child = core.read_metadata(source / f"run-{index:06d}")
        if child["schema"] != 2 or child["simulation"]["runs"] != 1:
            raise ValueError("Réplica incompatível com lote de relevos individuais")
        if backend not in ("original", child["simulation"]["backend"]):
            raise ValueError("Backend solicitado difere da réplica original")
        if child['simulation'].get('experiment_id') != settings.get('experiment_id'):
            raise ValueError('UUID da réplica diverge do experimento')
        if 'experiment_id' in settings and child['simulation'].get('replica_offset') != settings.get('replica_offset',0)+index:
            raise ValueError('Identificador da réplica diverge do experimento')
        # Verify the parent recipe against every individual recipe before batching replay.
        expected_terrain_seed = str((int(terrain["seed"]) + index) % (2**64))
        expected_seed = str((int(settings["seed"]) + index) % (2**64))
        if (child["terrain"]["seed"] != expected_terrain_seed or child["simulation"]["seed"] != expected_seed
                or child["biology"] != biology
                or any(child["terrain"][key] != terrain[key] for key in ("side", "hurst", "periodic"))
                or any(child["simulation"][key] != settings[key] for key in ("steps", "sample_every", "output"))):
            raise ValueError("Receita do lote diverge dos metadados individuais")
        for key, default in (("output_format", "csv"), ("network", "grid"), ("neighbor_radius", 1.0), ("network_hash", None), ("rewire_probability", 0.0), ("network_seed", "1")):
            if child["simulation"].get(key, default) != settings.get(key, default):
                raise ValueError("Rede da réplica diverge do ensemble")
        if "resources" in settings:
            for key in core.reproduction.EVOLUTION_KEYS:
                if child["simulation"].get(key, 0 if key in ("prey_move", "predator_move") else None) != settings.get(key, 0 if key in ("prey_move", "predator_move") else None):
                    raise ValueError("Receita evolutiva diverge na réplica")
        if child["simulation"].get("gpu_duty_cycle", 1.0) != settings.get("gpu_duty_cycle", 1.0):
            raise ValueError("Atividade GPU do lote diverge dos metadados individuais")
        if cached_build != child["build"]:
            cached_executable = core.executable_for_replay(child, explicit)
            cached_build = child["build"]
        executable = cached_executable
        if selected is None:
            selected, actual_backend = executable, child["simulation"]["backend"]
        fast &= (executable == selected and child["simulation"]["backend"] == actual_backend
                 and child["build"].get("capabilities", {}).get("independent_terrain_batch", False))
        fingerprints.append(child["terrain"]["fingerprint"])
    if not fast:
        return _legacy_run(destination, explicit, terrain, biology, settings, jobs, source=source, backend=backend)
    with tempfile.TemporaryDirectory(prefix="pp-batch-replay-") as temporary:
        hashes = Path(temporary) / "hashes.txt"
        hashes.write_text("\n".join(fingerprints) + "\n")
        return run(destination, selected, terrain, biology, dict(settings, backend=actual_backend),
                   jobs, source=source, hashes=hashes)
