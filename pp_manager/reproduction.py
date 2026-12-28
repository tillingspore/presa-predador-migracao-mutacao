"""Repeat experiments from metadata; also supports old archives with a terrain file."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


EVOLUTION_KEYS = ("resources", "mutation_rate", "mutation_sigma", "trait_total", "prey_move", "predator_move", "track_individuals")

def identity_arguments(settings):
    if 'experiment_id' not in settings:
        return []
    return ['--experiment-id', settings['experiment_id'], '--replica-offset', str(settings.get('replica_offset', 0))]


def storage_arguments(settings):
    return ['--output-format', settings['output_format']] if 'output_format' in settings else []


def evolution_arguments(settings):
    if "resources" not in settings:
        return []
    command=[]
    for key in EVOLUTION_KEYS[:-1]:
        if key in settings:
            command += ["--"+key.replace("_", "-"), str(settings[key])]
    if settings.get("track_individuals"):
        command.append("--track-individuals")
    return command


def network_arguments(settings):
    if "network" not in settings:
        return []
    command = ["--network", settings["network"]]
    if settings["network"] == "radial":
        command += ["--neighbor-radius", str(settings.get("neighbor_radius", 1))]
    if settings["network"] == "radial" and "rewire_probability" in settings:
        command += ["--rewire-probability", str(settings["rewire_probability"]),
                    "--network-seed", str(settings.get("network_seed", 1))]
    if "network_hash" in settings:
        command += ["--expected-network-hash", str(settings["network_hash"])]
    return command


def replay_metadata(args, source, executable, metadata):
    if metadata["engine"] != "pp-mbf-2":
        raise ValueError("Engine não suportado")
    current = json.loads(subprocess.run([str(executable), "--build-info"], check=True,
                                       capture_output=True, text=True).stdout)
    if current != metadata["build"]:
        raise ValueError("Programa/bibliotecas diferem do original; use o mesmo executável e ambiente")
    terrain, biology, settings = metadata["terrain"], metadata["biology"], metadata["simulation"]
    if terrain["alpha"] != 1 or terrain["normalized"] is not True:
        raise ValueError("Receita de relevo não suportada")
    destination = args.output_dir.resolve()
    if destination.exists():
        raise ValueError(f"Destino já existe: {destination}")
    command = [str(executable), "--generate-terrain", str(destination),
               "--hurst", str(terrain["hurst"]), "--terrain-seed", str(terrain["seed"]),
               "--expected-terrain-hash", terrain["fingerprint"]]
    if terrain["periodic"]:
        command.append("--terrain-periodic")
    for key, option in [("seed", "--seed"), ("runs", "--runs"), ("steps", "--steps"),
                        ("sample_every", "--sample-every"), ("batch_size", "--batch-size"),
                        ("threads", "--threads"), ("backend", "--backend")]:
        command += [option, str(settings[key])]
    if "gpu_duty_cycle" in settings:
        command += ["--gpu-duty-cycle", str(settings["gpu_duty_cycle"])]
    command += network_arguments(settings) + evolution_arguments(settings) + storage_arguments(settings) + identity_arguments(settings)
    if not settings["output"]:
        command.append("--no-output")
    # Only a tiny temporary parameter file: terrain remains exclusively in memory.
    with tempfile.TemporaryDirectory(prefix="pp-replay-") as temporary:
        config = Path(temporary) / "input.i"
        lines = ["generated", "unused", terrain["side"], biology["prey_death"], biology["k"],
                 biology["predator_death"], biology["predator_birth"]]
        config.write_text("\n".join(map(str, lines)) + "\n")
        subprocess.run(command + ["--input", str(config)], check=True)
    # The per-replicate fingerprints allow checking results even after deleting old CSVs.
    records = source / "replicates.jsonl"
    if records.exists():
        expected = records.read_bytes()
        actual = (destination / "replicates.jsonl").read_bytes()
        if actual != expected:
            (destination / "status.txt").write_text("verification-failed\n")
            raise ValueError("Resultados regenerados diferem das assinaturas originais")
    else:
        print("Aviso: experimento original sem assinaturas finais; resultados não comparados", file=sys.stderr)
    print(f"Experimento regenerado e relevo verificado em {destination}")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--executable", type=Path, default=Path(__file__).resolve().parents[1] / "bin/pp")
    args = parser.parse_args(argv)
    try:
        source = args.experiment.resolve(strict=True)
        executable = args.executable.resolve(strict=True)
        metadata = json.loads((source / "experiment.json").read_text())
        if metadata["schema"] == 2:
            return replay_metadata(args, source, executable, metadata)
        if metadata["schema"] != 1 or metadata["engine"] != "pp-mbf-1":
            raise ValueError("Versão de experimento não suportada")
        lines = (source / "input.i").read_text().splitlines()
        if len(lines) != 7:
            raise ValueError("Configuração arquivada inválida")
        settings = metadata["simulation"]
        command = [str(executable)]
        for key, option in [("seed", "--seed"), ("runs", "--runs"), ("steps", "--steps"),
                            ("sample_every", "--sample-every"), ("batch_size", "--batch-size"),
                            ("threads", "--threads"), ("backend", "--backend")]:
            command += [option, str(settings[key])]
        if not settings["output"]:
            command.append("--no-output")
        destination = args.output_dir.resolve()
        if "\n" in str(destination) or "\r" in str(destination):
            raise ValueError("Diretório não pode conter quebras de linha")
        destination.mkdir(parents=True, exist_ok=False)
        # Fixed filenames: never execute commands or follow file fields from the manifest.
        shutil.copyfile(source / "terrain.dat", destination / "terrain.dat")
        lines[0] = str(destination / "terrain.dat")
        lines[1] = str(destination / "population.csv")
        (destination / "input.i").write_text("\n".join(lines) + "\n")
        metadata["replayed_from"] = str(source)
        (destination / "experiment.json").write_text(json.dumps(metadata, indent=2) + "\n")
        status = destination / "status.txt"
        status.write_text("running\n")
        command += ["--input", str(destination / "input.i")]
        try:
            subprocess.run(command, check=True)
        except (OSError, subprocess.CalledProcessError):
            status.write_text("failed\n")
            raise
        status.write_text("complete\n")
        print(f"Experimento repetido em {destination}")
        return 0
    except (OSError, ValueError, KeyError, TypeError, subprocess.CalledProcessError) as error:
        print(f"Erro: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
