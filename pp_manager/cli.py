"""Command-line interface for the Linux experiment manager."""
import argparse
from datetime import datetime, timezone
import json
import math
import struct
from pathlib import Path
import shutil
import subprocess
import sys
import uuid

from . import core, ensemble, storage


def positive(text):
    value = int(text)
    if not 1 <= value <= 2147483647:
        raise argparse.ArgumentTypeError("esperado inteiro entre 1 e 2147483647")
    return value


def nonnegative(text):
    value = int(text)
    if not 0 <= value <= 2147483647:
        raise argparse.ArgumentTypeError("esperado inteiro entre 0 e 2147483647")
    return value


def seed(text):
    value = int(text)
    if not 0 <= value < 2**64:
        raise argparse.ArgumentTypeError("semente deve estar entre 0 e 2^64-1")
    return value


def terrain_seed(text):
    value = int(text)
    if not -(2**63) <= value < 2**64:
        raise argparse.ArgumentTypeError("semente fora do intervalo de 64 bits")
    return value % (2**64)


def duty_cycle(text):
    value = float(text)
    if not math.isfinite(value) or not 0.01 <= value <= 1:
        raise argparse.ArgumentTypeError("atividade GPU deve estar entre 0.01 e 1")
    return value


def parser():
    result = argparse.ArgumentParser(description="Gerenciador presa–predador: executar, repetir e organizar experimentos.")
    commands = result.add_subparsers(dest="action", required=True)
    run = commands.add_parser("run", help="nova simulação em CPU/CUDA, com relevo gerado ou existente")
    run.add_argument("--input", type=Path, help="configuração original de 7 linhas; caminhos relativos ao diretório atual")
    run.add_argument("--size", type=positive, help="lado L da grade")
    for option in ("prey-death", "k", "predator-death", "predator-birth"):
        run.add_argument("--" + option, type=float)
    run.add_argument("--terrain", type=Path, help="relevo existente em uma coluna; é referenciado, não copiado")
    run.add_argument("--hurst", type=float, help="gera relevo MBF junto com --terrain-seed")
    run.add_argument("--terrain-seed", type=terrain_seed)
    run.add_argument("--terrain-periodic", action="store_true")
    run.add_argument("--seed", type=seed, default=1, help="semente da população (padrão: 1)")
    run.add_argument("--runs", type=positive, default=1)
    run.add_argument("--terrain-per-run", action="store_true", help="um relevo e uma semente de população por réplica")
    run.add_argument("--jobs", type=positive, default=1, help="alias de workers CPU com --terrain-per-run (um único processo nativo)")
    run.add_argument("--steps", type=nonnegative, default=10000)
    run.add_argument("--threads", type=positive, default=1)
    run.add_argument("--batch-size", type=positive, default=64)
    run.add_argument("--sample-every", type=positive, default=1)
    run.add_argument("--backend", choices=("cpu", "cuda", "auto"), default="cpu")
    run.add_argument("--gpu-duty-cycle", type=duty_cycle, default=0.5, help="fração média de tempo ativo GPU (padrão: 0.5); não limita potência/picos")
    run.add_argument("--prey-move", type=float, default=0, help="chance de tentativa de movimento após sobreviver, substitui reprodução no evento")
    run.add_argument("--predator-move", type=float, default=0, help="chance de tentativa de movimento após sobreviver, substitui ataque no evento")
    run.add_argument("--resources", type=int, choices=range(1,5), help="campos MBF por réplica; padrão 2 ao especificar mutação, senão 1")
    run.add_argument("--mutation-rate", type=float, help="probabilidade de mutação por nascimento de presa, entre 0 e 1")
    run.add_argument("--mutation-sigma", type=float, default=0.1, help="desvio padrão gaussiano (não a variância)")
    run.add_argument("--trait-total", type=float, help="soma fixa dos K; padrão resources*k; K iniciais iguais")
    run.add_argument("--track-individuals", action="store_true", help="SQLite por réplica com indivíduos, parentes e linhagens")
    run.add_argument("--network", choices=("grid", "radial"), help="topologia: grade original ou vizinhança radial periódica")
    run.add_argument("--rewire-probability", type=float, help="probabilidade de tentativa de troca de arestas da rede radial")
    run.add_argument("--network-seed", type=seed, help="semente independente para reconexões da rede")
    run.add_argument("--neighbor-radius", type=float, help="raio euclidiano em espaçamentos da matriz; requer rede radial")
    run.add_argument("--output-format", choices=("sqlite", "csv"), default="sqlite", help="SQLite por réplica (padrão); csv para compatibilidade")
    run.add_argument("--no-output", action="store_true", help="não grava séries amostradas; preserva metadados e histórico individual solicitado")
    run.add_argument("--output-dir", type=Path, help="diretório novo; padrão experiments/data-identificador")
    run.add_argument("--executable", type=Path, help="binário específico; desativa compilação automática")
    replay = commands.add_parser("replay", help="repete e verifica resultados com o programa/backend original")
    replay.add_argument("experiment", type=Path)
    replay.add_argument("--output-dir", type=Path, required=True)
    replay.add_argument("--executable", type=Path, help="opcional; procura também versões preservadas em bin/archive")
    replay.add_argument("--backend", choices=("original", "cpu", "cuda"), default="original",
                        help="deve corresponder ao original")
    replay.add_argument("--jobs", type=positive, default=1, help="workers CPU no lote nativo; processos simultâneos em arquivos antigos")
    replay.add_argument("--terrain", type=Path, help="nova localização do mesmo relevo externo, verificado por SHA-256")
    build = commands.add_parser("build", help="compila, preservando versões anteriores do simulador")
    build.add_argument("--backend", choices=("cpu", "cuda", "all"), default="cpu")
    listing = commands.add_parser("list", help="lista experimentos e estado de execução")
    listing.add_argument("--root", type=Path, default=core.ROOT / "experiments")
    inspect = commands.add_parser("inspect", help="exibe metadados e estado de um experimento")
    inspect.add_argument("experiment", type=Path)
    commands.add_parser("doctor", help="verifica compiladores, binários e disponibilidade do driver NVIDIA")
    commands.add_parser("clean", help="remove apenas objetos de compilação; preserva dados, binários e experimentos")
    export = commands.add_parser('export', help='exporta uma tabela SQLite para CSV, sem alterar o banco')
    export.add_argument('database', type=Path)
    export.add_argument('--table', choices=tuple(storage.EXPORTS), default='population')
    export.add_argument('--output', type=Path, required=True)
    export.add_argument('--with-identity', action='store_true', help='inclui UUID e índice da réplica em cada linha exportada')
    analyze = commands.add_parser('analyze', help='consulta amostras indexadas de população/diversidade ou linhagem')
    analyze.add_argument('database', type=Path)
    analyze.add_argument('--start', type=nonnegative, default=0)
    analyze.add_argument('--end', type=nonnegative, default=2147483647)
    analyze.add_argument('--species', type=positive)
    analyze.add_argument('--limit', type=positive, default=20)
    return result


def status(path):
    file = path / "status.txt"
    return file.read_text().strip() if file.is_file() else "unknown"


def listing(root):
    if not root.exists():
        print(f"Nenhum experimento em {root}")
        return
    if not root.is_dir():
        raise ValueError("--root deve ser um diretório")
    entries = sorted({file.parent for name in ("experiment.json", "manager.json", "ensemble.json") for file in root.rglob(name)})
    print("STATUS\tBACKEND\tL\tRÉPLICAS\tDIRETÓRIO")
    for path in entries:
        try:
            metadata = core.read_metadata(path)
            print(f"{status(path)}\t{metadata['simulation']['backend']}\t{metadata['terrain']['side']}\t"
                  f"{metadata['simulation']['runs']}\t{path}")
        except (OSError, storage.sqlite3.Error, ValueError, KeyError, TypeError):
            print(f"{status(path)}\t—\t—\t—\t{path}")


def doctor():
    report = {"project": str(core.ROOT), "python": sys.version.split()[0],
              "tools": {name: shutil.which(name) for name in ("make", "g++", "nvcc", "nvidia-smi")},
              "binaries": {name: (core.ROOT / "bin" / name).is_file() for name in ("pp", "pp-cuda")}}
    for name, command in [("fftw", ["pkg-config", "--modversion", "fftw3"]),
                          ("nvidia", ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"])]:
        try:
            result = subprocess.run(command, capture_output=True, text=True, timeout=10)
            report[name] = {"available": result.returncode == 0,
                            "detail": (result.stdout + result.stderr).strip()[:1500]}
        except (OSError, subprocess.TimeoutExpired) as error:
            report[name] = {"available": False, "detail": str(error)}
    print(json.dumps(report, indent=2, ensure_ascii=False))


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        if args.action == 'export':
            print(storage.export_csv(args.database, args.output, args.table, args.with_identity))
            return 0
        if args.action == 'analyze':
            if args.start > args.end:
                raise ValueError('Início deve ser menor ou igual ao fim')
            print(json.dumps(storage.analyze(args.database, args.start, args.end, args.species, args.limit), ensure_ascii=False, indent=2))
            return 0
        if args.action == "run":
            terrain, biology = core.configuration(args)
            destination = args.output_dir or (core.ROOT / "experiments" /
                (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:8]))
            if destination.exists():
                raise ValueError("Diretório de experimento já existe")
            if args.terrain_per_run and terrain["mode"] != "generated":
                raise ValueError("--terrain-per-run requer --hurst e --terrain-seed")
            if not args.terrain_per_run and args.jobs != 1:
                raise ValueError("--jobs requer --terrain-per-run; para um relevo compartilhado, use --threads")
            if args.neighbor_radius is not None:
                if not math.isfinite(args.neighbor_radius) or args.neighbor_radius < 0:
                    raise ValueError("Raio deve ser finito e não negativo")
                if args.network != "radial":
                    raise ValueError("--neighbor-radius requer --network radial")
            if args.rewire_probability is not None or args.network_seed is not None:
                if args.network != "radial":
                    raise ValueError("Reconexão requer --network radial")
                if args.rewire_probability is not None and (not math.isfinite(args.rewire_probability) or not 0 <= args.rewire_probability <= 1):
                    raise ValueError("Probabilidade de reconexão deve estar em [0,1]")
            resources = args.resources if args.resources is not None else (2 if args.mutation_rate is not None else 1)
            mutation_rate = args.mutation_rate if args.mutation_rate is not None else 0.0
            if not math.isfinite(mutation_rate) or not 0 <= mutation_rate <= 1:
                raise ValueError("Taxa de mutação deve estar em [0,1]")
            if not math.isfinite(args.mutation_sigma) or args.mutation_sigma < 0:
                raise ValueError("Desvio padrão de mutação deve ser finito e não negativo")
            if mutation_rate > 0 and resources < 2:
                raise ValueError("Mutação requer pelo menos dois recursos")
            if resources > 1 and terrain["mode"] != "generated":
                raise ValueError("Múltiplos recursos requerem --hurst e --terrain-seed")
            trait_total = args.trait_total if args.trait_total is not None else resources * biology["k"]
            for rate in (args.prey_move, args.predator_move):
                if not math.isfinite(rate) or not 0 <= rate <= 1:
                    raise ValueError("Taxas de movimento devem estar em [0,1]")
            evolution = resources > 1 or args.track_individuals or args.prey_move > 0 or args.predator_move > 0
            if (evolution or args.trait_total is not None) and (not math.isfinite(trait_total) or trait_total <= 0):
                raise ValueError("Soma dos K deve ser finita e positiva")
            if resources == 1 and args.trait_total is not None and trait_total != biology["k"]:
                raise ValueError("Com um recurso, soma dos K deve corresponder a k")
            executable = core.executable_for_run(args.backend, args.executable)
            settings = {key: getattr(args, key) for key in
                        ("seed", "runs", "steps", "threads", "batch_size", "sample_every", "backend", "gpu_duty_cycle")}
            settings["seed"] = str(settings["seed"])
            settings["output"] = not args.no_output
            settings["output_format"] = args.output_format
            settings["experiment_id"] = str(uuid.uuid4())
            settings["replica_offset"] = 0
            if evolution:
                settings.update(resources=resources, mutation_rate=struct.unpack("=f",struct.pack("=f",mutation_rate))[0],
                                mutation_sigma=args.mutation_sigma, trait_total=trait_total,
                                prey_move=struct.unpack("=f",struct.pack("=f",args.prey_move))[0],
                                predator_move=struct.unpack("=f",struct.pack("=f",args.predator_move))[0],
                                track_individuals=args.track_individuals,
                                mutation_model="prey-monod-proportional-truncated-v1")

            if args.network is not None:
                settings["network"] = args.network
                settings["neighbor_radius"] = args.neighbor_radius if args.neighbor_radius is not None else 1.0
                if args.rewire_probability is not None or args.network_seed is not None:
                    settings["rewire_probability"] = args.rewire_probability if args.rewire_probability is not None else 0.0
                    settings["network_seed"] = str(args.network_seed if args.network_seed is not None else 1)


            if args.terrain_per_run:
                return ensemble.run(destination, executable, terrain, biology, settings, args.jobs)
            return core.run_experiment(destination, executable, terrain, biology, settings)
        if args.action == "replay":
            if core.read_metadata(args.experiment)["schema"] == 4:
                if args.terrain:
                    raise ValueError("Lote usa relevos gerados; --terrain não se aplica")
                return ensemble.repeat(args.experiment.resolve(), args.output_dir, args.executable, args.backend, args.jobs)
            if args.jobs != 1:
                raise ValueError("--jobs na repetição requer um lote com relevos individuais")
            return core.repeat(args.experiment, args.output_dir, args.executable, args.backend, args.terrain)
        if args.action == "build":
            core.build(args.backend)
        elif args.action == "list":
            listing(args.root)
        elif args.action == "inspect":
            metadata = core.read_metadata(args.experiment)
            print(json.dumps({"status": status(args.experiment), "metadata": metadata}, indent=2, ensure_ascii=False))
        elif args.action == "doctor":
            doctor()
        elif args.action == "clean":
            subprocess.run(["make", "-C", str(core.ROOT), "clean"], check=True)
        return 0
    except (OSError, storage.sqlite3.Error, ValueError, KeyError, TypeError, OverflowError, subprocess.SubprocessError) as error:
        print(f"Erro: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("Interrompido.", file=sys.stderr)
        return 130
