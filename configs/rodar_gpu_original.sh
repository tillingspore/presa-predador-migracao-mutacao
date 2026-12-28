#!/usr/bin/env bash
# Varredura original: 300 combinações, 50 relevos por combinação, 5000 passos.
# ps e vneigh não participam desta execução.
set -euo pipefail

pp_project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
pp_output_root="$pp_project_dir/experiments/gpu-original"
pp_dry_run=false
pp_evolution_args=()
pp_network=grid
pp_neighbor_radius=1
pp_rewire_probability=0
pp_network_seed=1
while (($#)); do
    case "$1" in
        --dry-run) pp_dry_run=true; shift ;;
        --rewire-probability|--network-seed)
            if (($# < 2)) || [[ -z "$2" ]]; then
                printf 'Erro: %s requer um valor.\n' "$1" >&2; exit 2
            fi
            if [[ "$1" == --rewire-probability ]]; then pp_rewire_probability="$2"; else pp_network_seed="$2"; fi
            pp_network=radial; shift 2 ;;
        --track-individuals)
            pp_evolution_args+=(--track-individuals); shift ;;
        --sample-every|--output-format|--resources|--mutation-rate|--mutation-sigma|--trait-total|--prey-move|--predator-move)
            if (($# < 2)) || [[ -z "$2" ]]; then
                printf 'Erro: %s requer um valor.\n' "$1" >&2; exit 2
            fi
            pp_evolution_args+=("$1" "$2"); shift 2 ;;
        --network)
            if (($# < 2)) || [[ "$2" != grid && "$2" != radial ]]; then
                printf 'Erro: --network requer grid ou radial.\n' >&2; exit 2
            fi
            pp_network="$2"; shift 2 ;;
        --neighbor-radius)
            if (($# < 2)) || [[ -z "$2" ]]; then
                printf 'Erro: --neighbor-radius requer um raio.\n' >&2; exit 2
            fi
            pp_neighbor_radius="$2"; pp_network=radial; shift 2 ;;
        --output-dir)
            if (($# < 2)) || [[ -z "$2" ]]; then
                printf 'Erro: --output-dir requer um diretório.\n' >&2
                exit 2
            fi
            pp_output_root="$2"
            shift 2
            ;;
        --help|-h)
            printf 'Uso: %s [--dry-run] [--output-dir DIRETORIO] [--network grid|radial] [--neighbor-radius R] [--rewire-probability P] [--network-seed S]\n' "$0"
            printf 'Saída: --sample-every N --output-format sqlite|csv. Evolução opcional: --resources N --mutation-rate NU --mutation-sigma SIGMA --trait-total LAMBDA --track-individuals --prey-move P --predator-move P\n'
            printf 'Cada execução cria uma subpasta exclusiva em DIRETORIO (padrão: experiments/gpu-original).\n'
            exit 0
            ;;
        *) printf 'Opção desconhecida: %s\n' "$1" >&2; exit 2 ;;
    esac
done

pp_network_args=(--network "$pp_network")
if [[ "$pp_network" == radial ]]; then
    pp_network_args+=(--neighbor-radius "$pp_neighbor_radius" --rewire-probability "$pp_rewire_probability" --network-seed "$pp_network_seed")
fi

# Reserva atômica: execuções simultâneas também recebem destinos distintos.
pp_output_base="$(realpath -m -- "$pp_output_root")"
pp_timestamp="$(date +%Y%m%d-%H%M%S)"
if "$pp_dry_run"; then
    pp_output_root="$pp_output_base/execucao-$pp_timestamp-PREVIA"
    printf 'Prévia do diretório de dados (não criado): %s\n' "$pp_output_root" >&2
else
    mkdir -p -- "$pp_output_base"
    pp_output_root="$(mktemp -d -- "$pp_output_base/execucao-$pp_timestamp-XXXXXX")"
    printf 'Diretório de dados desta execução: %s\n' "$pp_output_root"
    printf 'Monitorar em outro terminal: python3 %q %q\n' "$pp_project_dir/monitor.py" "$pp_output_root"
fi

# Parâmetros efetivos do ger_linux.py original.
pp_hurst_values=(0.01 0.5 0.99)
pp_k_values=(0.1 1 2 3 4 5 6 7 8 9)
pp_rp_values=(0.01 0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8 0.9)
pp_side=512
pp_prey_death=0.06
pp_predator_death=0.01

# Número de réplicas/passos definido para o novo experimento.
pp_runs=50
pp_steps=5000
pp_terrain_seed=1000
pp_population_seed=2000
# Controle de tempo ativo desta execução: 50% trabalho / pelo menos 50% pausa.
# Não é limite de potência/temperatura nem teto instantâneo do nvidia-smi.
pp_gpu_duty_cycle=0.5
pp_combination=0
pp_total_combinations=$((${#pp_hurst_values[@]} * ${#pp_rp_values[@]} * ${#pp_k_values[@]}))
# Geração MBF usa os CPUs disponíveis; o controle da GPU é independente.
pp_host_threads="$(nproc)"
printf 'Geração dos relevos: %s workers CPU | GPU: alvo médio 50%%\n' "$pp_host_threads" >&2

if ! "$pp_dry_run"; then
    if ! nvidia-smi -L; then
        printf 'CUDA indisponível: o driver NVIDIA precisa funcionar antes de iniciar a varredura.\n' >&2
        exit 1
    fi
    python3 "$pp_project_dir/ger_linux.py" build --backend cuda
fi

# Uma combinação por vez, com até 50 réplicas simultâneas na GPU.
# O backend reduz o lote automaticamente caso a VRAM disponível não comporte 50.
for pp_hurst in "${pp_hurst_values[@]}"; do
    for pp_rp in "${pp_rp_values[@]}"; do
        for pp_k in "${pp_k_values[@]}"; do
            pp_combination=$((pp_combination + 1))
            pp_first_simulation=$(((pp_combination - 1) * pp_runs + 1))
            pp_last_simulation=$((pp_combination * pp_runs))
            pp_command=(
                python3 "$pp_project_dir/ger_linux.py" run
                "${pp_network_args[@]}"
                "${pp_evolution_args[@]}"
                --size "$pp_side" --prey-death "$pp_prey_death" --k "$pp_k"
                --predator-death "$pp_predator_death" --predator-birth "$pp_rp"
                --hurst "$pp_hurst" --terrain-seed "$pp_terrain_seed" --seed "$pp_population_seed"
                --runs "$pp_runs" --steps "$pp_steps" --terrain-per-run
                --threads "$pp_host_threads" --batch-size "$pp_runs" --sample-every 1
                --gpu-duty-cycle "$pp_gpu_duty_cycle"
                --backend cuda --executable "$pp_project_dir/bin/pp-cuda"
                --output-dir "$pp_output_root/h=$pp_hurst/rp=$pp_rp/k=$pp_k"
            )
            if "$pp_dry_run"; then
                printf '%q ' "${pp_command[@]}"
                printf '\n'
            else
                printf '\n[%s/%s] Simulações %s–%s de %s\n' \
                    "$pp_combination" "$pp_total_combinations" "$pp_first_simulation" "$pp_last_simulation" "$((pp_total_combinations * pp_runs))"
                printf 'L=%s | Hurst=%s | k=%s | rp=%s | morte presa=%s | morte predador=%s\n' \
                    "$pp_side" "$pp_hurst" "$pp_k" "$pp_rp" "$pp_prey_death" "$pp_predator_death"
                printf 'Rede: %s | Raio: %s | Reconexão: %s | Semente rede: %s\n' "$pp_network" "$pp_neighbor_radius" "$pp_rewire_probability" "$pp_network_seed"
                if ((${#pp_evolution_args[@]})); then
                    printf 'Mutação/rastreamento/movimento: %s\n' "${pp_evolution_args[*]}"
                fi
                printf 'Réplicas: %s | Passos: %s | GPU: alvo de atividade média 50%% com pausas\n' "$pp_runs" "$pp_steps"
                printf 'Sementes de relevo: %s–%s | Sementes de população: %s–%s\n' \
                    "$pp_terrain_seed" "$((pp_terrain_seed + pp_runs - 1))" "$pp_population_seed" "$((pp_population_seed + pp_runs - 1))"
                printf 'Destino: %s/h=%s/rp=%s/k=%s\n' "$pp_output_root" "$pp_hurst" "$pp_rp" "$pp_k"
                pp_started=$SECONDS
                # Mantém os parâmetros visíveis também nas linhas de progresso.
                # pipefail preserva falhas do simulador ao encaminhar sua saída.
                PYTHONUNBUFFERED=1 "${pp_command[@]}" 2>&1 | while IFS= read -r pp_line || [[ -n "$pp_line" ]]; do
                    printf '[%s/%s | L=%s H=%s k=%s rp=%s morte_presa=%s morte_predador=%s rede=%s raio=%s reconexão=%s semente_rede=%s] %s\n' \
                        "$pp_combination" "$pp_total_combinations" "$pp_side" "$pp_hurst" \
                        "$pp_k" "$pp_rp" "$pp_prey_death" "$pp_predator_death" "$pp_network" "$pp_neighbor_radius" "$pp_rewire_probability" "$pp_network_seed" "$pp_line"
                done
                printf '[%s/%s] Combinação concluída em %s segundos.\n' "$pp_combination" "$pp_total_combinations" "$((SECONDS - pp_started))"
            fi
        done
    done
done
