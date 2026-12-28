#!/usr/bin/env python3
"""Read-only terminal monitor for manager telemetry (Python standard library)."""
import argparse
import json
from pathlib import Path
import sys
import time


def render(data):
    destination = Path(data['destination'])
    status = data['status']
    try:
        status = (destination / 'status.txt').read_text().strip()
    except OSError:
        pass
    now = time.time()
    elapsed = max(0, data.get('finished', now) - data['started'])
    simulation = data['simulation']
    total = simulation['runs'] * simulation['steps']
    done = sum(data['progress'].values())
    if data['status'] == 'native_complete':
        done = total
    percent = 100 * done / total if total else 0
    eta = f'{elapsed * (total - done) / done:.0f}s (estimativa)' if 0 < done < total else '—'
    lines = [f"Destino: {destination}",
             f"Estado: {status} | backend: {data['backend'] or simulation['backend']} | PID: {data['pid']}",
             f"Tempo nativo: {elapsed:.1f}s | Progresso registrado: {percent:.1f}% | Restante: {eta}",
             f"Última atualização: {max(0, now-data['updated']):.0f}s atrás | Réplicas: {simulation['runs']} | Passos: {simulation['steps']}",
             'Relevo: ' + json.dumps(data['terrain'], ensure_ascii=False),
             'Biologia: ' + json.dumps(data['biology'], ensure_ascii=False),
             f"Workers: {simulation['threads']} | Lote: {simulation['batch_size']} | Semente população: {simulation['seed']} | GPU duty: {simulation.get('gpu_duty_cycle', '—')}"]
    if data['status'] == 'running' and data['pid']:
        try:
            proc = Path(f"/proc/{data['pid']}/status").read_text().splitlines()
            lines.append('Processo: ' + ' | '.join(x.strip() for x in proc if x.startswith(('VmRSS:', 'Threads:'))))
        except OSError:
            lines.append('Processo não encontrado; telemetria pode ter sido interrompida.')
    lines.append(f"Rede: {simulation.get('network', 'grid')} | Raio: {simulation.get('neighbor_radius', 1)} (espaçamentos da matriz) | Reconexão: {simulation.get('rewire_probability', 0)} | Semente rede: {simulation.get('network_seed', 1)}")
    lines.append(f"Resultados: {simulation.get('output_format', 'csv')} | Amostragem: {simulation.get('sample_every', 1)} passos")
    if "resources" in simulation:
        lines.append(f"Recursos: {simulation['resources']} | Mutação: {simulation['mutation_rate']} | Sigma: {simulation['mutation_sigma']} | Soma K: {simulation['trait_total']} | Histórico individual: {simulation.get('track_individuals', False)}")
        lines.append(f"Movimento presa: {simulation.get('prey_move', 0)} | Movimento predador: {simulation.get('predator_move', 0)}")
    if data['progress']:
        lines.append('Passo por réplica: ' + ', '.join(f'{key}:{value}' for key,value in sorted(data['progress'].items(), key=lambda item:int(item[0]))))
    if data['populations']:
        lines.append('Populações CPU na última amostra (réplica: passo/presas/predadores): ' + ', '.join(f"{k}: {v['step']}/{v['prey']}/{v['predators']}" for k,v in data['populations'].items()))
    lines.append('Última mensagem: ' + data['last_message'])
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path, help='Pasta da varredura ou de uma combinação')
    parser.add_argument('--once', action='store_true', help='Exibe uma vez e termina')
    args = parser.parse_args()
    try:
        while True:
            paths = list(args.directory.rglob('.*.telemetry.json'))
            sibling = args.directory.parent / f'.{args.directory.name}.telemetry.json'
            if sibling.is_file():
                paths.append(sibling)
            records = []
            for path in paths:
                try:
                    records.append(json.loads(path.read_text()))
                except (OSError, ValueError):
                    continue
            if sys.stdout.isatty() and not args.once:
                print('\033[2J\033[H', end='')
            print(f'Telemetria local — {len(records)} combinações registradas')
            if records:
                active = [r for r in records if r['status'] in ('starting', 'running')]
                for data in sorted(active or records, key=lambda r:r['updated'], reverse=True)[:4]:
                    print(render(data), '\n')
            else:
                print('Aguardando telemetria de novas execuções...')
            if args.once:
                return
            time.sleep(2)
    except KeyboardInterrupt:
        return


if __name__ == '__main__':
    main()
