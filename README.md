# Presa–predador com migração e mutação

Simulador presa–predador em grade periódica, com relevo de recursos MBF
(movimento browniano fracionário), em CPU (C++17/OpenMP) e GPU (CUDA).

- **Migração:** deslocamento explícito de presas e predadores para sítios
  vizinhos vazios (`--prey-move`, `--predator-move`).
- **Mutação:** presas herdam um vetor K sobre 2 a 4 recursos, com soma fixa
  (`--resources`, `--mutation-rate`, `--mutation-sigma`, `--trait-total`).
- **Genealogia:** linhagens, parentesco e histórico individual em SQLite
  (`--track-individuals`).
- **Vizinhança:** grade de quatro vizinhos ou radial, com reconexão opcional.
- **Reprodução:** experimentos repetidos e verificados a partir dos metadados.

Sem as opções de migração e mutação, roda o modelo básico de um recurso.

## Requisitos

Linux, Python 3.11+, Make, compilador C++17, FFTW3 e SQLite3 (biblioteca e
headers). OpenMP habilita múltiplas threads. CUDA requer também o toolkit,
GPU NVIDIA compatível e driver funcional.

## Começar

```sh
python3 ger_linux.py doctor
make            # compila bin/pp
make test
```

Execução pequena com migração e mutação:

```sh
python3 ger_linux.py run \
  --size 64 --prey-death 0.06 --predator-death 0.01 \
  --predator-birth 0.2 --k 0.5 --hurst 0.5 --terrain-seed 1000 --seed 2000 \
  --runs 2 --steps 200 --threads 2 --batch-size 2 --terrain-per-run \
  --resources 2 --mutation-rate 0.001 --mutation-sigma 0.1 \
  --prey-move 0.1 --predator-move 0.1 --track-individuals --backend cpu
```

Os valores são de demonstração. O resultado fica em uma pasta nova em
`experiments/`. Para GPU, use `--backend cuda` (testes: `make test-cuda`).

## Consultar e repetir

```sh
python3 ger_linux.py analyze experiments/<execucao>/run-000000
python3 genealogy.py summary experiments/<execucao>/run-000000
python3 ger_linux.py replay experiments/<execucao> --output-dir experiments/repeticao
python3 monitor.py <pasta-criada-pelos-scripts-de-configs>
```

## Estrutura

| Caminho | Conteúdo |
|---|---|
| `src/` | Motor C++/CUDA: dinâmica, migração, mutação, genealogia |
| `pp_manager/`, `ger_linux.py` | Gerenciador de experimentos e replay |
| `MBF/` | Gerador de relevo usado pelo simulador |
| `genealogy.py`, `monitor.py` | Consulta de linhagens e painel de execução |
| `configs/` | Varredura de 300 combinações, CPU e GPU |
| `examples/` | Configuração de demonstração |
| `tests/` | Testes do motor e do gerenciador |
| `docs/` | Documentação detalhada |

## Documentação

- [Mutação, migração e histórico de indivíduos](docs/evolution.md)
- [Resultados em SQLite](docs/sqlite-results.md) e [esquema](docs/schema.dbml)
- [Vizinhança radial e reconexões](docs/vizinhanca.md)
- [Motor e metadados](docs/simulator.md)
- [Varredura completa](configs/README.md)
