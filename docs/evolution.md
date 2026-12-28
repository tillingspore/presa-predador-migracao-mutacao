# Mutação, movimento e histórico de indivíduos

A extensão é opcional. Com as opções antigas, o simulador mantém as regras e os
resultados anteriores. As redes de vizinhos são usadas por reprodução, predação
e, quando habilitado, deslocamento explícito. Reconectar arestas não move por
si só nenhum indivíduo.

## Execução pequena para começar

Na raiz do projeto:

```sh
python3 ger_linux.py run \
  --size 64 --prey-death 0.06 --predator-death 0.01 \
  --predator-birth 0.2 --k 0.5 --hurst 0.5 --terrain-seed 1000 --seed 2000 \
  --runs 2 --steps 200 --threads 2 --batch-size 2 --terrain-per-run \
  --resources 2 --mutation-rate 0.001 --mutation-sigma 0.1 \
  --prey-move 0.1 --predator-move 0.1 --track-individuals --backend cpu
```

O gerenciador cria um destino exclusivo e informa seu caminho. Para CUDA,
troque apenas `--backend cpu` por `--backend cuda`; o alvo de atividade média
permanece 50%. Nenhuma simulação de produção é iniciada automaticamente.

Os scripts `configs/rodar_cpu_original.sh` e `configs/rodar_gpu_original.sh`
aceitam essas mesmas opções evolutivas. Por exemplo, para conferir a varredura
original de 15.000 réplicas sem executá-la:

```sh
./configs/rodar_cpu_original.sh --resources 2 --mutation-rate 0.001 \
  --prey-move 0.1 --predator-move 0.1 --track-individuals --dry-run
```

Não há taxa de mutação ou movimento imposta aos scripts antigos: é preciso
passar as opções. Habilitar somente `--track-individuals` rastreia o modelo
original de um recurso sem mudar seus resultados.

## Recursos e traços herdados

- `--resources N`: 1 a 4 campos de recurso por réplica. Sem opções evolutivas,
  permanece 1. Ao fornecer `--mutation-rate`, o gerenciador assume 2, a menos
  que `--resources` seja explícito. O executável nativo exige a quantidade explícita.
- Múltiplos recursos requerem geração MBF; um arquivo externo de recurso ainda
  pode ser usado no rastreamento/movimento de um recurso.
- Cada campo usa o mesmo Hurst e configuração MBF, com semente
  `(terrain_seed + resource_index * 0x9e3779b97f4a7c15) mod 2^64`.
  O primeiro recurso é exatamente o campo original. Cada campo é normalizado
  como no gerador existente, sem salvar sua matriz em disco.
- `resources.json` registra sementes e assinaturas de todos os campos. Em
  `--terrain-per-run`, cada réplica tem seus próprios campos.
- Cada presa possui uma linhagem com vetor K. Todas as presas fundadoras começam
  na linhagem 1, com componentes iguais. Predadores começam na linhagem 2 e
  não sofrem mutação nesta versão.
- `--trait-total LAMBDA`: soma fixa dos K. Padrão: `N * k`, de modo que cada K
  inicial corresponda ao k da configuração. Se explícita, cada K inicial vale
  `LAMBDA/N`; nesse modo, o K global deixa de ser o traço usado pela presa.
- Para N>1, a probabilidade de reprodução da presa é
  `min_l R_l(destino)/(R_l(destino)+K_l(genitor))`. O recurso limitante é avaliado
  no destino, antes de sortear a mutação da prole. Não há consumo/depleção dos
  campos de recurso nesta implementação.

## Mutação e compensação

`--mutation-rate NU` é a probabilidade de mutação por nascimento de presa;
`--mutation-sigma SIGMA` é o **desvio padrão**, não a variância. O padrão 0.1
corresponde à variância 0.01 discutida na dissertação. Mutação positiva requer
pelo menos dois recursos.

Após reprodução bem-sucedida:

1. A prole herda o vetor parental e recebe um novo ID individual.
2. Com probabilidade NU, escolhe-se uniformemente uma componente a.
3. Sorteia-se `K_a* ~ Normal(K_a, SIGMA²)` por Box–Muller.
4. Preserva-se o K sorteado e reajustam-se os demais proporcionalmente:
   `K_b' = K_b * (LAMBDA - K_a*) / (LAMBDA - K_a)` para b diferente de a.
5. Aceita-se apenas uma proposta com todas as componentes maiores que
   `epsilon = LAMBDA * 1e-12`. O sorteio da componente não é repetido a cada
   tentativa; apenas a proposta gaussiana. Após 100.000 propostas inválidas,
   a execução falha explicitamente, sem cortar valores ou descartar silenciosamente
   a mutação.
6. Se os traços mudaram, registra-se uma nova linhagem, descendente da parental.
   O genitor e os demais indivíduos da linhagem antiga não são modificados.

A distribuição efetiva é condicionada à admissibilidade, não uma gaussiana
irrestrita. SIGMA=0 produz descendentes geneticamente iguais, sem criar novas
linhagens artificiais. A soma é conservada dentro da precisão de ponto flutuante.
O trade-off impede melhora simultânea de todos os K sem compensação, não
proíbe toda estratégia generalista nem garante coexistência.

O RNG mutacional é separado do RNG dos eventos demográficos: PCG32 com a
semente populacional XOR `0x9e3779b97f4a7c15`, mantendo a regra de stream da
réplica. Modelo, parâmetros e receita constam de `experiment.json`/`ensemble.json`.

## Movimento efetivo

`--prey-move P` e `--predator-move P` ficam em [0,1], com padrão zero.

Em cada evento de sítio ocupado, primeiro é testada a mortalidade. Se o indivíduo
sobreviver, sorteia-se a tentativa de movimento. Se escolhida, ele seleciona
uniformemente um vizinho vazio e se desloca, preservando ID e linhagem. Se
não houver espaço, permanece parado. Uma tentativa de movimento substitui a
reprodução/predação **naquele evento**, inclusive quando não há destino livre.
Se não escolher movimento, seguem as regras anteriores de reprodução/ataque.

Cada passo continua correspondendo a N sorteios de sítio com reposição. Portanto,
as taxas são chances por evento condicionado à sobrevivência, não garantias de
uma única tentativa por indivíduo por passo. Um indivíduo pode agir várias vezes.
Não há preferência por recursos/risco, memória, energia ou custo de distância
nesta versão. Destinos ligados por reconexões podem estar fisicamente distantes.
O nascimento de um predador após predação é prole do predador atacante; não é
conversão genética da presa nem movimento do atacante.

## SQLite por réplica

O formato principal agora é `results.sqlite`, com população, abundância por
linhagem e diversidade mesmo sem histórico individual. Consulte
[armazenamento e consultas](sqlite-results.md). Com `--track-individuals`, todas
as presas e predadores também são rastreados:

- `--terrain-per-run`: `run-000000/results.sqlite`, `run-000001/results.sqlite`, etc.
- Relevo compartilhado, uma réplica: `results.sqlite`.
- Relevo compartilhado, várias réplicas: `results.run0.sqlite`, etc.

Os números individuais são locais, mas novos bancos registram UUID do experimento
e índice da réplica. A chave global é `(experiment_id, replica_id, id)`, independente
do caminho do arquivo; consulte [identidade e exportação](sqlite-results.md#identidade-entre-experimentos-e-réplicas).

| Tabela/visão | Conteúdo |
|---|---|
| `run` | Parâmetros evolutivos, sementes populacionais, tamanho, instante observado e estado |
| `individuals` | ID, progenitor, linhagem, nível trófico, posição de nascimento e atual/última, nascimento, morte, causa e predador responsável |
| `species` | Linhagem, linhagem ancestral, nível trófico e instante de origem |
| `traits` | K de cada recurso por linhagem de presa |
| `movements` | Cada deslocamento: indivíduo, instante, origem e destino |
| `individual_lifetimes` | Tempos em passos, duração observada, posição x/y e indicador de censura |
| `species_stats` | Nascimentos, mortes, sobreviventes, origem, extinção e persistência observada por linhagem |

`trophic`: 1=presa, 2=predador. `death_cause`: 1=mortalidade natural, 2=predação.
Progenitor nulo identifica os fundadores, registrados no instante inicial zero.
Não há reprodução sexuada nem um segundo progenitor.

O relógio `tick=(passo-1)*N+evento+1` distingue eventos dentro de cada passo;
tempo em passos é `tick/N`. Sobreviventes têm `death_tick=NULL`: sua duração
é uma observação censurada, não a duração completa da vida. Fundadores são
observados desde a inicialização; o modelo não atribui uma idade anterior.
A persistência de uma linhagem é distinta da longevidade dos seus indivíduos.

Os eventos permitem reconstruir estados passados sem snapshots repetidos de
cada indivíduo em todo passo. A posição atual/última fica em `individuals`;
`birth_cell` e `movements` preservam a trajetória. IDs nunca são reutilizados.

Os registros são transacionais, com no máximo 16.384 eventos demográficos por
bloco de gravação. Uma queda abrupta pode deixar somente o prefixo já confirmado;
o banco continuará com estado `running`, em vez de declarar mortes fictícias.
Use também `status.txt` do experimento para distinguir execução interrompida ou
falha. O banco **não é um checkpoint de retomada**: estados internos dos RNGs
não são armazenados a cada bloco. Replay reinicia pela receita registrada.

## Consultar sem modificar o banco

```sh
python3 genealogy.py summary /caminho/run-000000
python3 genealogy.py individual /caminho/run-000000 --id 123 --limit 20
python3 genealogy.py species /caminho/run-000000 --id 3
```

Também é possível passar o arquivo SQLite diretamente. O utilitário abre o banco
em modo somente leitura. Separa indivíduos mortos dos sobreviventes no ranking
de duração e mostra ascendentes, filhos, movimentos e traços. Listas são limitadas;
os dados completos continuam disponíveis para consultas SQL, por exemplo:

```sql
-- Vidas encerradas mais longas; duração observada dos fundadores começa em t=0.
SELECT id, parent_id, species_id, observed_lifetime
FROM individual_lifetimes
WHERE death_tick IS NOT NULL
ORDER BY observed_lifetime DESC LIMIT 20;

-- Linhagens extintas: não misturar persistência encerrada com censurada.
SELECT * FROM species_stats
WHERE alive = 0 ORDER BY observed_persistence DESC LIMIT 20;

-- Trajetória de um indivíduo.
SELECT tick, from_cell, to_cell FROM movements
WHERE individual_id = 123 ORDER BY tick;
```

## Custo, reprodução e validação

O rastreamento pode produzir bancos muito grandes: armazenamento cresce com
indivíduos nascidos e deslocamentos, não apenas com o tamanho inicial da matriz.
Não existe amostragem ou descarte silencioso de eventos. Faça um piloto pequeno
antes de rastrear as 15.000 réplicas da varredura completa. Os campos de relevo
continuam regeneráveis, mas o histórico de indivíduos demanda espaço próprio.

CPU usa um banco por réplica, evitando disputa entre threads por um único SQLite.
CUDA mantém indivíduos e traços na GPU, transmite os eventos em blocos limitados
e grava SQLite na CPU. O lote considera esse consumo adicional de VRAM. A cópia
e gravação do histórico podem reduzir substancialmente a aceleração; não há
promessa de desempenho igual ao modo sem rastreamento. As pausas de GPU continuam.

O replay compara assinaturas dos resultados no formato registrado, receitas dos recursos e bancos SQLite.
A comparação exata continua exigindo o mesmo executável, bibliotecas e backend.
As funções transcendentais da gaussiana podem diferir entre CPU e CUDA; identidade
bit a bit entre backends não é presumida. O rastreamento, por si só, não consome
sorteios demográficos ou mutacionais.

Testes cobrem conservação de indivíduos por movimento, parentesco, reconstrução
das populações a partir dos registros, integridade SQLite, soma dos K,
reprodução por metadados e neutralidade do rastreamento. Testes CUDA são
condicionais à disponibilidade real do dispositivo/driver.

Dependências de compilação: FFTW e SQLite3 (biblioteca e headers), além de OpenMP
para CPU e toolkit/driver NVIDIA para CUDA. O utilitário de consulta usa apenas
a biblioteca padrão do Python.
