# Resultados científicos em SQLite

Diagrama: [schema.dbml](schema.dbml). Abra [dbdiagram.io](https://dbdiagram.io/)
e cole o conteúdo do arquivo no editor DBML. O desenho inclui tabelas, chaves,
índices, parentesco e predação. `results` representa o banco de uma réplica;
`ensemble` representa o arquivo separado de resumo. As caixas em `views` são
consultas derivadas, identificadas nas notas; não são tabelas adicionais.
O arquivo serve para visualização, não para migrar ou recriar o banco.

Novas execuções com `ger_linux.py run` usam **SQLite por padrão**, tanto em CPU
quanto em CUDA. Cada réplica possui um banco independente. Não há um banco global
recebendo escritas concorrentes de todas as simulações.

## Arquivos e compatibilidade

- `--terrain-per-run`: `run-000000/results.sqlite`, `run-000001/results.sqlite`, etc.
- Uma réplica com relevo compartilhado: `results.sqlite`.
- Várias réplicas com relevo compartilhado: `results.run0.sqlite`, etc.
- Lotes com relevos independentes: `summary.sqlite`, com média e desvio padrão
  amostral dos totais populacionais entre réplicas. Uma única réplica tem desvio
  padrão `NULL`, pois o estimador amostral não está definido nesse caso.

CSV deixa de ser gerado automaticamente. `--output-format csv` seleciona o
formato anterior para compatibilidade. O executável nativo `bin/pp` mantém seu
padrão histórico CSV; o gerenciador seleciona SQLite explicitamente. Os scripts
`configs/rodar_cpu_original.sh` e `configs/rodar_gpu_original.sh` usam o novo padrão
do gerenciador e aceitam `--sample-every` e `--output-format`.

Experimentos existentes não são alterados. O replay preserva o formato e seleciona
o binário original. Binários antigos não aceitam novas execuções SQLite.

Os pequenos manifestos JSON, assinaturas e logs continuam separados para descoberta,
auditoria e compatibilidade do replay. A tabela `metadata` também contém a receita
completa `experiment.json` e, quando aplicável, `resources.json`. O banco inclui os
parâmetros e sementes; os relevos continuam regeneráveis, sem guardar suas matrizes.
Executáveis e bibliotecas necessários ao replay não são inseridos no banco.

## Conteúdo do banco

| Tabela/visão | Conteúdo |
|---|---|
| `run` | Semente populacional, stream, tamanho, parâmetros evolutivos, intervalo de amostragem, passos solicitados, flags de histórico e estado |
| `metadata` | Documentos JSON de configuração, identidade do programa, rede e receita dos recursos |
| `population` | `time`, `presa`, `predador` |
| `lineage_population` | `time`, `species_id`, `abundance` para linhagens vivas na amostra |
| `diversity` | Número de linhagens vivas de cada nível trófico, Shannon das presas e Simpson das presas (`1 - sum(p²)`) |
| `species`, `traits` | Ancestralidade das linhagens e vetor K por linhagem |
| `species_stats` | Contadores acumulados e persistência observada; quando eventos não são capturados, campos históricos indisponíveis ficam `NULL` |
| `individuals`, `movements`, `individual_lifetimes` | Histórico individual, somente com `--track-individuals` |

`species_id` representa uma **linhagem mutacional**, não uma definição biológica
de espécie. Predadores ainda não sofrem mutação. Shannon usa logaritmo natural.
Para população de presas vazia, ambos os índices são registrados como zero por
convenção. Diversidade de linhagens não é uma medida de distância entre vetores K.

`lineage_population` é esparsa: ausência de uma linhagem em um **instante presente
em `population`** significa abundância zero. Um instante não amostrado não deve
ser interpretado como zero. A tabela inclui as linhagens de presas e predadores.

Na execução evolutiva, contadores são atualizados por nascimento/morte e a memória
de abundância mantém apenas linhagens vivas. Consultar `species_stats` não precisa
agrupar todos os indivíduos mortos. No modelo original sem rastreamento, os totais
continuam usando o caminho original; não se introduz captura de eventos só para
salvar a população. Nesse caso, os totais históricos de nascimentos/mortes ficam
`NULL`, e a abundância corrente vem da última amostra.

## Amostragem e histórico

`--sample-every 100` grava população, abundâncias e diversidade a cada 100 passos,
além do estado inicial e do estado final. Com 100.000 passos são 1.001 amostras
populacionais por réplica. O número de linhas de abundância depende de quantas
linhagens estão vivas em cada amostra.

A amostragem **não reduz o histórico individual**: com `--track-individuals`, todos
os nascimentos, mortes e deslocamentos continuam gravados. Sem essa opção, as
séries por linhagem e os traços continuam disponíveis nas execuções evolutivas,
mas as tabelas de indivíduos e movimentos ficam vazias.

`--no-output` suprime as séries amostradas. O banco conserva configuração e, se
solicitado, histórico individual completo. Nesse modo, sem rastreamento individual,
não se deve esperar um histórico de linhagens evoluídas.

## Exemplo pequeno

```sh
python3 ger_linux.py run \
  --size 64 --prey-death 0.06 --predator-death 0.01 \
  --predator-birth 0.2 --k 0.5 --hurst 0.5 --terrain-seed 1000 --seed 2000 \
  --runs 2 --terrain-per-run --steps 1000 --sample-every 100 \
  --resources 2 --mutation-rate 0.001 --threads 2 --backend cpu
```

Acrescente `--track-individuals` para genealogia completa. Para CUDA, troque
`--backend cpu` por `--backend cuda`; o alvo de atividade média permanece 50%.
Para um lote maior, `--runs 50 --steps 100000 --sample-every 100` mantém as mesmas
regras de armazenamento. Não há estimativa automática de espaço nem garantia de
que o histórico completo caiba no disco: faça primeiro um piloto representativo.

## Consultas rápidas, sem alterar os dados

```sh
python3 ger_linux.py analyze /caminho/run-000000 --start 100 --end 1000 --limit 10
python3 ger_linux.py analyze /caminho/run-000000 --species 3 --start 100 --end 1000
python3 genealogy.py summary /caminho/run-000000
python3 genealogy.py individual /caminho/run-000000 --id 123
```

`analyze` retorna amostras limitadas em JSON; ele não calcula uma média do intervalo.
A consulta por linhagem retorna apenas abundâncias positivas. Para agregações,
use SQL diretamente em modo somente leitura:

```sql
-- Média populacional sobre as amostras do intervalo (não ponderada pelo tempo).
SELECT AVG(presa), AVG(predador) FROM population WHERE time BETWEEN 1000 AND 5000;

-- Série de uma linhagem, incluindo zeros em tempos amostrados.
SELECT p.time, COALESCE(l.abundance, 0) AS abundance
FROM population p LEFT JOIN lineage_population l
  ON l.time=p.time AND l.species_id=3
WHERE p.time BETWEEN 1000 AND 5000 ORDER BY p.time;

-- Diversidade das presas.
SELECT time, prey_lineages, prey_shannon, prey_simpson
FROM diversity WHERE time BETWEEN 1000 AND 5000 ORDER BY time;

-- Parâmetros e receita completa do experimento.
SELECT json FROM metadata WHERE name='experiment.json';
```

As chaves por tempo e o índice de cobertura `(species_id, time, abundance)`
permitem acessar intervalos e linhagens sem varrer todo o banco. Consultas amplas,
como exportar todo o histórico, continuam proporcionais ao volume solicitado.

## Exportação CSV sob demanda

```sh
python3 ger_linux.py export /caminho/run-000000 --table population --output populacao.csv
python3 ger_linux.py export /caminho/run-000000 --table lineages --output linhagens.csv
python3 ger_linux.py export /caminho/run-000000 --table diversity --output diversidade.csv
python3 ger_linux.py export /caminho/summary.sqlite --table summary --output medias.csv
```

Também há `individuals`, `species`, `traits` e `movements`. A exportação lê linhas
em fluxo e recusa sobrescrever um arquivo existente. Ela não muda o banco.

## Desempenho e integridade

Dados são inseridos com statements preparados e transações. O simulador grava
amostras prontas; a análise não precisa reconstruí-las a partir da genealogia.
As séries CPU são gravadas durante a execução, sem acumular todos os passos na
memória. CUDA evolutivo também transfere/grava amostras durante a execução; o
caminho original CUDA conserva o buffer compacto de totais até o fim do lote.

SQLite melhora o acesso seletivo e a organização; não garante que toda consulta
seja instantânea nem que simular seja mais rápido. Captura de eventos na GPU,
escrita em disco e muitas linhagens por amostra têm custo. O intervalo de amostragem
controla esse volume sem mudar a dinâmica ou consumir números aleatórios extras.

O replay verifica assinaturas dos bancos gerados e do resumo do lote. Para relevo
externo, usa assinatura lógica das tabelas científicas, permitindo relocalizar o
mesmo arquivo sem confundir mudança de caminho com mudança de resultado. Execuções
interrompidas deixam o prefixo transacional disponível e estado `running`/falha;
o banco não é um checkpoint para continuar os estados internos dos RNGs.

## Identidade entre experimentos e réplicas

Novos experimentos usam UUID v4 em `run.experiment_id` e índice inteiro em
`run.replica_id` (esquema SQLite 3). O UUID é criado independentemente dos RNGs
da dinâmica e do relevo: não muda os resultados científicos. A mesma receita
executada novamente por `run` recebe outro UUID. A unicidade depende da geração
aleatória de UUID; não há um cadastro central entre máquinas.

Todas as réplicas de um experimento compartilham o UUID e têm índices distintos,
mesmo quando executadas em lotes menores. Os valores estão também nos manifestos
e assinaturas por réplica. `summary.sqlite` contém `experiment_identity`.

A chave de um indivíduo é **(experiment_id, replica_id, id)**; a chave de seu
progenitor é **(experiment_id, replica_id, parent_id)**. Copiar ou mover o banco
não muda essas chaves. Os IDs locais e as foreign keys locais continuam compactos.
A view `individual_identity` expõe o escopo e as chaves textuais:

```sql
SELECT experiment_id, replica_id, id, individual_key, parent_id, parent_key
FROM individual_identity WHERE id=123;
```

`individual_key` e `parent_key` usam `UUID:replica:individuo`. `species_key` usa
`UUID:replica:linhagem`; pertence a outro domínio e não deve ser comparada a uma
chave de indivíduo. `killer_key` identifica o predador responsável pela morte.

Ao consolidar bancos em uma tabela própria, use chave primária composta
`(experiment_id, replica_id, id)` e uma foreign key composta
`(experiment_id, replica_id, parent_id)` apontando para essa chave. Nunca faça
joins entre experimentos usando apenas os números locais.

```sh
python3 ger_linux.py export /caminho/run-000000 --table individuals_global --output genealogia-global.csv
python3 ger_linux.py export /caminho/run-000000 --table individuals --with-identity --output individuos.csv
python3 ger_linux.py export /caminho/run-000000 --table population --with-identity --output populacao-com-origem.csv
```

`--with-identity` acrescenta UUID e réplica às linhas exportadas de bancos de
réplica. A exportação simples conserva as colunas anteriores por compatibilidade.
`analyze` e `genealogy.py` também informam o escopo na resposta JSON.

**Replay preserva UUID e índice da réplica**, inclusive quando apenas uma réplica
do lote é repetida. Ele representa a reprodução do mesmo experimento, não uma
nova amostra independente. Ao importar original e replay, deduplique pela chave
composta; não some ambas as cópias como observações distintas.

Arquivos antigos não são modificados nem recebem identidade retroativamente.
Continuam consultáveis e reproduzíveis com seus binários originais; sua identidade
global permanece ausente. A exportação com `--with-identity` recusa esses bancos
em vez de inventar uma identidade diferente a cada consulta.
