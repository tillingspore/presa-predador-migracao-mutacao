> Referência da interface nativa. Para gerenciar experimentos, consulte
> [o guia principal](../README.md) e use `ger_linux.py`. Os fontes ficam em `src/`.

# Simulação presa–predador

## Compilar e executar

```sh
make
./pp                         # input/input.i, 1 simulação, 10000 passos
./pp --runs 1000 --threads 8 --batch-size 32 --seed 42
make test
```

Requer C++17 e FFTW3 (usada pela integração com o MBF). O Makefile habilita OpenMP para executar simulações independentes
em paralelo. Para compilar sem OpenMP: `make -B cpu OMPFLAGS=`. Uma única simulação
continua sequencial; use `--runs` para aproveitar múltiplos núcleos.

A configuração mantém as sete linhas do programa original:

```text
caminho/do/relevo.dat
caminho/da/saida.csv
64
0.1
0.5
0.1
0.5
```

A ordem é: relevo, saída, lado da grade, mortalidade da presa, k,
mortalidade do predador, reprodução do predador. Caminhos são relativos ao
diretório de execução. O relevo contém `lado²` números não negativos em ordem
de linhas. Mortalidades e reprodução do predador devem estar em `[0,1]`;
`k >= 0` e `k + recurso > 0` em cada célula. Há uma configuração de
demonstração em `examples/generated.i`.

O CSV mantém `time,presa,predador`. Para uma simulação, o caminho de saída é
usado diretamente; para várias, os arquivos são `saida.csv.run0.csv`,
`saida.csv.run1.csv`, etc. Arquivos existentes nesses caminhos são sobrescritos.

Opções:

- `--input ARQUIVO`: configuração (padrão `input/input.i`).
- `--runs N`: número de simulações independentes (padrão 1).
- `--steps N`: passos completos; grava o estado inicial e o estado após cada
  passo (padrão 10000; aceita zero).
- `--seed N`: semente de 64 bits (padrão 1). O índice da simulação identifica
  sua sequência aleatória; threads e divisão em lotes não mudam os resultados.
- `--threads N`: número de threads OpenMP.
- `--batch-size N`: simulações simultâneas por lote (padrão 64).
- `--sample-every N`: intervalo de gravação; inclui sempre o estado inicial
  e final, sem alterar a dinâmica.
- `--no-output`: executa sem armazenar/gravar séries, útil para benchmarks.
- `--backend auto|cpu|cuda`: seleção do backend (padrão `auto`).
- `--gpu-duty-cycle F`: fração de atividade média pretendida para esta execução
  CUDA (padrão `0.5`, intervalo `0.01` a `1`). Não afeta o cálculo em CPU.

## CUDA

```sh
make cuda
./pp-cuda --backend cuda --runs 4096 --batch-size 512 --sample-every 10
```

Requer toolkit CUDA, GPU NVIDIA compatível e driver funcional. Para selecionar
uma arquitetura ao compilar, configure, por exemplo,
`NVCCFLAGS='-O3 -std=c++17 -arch=sm_86'`, conforme sua GPU. `--backend cuda`
falha explicitamente se CUDA estiver indisponível; `auto` usa CPU nesse caso.
A heurística de `auto` só considera GPU quando há pelo menos 256 simulações
por lote. Esse limiar não é uma medição de desempenho da sua GPU.

Cada thread CUDA processa uma réplica independente, com eventos sequenciais e
estado aleatório próprio. A grade na GPU usa disposição por célula/réplica.
Com pausas habilitadas, cada kernel avança um passo, sincroniza e aguarda
`tempo_de_trabalho * (1/F - 1)`. O tempo medido inclui overhead de CPU, tornando
o controle conservador. Inicialização e transferências também recebem pausas.
Não é uma medição de utilização nem um teto instantâneo de potência ou
temperatura: durante um kernel o uso pode chegar a 100%, e outros programas
não são controlados. O limite não reduz a reserva de VRAM.
Com `F=1`, os kernels avançam até oito passos por chamada; não há cópias CPU/GPU por
evento. A topologia e as probabilidades são compartilhadas entre réplicas.
Lotes pequenos ou grades grandes podem ser mais rápidos na CPU: compare os
tempos com o mesmo número de simulações, passos, semente e opções de saída.
Não há garantia de aceleração CUDA; este backend precisa de medição na GPU alvo.

Memória aproximada por lote (N = lado², B = tamanho do lote, S = amostras):
`N*B + 20*N + 8*S*B` bytes, além dos estados aleatórios e overhead. O histórico
é omitido com `--no-output`. CUDA também mantém uma cópia do histórico e dos
dados fixos na CPU. Reduza o lote ou aumente `--sample-every` se faltar memória.

## Mudanças de desempenho e dinâmica

- Grades contíguas de um byte por célula, sem limite fixo de 512×512.
- Vizinhos periódicos e probabilidade `recurso / (k + recurso)` pré-calculados.
- Contadores incrementais eliminam as duas varreduras da grade por passo.
- Escolha direta de um vizinho vazio elimina o laço de tentativas rejeitadas.
- PCG32 independente por réplica substitui o estado global de `rand()`.
- Sem trabalho de eventos quando ambas as populações estão extintas.

A dinâmica continua assíncrona: um evento seleciona uma célula aleatória,
podendo causar morte, reprodução ou predação. Atualizar células da mesma
réplica simultaneamente poderia alterar esse modelo, portanto o paralelismo
é entre réplicas.

Foram corrigidos os índices que incluíam `lado`, o contorno periódico que não
tratava `índice == lado`, e o laço que executava `N+1` eventos. Agora cada
passo tem exatamente `N` eventos e todos os índices pertencem à grade. As
probabilidades usam sorteio em `[0,1)`, com zero impossível e um certo; o
original usava 101 valores e permitia eventos com probabilidade zero.
Por essas correções e pelo novo RNG, as trajetórias não são compatíveis com
as do programa antigo. Não se deve interpretar uma comparação de tempos
como comparação de trajetórias idênticas.

## Validação

`make test` verifica bordas periódicas, vetores de referência do RNG,
contadores contra recontagem da grade, layouts contíguo e intercalado,
probabilidades extremas, reprodutibilidade entre threads/lotes, amostragem,
CSV e entradas inválidas. `make test-cuda` compila CUDA, repete os testes de
integração e compara CPU/GPU se houver dispositivo disponível.

## Gerar na hora e guardar apenas metadados

```sh
./pp --input input/input.i \
    --generate-terrain experimentos/execucao01 \
    --hurst 0.1 --terrain-seed 42 --seed 123 \
    --runs 8 --threads 4
```

Os números acima são exemplos. L, mortalidades, k e reprodução vêm do seu
`input/input.i`. Para L=512, a terceira linha deve ser `512`. As primeiras
duas linhas continuam obrigatórias, mas seus caminhos são ignorados nesse
modo: o relevo é gerado em memória, e os CSVs ficam dentro do experimento.
Sem `--generate-terrain`, continua disponível a leitura de um `.dat` existente.

**O modo gerado não salva o relevo, nem em arquivo temporário.** Guarda a
receita completa e assinaturas de verificação. `--hurst` e `--terrain-seed`
são obrigatórios. A semente do relevo aceita inteiros negativos (convertidos
para uint64, como no MBF). `--seed` controla a população separadamente.

A normalização do relevo é para `[0,1]`, portanto esse modo requer **k > 0**.
`alpha` fica em 1, pois não modifica o campo no gerador MBF.
`--terrain-periodic` ativa o domínio FFT periódico; sem ele, usa o recorte
padrão. Cada lote compartilha um único relevo; cada réplica possui seu próprio
fluxo PCG32 identificado pelo índice, começando em zero. Para variar o relevo,
use outra semente de relevo em um novo experimento.

### Arquivos arquivados

O diretório de destino não pode existir previamente. Ele recebe:

- `experiment.json`: esquema versão 2; L, Hurst, sementes, normalização,
  condição de contorno do gerador, alpha, parâmetros biológicos, algoritmos
  aleatórios, passos, amostragem, réplicas, threads, lote e backend. Registra
  também o compilador, versão FFTW e assinaturas do executável e das bibliotecas
  dinâmicas com caminho absoluto carregadas no início do processo (Linux).
- `replicates.jsonl`: uma linha por simulação, com índice, semente, fluxo do
  RNG, referência à receita compartilhada e assinatura do CSV correspondente.
  É publicado ao concluir o lote, sem duplicar o relevo ou a receita por réplica.
- `population.csv` ou `population.csv.runN.csv`: resultados, quando habilitados.
- `status.txt`: `running` durante a execução e `complete` ao concluir.

Não são criados `terrain.dat` ou uma cópia de `input.i`. Os parâmetros desse
arquivo já constam no JSON. `--no-output` permite guardar **somente metadados**;
nesse caso a assinatura do CSV é nula. Os metadados crescem com o número de
réplicas e bibliotecas identificadas, não com o número de células.

As assinaturas usam **FNV-1a de 64 bits**, para detectar divergências acidentais,
não para segurança criptográfica. O relevo é identificado pela sequência dos
bits float32 em ordem little-endian, exatamente na ordem usada na simulação.

### Repetir a partir dos metadados

```sh
python3 replay.py experimentos/execucao01 --output-dir experimentos/repeticao01
```

O script:

1. Verifica as assinaturas do executável e bibliotecas com `pp --build-info`.
2. Reconstrói a configuração usando apenas `experiment.json` e regenera o
   relevo em memória, com a semente original.
3. Compara sua assinatura **antes dos eventos**. Divergências cancelam a
   execução, sem criar o diretório de destino.
4. Executa as réplicas e compara as assinaturas dos resultados com
   `replicates.jsonl`, quando disponível. Divergências retornam erro e deixam
   o destino com status `verification-failed`.

A repetição funciona após mover o diretório, apagar a configuração original
ou apagar os CSVs originais; preserve `experiment.json` e `replicates.jsonl`.
Se a execução original não terminou, o arquivo final de réplicas pode estar
ausente; o script avisa que não pôde comparar os resultados finais.
Para uma execução CUDA, use `--executable ./pp-cuda`. O backend registrado é
respeitado. A geração continua na CPU.

O objetivo é reprodução com **o mesmo programa e ambiente numérico**. Preserve
o binário/código e as dependências: os hashes identificam esses componentes,
mas não armazenam cópias. A repetição recusa um executável recompilado ou
bibliotecas diferentes; não promete identidade em outras arquiteturas/GPUs.
Mesmo com assinaturas de ambiente iguais, o relevo e os CSVs são verificados
para detectar diferenças numéricas. As assinaturas não permitem reconstruir
um programa antigo perdido. Arquivos arbitrários carregados via `.dat` não
podem ser regenerados por este mecanismo sem uma receita MBF conhecida.

Arquivos antigos de esquema 1 continuam sendo lidos pelo `replay.py`, usando
o `terrain.dat` que já possuem. Nenhum arquivo antigo é apagado automaticamente.

Os testes comparam os CSVs byte a byte após regeneração e verificam a rejeição
de relevo, programa e resultados divergentes.


## Lotes nativos com relevos independentes

`--terrain-per-run` junto de `--generate-terrain` ativa a geração de um campo
por réplica no mesmo processo. Para o índice global i, o gerador MBF recebe
`terrain_seed+i` e a população usa `seed+i`, fluxo PCG32 zero, com aritmética
uint64. Isso conserva as trajetórias do gerenciador antigo, que lançava uma
simulação por processo. O modo de relevo compartilhado conserva sua regra
anterior de uma semente base e um fluxo PCG32 por índice.

Os planos FFT são criados serialmente, executados em paralelo em workspaces
privados e reutilizados entre lotes. No simulador, o cálculo de Hcrit é omitido
porque não participa da dinâmica. O gerador MBF independente continua calculando
essa estatística quando solicitado pela sua interface usual.

Na CPU, probabilidades de reprodução ficam contíguas por réplica; na GPU,
ficam intercaladas por célula/réplica. `sweep` recebe o stride dos recursos,
com a mesma lógica de eventos e RNG nos dois backends. A transposição CUDA
usa tiles e buffers persistentes; a capacidade reservada é independente do
tamanho do último lote. `tests/native_batch.py` compara as trajetórias com
execuções individuais e testa sementes no limite uint64, grades pequenas e
não potências de dois, divisões de lote e assinaturas incorretas. `make test-cuda`
também compara CPU/GPU quando o dispositivo está disponível; caso contrário,
indica explicitamente que a comparação não foi executada.

A interface nativa cria `run-NNNNNN/` com metadados individuais. O gerenciador
acrescenta `ensemble.json`, logs e o resumo estatístico. A opção interna
`--expected-terrain-hashes ARQUIVO` exige uma assinatura por réplica e rejeita
campos divergentes antes de simular aquele lote.
