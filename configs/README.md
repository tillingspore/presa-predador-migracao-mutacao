# Varredura original em GPU

```sh
./configs/rodar_gpu_original.sh
```

O arquivo executa todas as combinações originais de Hurst, k e reprodução do
predador, usando L=512, mortalidade da presa=0.06 e do predador=0.01.
`ps` e `vneigh` não são considerados. São **300 combinações × 50 simulações =
15.000 simulações**, com 5.000 passos cada e um relevo MBF por réplica.

Cada combinação é enviada em um lote de até 50 réplicas para a GPU. O backend
reduz a capacidade se a VRAM disponível não comportar o lote. Não há limite
herdado de seis processos: usa-se um único processo nativo por combinação.
Na execução GPU, a geração de relevos usa os CPUs disponíveis (`nproc`),
sem reservar dois workers. O backend
CUDA atual usa o dispositivo padrão (ou o selecionado por `CUDA_VISIBLE_DEVICES`);
o script não distribui combinações automaticamente entre várias GPUs.

O script passa `--gpu-duty-cycle 0.5`: após cada trecho de trabalho CUDA,
aguarda pelo menos o mesmo tempo, buscando até 50% de atividade média desta
execução. Isso aumenta o tempo total. Pode haver leituras instantâneas de 100%
durante um kernel; não é um limite de potência, temperatura ou uso por outros
programas. A quantidade de VRAM reservada não é limitada a 50%.

Durante a execução, o terminal mostra a combinação atual (de 300), a faixa
de simulações (de 15.000), os parâmetros, sementes e destino. O simulador
informa as réplicas ativas e o avanço dos passos CUDA a cada 200 passos
concluídos (200, 400, 600, …) e no último passo.
Cada linha emitida pelo simulador recebe um prefixo com a combinação atual,
L, Hurst, k, reprodução do predador e as duas mortalidades, para que os
parâmetros continuem visíveis junto ao passo atual.

Cada execução cria uma pasta exclusiva em `experiments/gpu-original`, com nome
`execucao-AAAAMMDD-HHMMSS-XXXXXX`, e mostra seu caminho absoluto logo no início,
antes de verificar o driver e compilar. Os dados ficam em
`<pasta-da-execução>/h=.../rp=.../k=...`. Cada combinação
preserva metadados individuais, CSVs de população e `summary.csv`, sem salvar
relevos. As sementes base são 1000 para os relevos e 2000 para a população,
incrementadas pelo índice de réplica. Essas bases são reutilizadas entre
combinações: para o mesmo Hurst, a mesma coleção de 50 relevos é usada ao variar
k/rp. Hurst e a semente identificam a receita de cada campo.

Para conferir os comandos sem executar nem criar resultados:

```sh
./configs/rodar_gpu_original.sh --dry-run
```

Para escolher outro diretório base (a subpasta exclusiva é criada dentro dele):

```sh
./configs/rodar_gpu_original.sh --output-dir /caminho/experimentos/gpu-original
```

O script verifica o driver, compila CUDA e interrompe na primeira falha;
não substitui resultados existentes nem troca para CPU. Se a verificação do
driver ou a compilação falhar, a pasta criada pode ficar vazia. `--dry-run`
mostra um caminho de prévia sem criar diretórios. Os resultados e metadados de combinações concluídas
permanecem disponíveis para análise/repetição pelo `ger_linux.py`.

## Comparação com CPU

```sh
./configs/rodar_cpu_original.sh
```

O script CPU usa os mesmos 300 conjuntos de parâmetros, 50 réplicas,
5.000 passos, sementes e frequência de gravação do script GPU. Compila
`bin/pp`, força `--backend cpu` e não exige CUDA nem driver NVIDIA.
Usa `max(1, nproc - 2)` workers, deixando até dois processadores lógicos
fora do orçamento de workers para o sistema, sem reservar CPUs exclusivas.
Cria uma pasta exclusiva em `experiments/cpu-original` e informa seu caminho
logo no início. Aceita também `--dry-run` e `--output-dir`.

Ambos os scripts mostram parâmetros e réplicas em execução e o tempo total
em segundos de cada combinação (inclui geração de relevos, simulação e saída;
exclui compilação). O progresso aparece a cada 200 passos: por réplica na CPU e por lote na GPU. Execute os scripts separadamente para
comparar os tempos sem concorrência entre eles. A comparação usa GPU com
pausas de 50% e CPU com dois workers a menos, não o desempenho máximo de ambos.

## Selecionar vizinhança

Os dois scripts aceitam `--network radial --neighbor-radius 2` (grau 12 para
L=512) ou `--network grid` para a vizinhança original. O raio é medido em
espaçamentos da matriz e as bordas são periódicas. Parâmetros, progresso e
telemetria identificam a rede escolhida. Para comparar CPU/GPU, use as mesmas
opções de rede nos dois scripts. `--dry-run` permite conferir sem executar.

Para introduzir conexões não locais preservando o grau, acrescente
`--rewire-probability 0.1 --network-seed 123` à rede radial. O valor é a
probabilidade de tentar uma troca de arestas, não a fração final de arestas
modificadas. A mesma rede é usada nas 50 réplicas e regenerada a partir da
receita; CPU/GPU devem receber os mesmos argumentos para comparação.

## Mutação, movimento e histórico

Os dois scripts aceitam `--resources 2 --mutation-rate 0.001`,
`--mutation-sigma 0.1`, `--trait-total SOMA`, `--prey-move P`,
`--predator-move P` e `--track-individuals`. Sem essas opções, preservam o
modelo anterior. Cada réplica recebe seu próprio `results.sqlite`; o histórico individual é opcional.
O banco pode crescer bastante; consulte [a documentação e o exemplo pequeno](../docs/evolution.md)
antes de ativar a varredura completa. `--dry-run` só mostra os comandos.

Os resultados agora usam SQLite por padrão, com `summary.sqlite` para as médias
do lote. Os scripts aceitam `--sample-every 100` para reduzir a frequência de
amostragem e `--output-format csv` para compatibilidade. Consulte
[consultas e exportação CSV](../docs/sqlite-results.md).
