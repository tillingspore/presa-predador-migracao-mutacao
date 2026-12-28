# Vizinhança radial

As populações e o relevo continuam na matriz. `--network radial` muda apenas
as conexões usadas nas interações, com distância euclidiana periódica e
espaçamento unitário entre sítios. Dois sítios distintos são vizinhos quando
`d <= R`, sendo `dx = min(|x1-x2|, L-|x1-x2|)`, analogamente para `dy`, e
`d = sqrt(dx² + dy²)`. O raio é inclusivo. O relevo continua associado ao
sítio de destino e não altera a distância geométrica.

```sh
./configs/rodar_cpu_original.sh --network radial --neighbor-radius 2
./configs/rodar_gpu_original.sh --network radial --neighbor-radius 2
```

Para inspecionar os 300 comandos sem executar, acrescente `--dry-run`.
Os mesmos argumentos estão disponíveis em `ger_linux.py run` e no executável
nativo. Sem opções novas, a vizinhança `grid` original permanece ativa.
Nos scripts, `--neighbor-radius R` também seleciona `radial`.

Para L>=5: R=1 dá grau 4; R=1.4142135623730951 (√2) dá grau 8; R=2 dá grau 12.
R<1 dá grau zero: não há reprodução por vizinhança nem predação, mas a
mortalidade continua. A rede radial não tem autoconexões nem vizinhos
repetidos, inclusive em grades pequenas. Portanto L=1 e L=2 diferem da grade
legada, que mantém repetições/autoconexões para compatibilidade. Para L>=3,
raio 1 preserva a ordem original dos quatro vizinhos e os resultados da grade.

O grau é calculado contando os sítios que satisfazem a distância, sem aproximar
por área do círculo. Todos os sítios têm o mesmo grau neste modelo periódico, inclusive após as
trocas de arestas opcionais.
A rede usa listas contíguas com offsets (CSR), permitindo graus variáveis em
futuros geradores, sem criar uma matriz de adjacência N×N. Quanto maior o raio,
mais memória e trabalho por evento; raios grandes podem tornar a rede densa.
Há limite de 2³¹−1 entradas de vizinhança na representação CSR. CUDA contabiliza
vizinhos e offsets ao dimensionar o lote de réplicas.

As presas escolhem uniformemente um vizinho vazio; predadores escolhem
uniformemente um vizinho. A distância define pertencimento, não um peso
probabilístico. Não há normalização adicional das taxas pelo grau nem mudança
na quantidade de eventos por passo. A rede é estática e compartilhada pelas
réplicas, mesmo quando cada uma tem um relevo próprio. Com reconexão zero não há aleatoriedade na construção radial: tamanho, raio,
periodicidade e versão do gerador bastam. Com reconexão positiva, são necessários
também a probabilidade e a semente da rede.
A receita e uma assinatura da tabela ficam nos metadados; o replay verifica
a assinatura sem salvar a rede. O painel mostra o modelo e o raio.

## Rede radial com reconexões

```sh
./configs/rodar_cpu_original.sh --network radial --neighbor-radius 2 --rewire-probability 0.1 --network-seed 123
./configs/rodar_gpu_original.sh --network radial --neighbor-radius 2 --rewire-probability 0.1 --network-seed 123
```

`--rewire-probability P` (0 a 1, padrão 0) controla a probabilidade de tentar
uma troca para cada aresta não orientada em uma passagem. Uma segunda aresta
é sorteada e `(a,b),(c,d)` podem virar `(a,d),(c,b)`. A troca só é aceita se
houver quatro sítios distintos e não criar conexões duplicadas. As conexões
continuam recíprocas e cada sítio mantém seu grau. A rede resultante pode ter
ligações além do raio original. A semente PCG32 (`--network-seed`, padrão 1)
é independente das sementes de relevo/população e a rede é gerada na CPU
antes do upload para CUDA. A receita e o número de trocas aceitas ficam nos
metadados; a assinatura também considera a ordem dos vizinhos.

Este é um modelo de reconexão por troca de arestas sobre a geometria radial,
não uma implementação do Watts–Strogatz clássico nem um gerador universal.
`P=1` significa tentar todas as arestas uma vez, não produzir uma rede aleatória
uniforme nem mudar todas as arestas. Trocas rejeitadas não são repetidas.
Não se garante conectividade nem a propriedade de mundo pequeno sem medir
as características da rede resultante. Não há ligação preferencial ou pesos
que decaem com a distância nesta versão; a representação permite acrescentar
outros geradores sem mudar o armazenamento das populações.
