# Configurações de demonstração

`generated.i` usa L=16, mortalidade da presa=0.1, k=0.5,
mortalidade do predador=0.1 e reprodução do predador=0.5.
São valores de demonstração; não representam automaticamente um experimento seu.

Execute a partir da raiz do projeto:

```sh
python3 ger_linux.py run --input examples/generated.i \
  --hurst 0.1 --terrain-seed 42 --seed 123 --steps 100 \
  --output-dir experiments/demonstracao
```

As duas primeiras linhas são substituídas pelo gerenciador ao gerar o relevo.
Para reutilizar a configuração com um relevo existente, acrescente
`--terrain /caminho/arquivo.dat` e retire as opções `--hurst`/`--terrain-seed`.
