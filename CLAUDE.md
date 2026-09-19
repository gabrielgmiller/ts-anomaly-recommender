# Contexto do projeto para o Claude Code

TCC-II de Gabriel Miller (Engenharia da Computação, UFOP) — recomendador de
método de detecção de anomalias em séries temporais. Este repositório é só
o código e os dados processados necessários pra rodar o pipeline; a
monografia (LaTeX/Overleaf), o diário de execução e as fontes brutas
(NAB completo, UCR Anomaly Archive) vivem num outro computador, fora
deste repo. Leia `README.md` primeiro — ele descreve a arquitetura e o
estado atual dos 19 métodos e das 3 formas de limiarização em detalhe;
este arquivo cobre só o que o README não cobre.

## Regra mais importante

**Antes de escrever ou rodar qualquer código, apresente o plano (o que vai
mudar, por quê, o que vai ser testado) e espere confirmação explícita do
Gabriel.** Não execute mudanças de pipeline (novo método, nova métrica,
novo loader de dados, alteração em `src/`) sem esse aval. Isso vale mesmo
que o pedido pareça pequeno — decisões de metodologia aqui têm efeito
direto no que vai pra monografia.

## Como rodar

```
python -m venv .venv && source .venv/bin/activate  # ou .venv\Scripts\activate no Windows
pip install -r requirements-dev.txt
pytest                      # suíte completa
python run_etapa1.py        # roda os 19 métodos × 24 séries do NAB, salva em results/etapa1/
```

## Separação ajuste/teste (importante entender antes de mexer em qualquer método)

Cada método que estima algo dos dados calibra exclusivamente sobre um
segmento inicial (`n_ajuste`, formula em `src/particao_ajuste.py`,
`train_fraction=0.15` por padrão) — nunca sobre a série inteira nem
usando rótulos de teste. Essa janela coincide de propósito com o período
de *probation* do NAB Score. Z-Score, CUSUM, Grubbs (corte teórico fixo)
e a média móvel (já causal) são as exceções — não usam essa partição.
Ver `src/thresholding.py` pras 3 formas de limiarização (rígido,
adaptativo/MAD, fuzzy), que são um eixo independente do método de
detecção.

## Estado atual / decisões em aberto (resumo — o diário completo está no
outro computador, em `Texto/diario_execucao_tcc2.md`)

- Etapa 1 concluída: 19 métodos × 24 séries do NAB, sem falhas
  (`results/etapa1/`).
- **Pendente:** comparação estatística Friedman + post-hoc Nemenyi/
  Bonferroni-Dunn entre os 19 métodos (protocolo em
  `capitulos/04-metodologia.tex`, seção 4.7.1) — matriz de ranking já
  calculada, falta rodar o teste.
- **Pendente:** treinar e validar o meta-aprendiz (árvore/Random Forest,
  leave-one-series-out) — ainda não iniciado.
- **Em aberto, não decidido:** se e como incorporar o UCR Time Series
  Anomaly Archive (baixado em 18/09/2026, 250 séries, formato diferente
  do NAB — corte treino/teste embutido no nome do arquivo, sem
  `combined_windows.json`) — seria validação secundária ou integração
  completa ao pipeline. Não mexer nisso sem confirmar com o Gabriel qual
  caminho ele escolheu.
- Repositório git iniciado em 19/09/2026; `Fontes/` (datasets brutos, PDFs)
  não está e não deve entrar aqui — só código e dados já processados.
