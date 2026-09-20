# Meta-aprendiz — resultados e o que significam

Documento de apoio à leitura de `results/meta_aprendiz/`, gerado por
`treinar_meta_aprendiz.py`. Não substitui a análise que vai pra
monografia — é o resumo local de "o que foi feito, o que saiu, o que
significa".

## O que foi feito

- **Dados (X):** `data/processed/meta_features.csv` (NAB, 24 séries) +
  `data/processed_ucr/meta_features_ucr.csv` (UCR, 247 séries válidas —
  exclui as 3 com janela de anomalia de 1 ponto, mesma exclusão da Fase C)
  = **271 séries**. Coluna `origem_ucr` (0/1) marca a procedência.
  `forca_tendencia`/`forca_sazonalidade` são `NaN` em toda linha do UCR
  (sem taxa de amostragem real) — usadas como estão, sem imputar nem
  descartar (decisão registrada: "pipeline generalista").
- **Rótulo (y):** o método vencedor por série (`vencedores.csv`, NAB +
  UCR), **um modelo por forma de limiarização** (rígido/adaptativo/fuzzy)
  — a Fase C já tinha mostrado que o vencedor muda bastante entre as 3.
  Sem pré-filtro de finalistas: todos os 19 métodos são classes possíveis.
- **Modelo:** `HistGradientBoostingClassifier` (scikit-learn) — aceita
  `NaN` nativamente, sem exigir imputação.
- **Validação:** leave-one-series-out (LOSO) — cada uma das 271 séries é
  prevista por um modelo treinado em todas as outras 270. É a métrica
  realista pra "qual método recomendar numa série nova, nunca vista".

## Resultado

| forma | acurácia LOSO | métodos distintos como vencedor | nunca previstos |
|---|---|---|---|
| rígido | **69.4%** | 17 de 19 | isolation_forest, kmeans |
| adaptativo | **73.1%** | 12 de 19 | cblof, cusum, kmeans |
| fuzzy | **78.6%** | 13 de 19 | media_movel |

Acaso, com 12-17 classes possíveis, seria ~6-8%. O modelo acerta o método
vencedor 7-8 vezes em cada 10 séries, sempre sobre uma série que não viu
durante o treino daquela rodada (LOSO).

**Por método** (top 3 por f1-score, ver `<forma>/relatorio_classificacao.json`
pra tabela completa): o modelo é muito bom nos métodos que já dominavam o
rank médio da Fase C — `zscore`/`grubbs` no rígido (f1 0.83-0.89), `iqr`
em adaptativo/fuzzy (f1 0.90-0.93) — e mais fraco nos métodos raros (poucas
séries onde venceram, poucos exemplos pra aprender o padrão). Não é
surpresa: é o comportamento esperado de qualquer classificador com classes
desbalanceadas.

## Importância das características (permutation importance)

Consistente nas 3 formas: **`acf1`, `ruido_desvio_padrao` e
`adf_estatistica`** dominam — a autocorrelação, o nível de ruído e a
estatística de estacionariedade da série são o que mais pesa na escolha do
método. `origem_ucr` tem importância **zero** nas 3 formas — o modelo não
está "adivinhando pela base de origem" (NAB vs. UCR), está usando as
características reais da série. `forca_tendencia`/`forca_sazonalidade`
(NaN em 91% das linhas, as do UCR) têm importância baixa ou nula — esperado,
dado quão pouco dado válido delas o modelo tem pra aprender algo.

## O que isso significa pro projeto

1. **O meta-aprendiz funciona**: bate muito acima do acaso nas 3 formas,
   validado de um jeito realista (LOSO, nunca vê a série que está prevendo).
2. **`origem_ucr` sem importância** é evidência de que combinar NAB+UCR
   não introduziu um atalho artificial ("é do UCR, então..." em vez de
   "tem essas características, então...") — a generalização entre bases
   parece genuína, não um viés de dataset.
3. **A escolha por forma de limiarização importa pro resultado do
   meta-aprendiz também**: acurácia mais alta em fuzzy (78.6%) do que em
   rígido (69.4%) — não necessariamente porque fuzzy é "melhor" em
   detecção (Fase C mostrou o contrário em vários casos), mas porque a
   distribuição de vencedores é mais concentrada em fuzzy (13 métodos, um
   deles — iqr — com quase 70% dos casos), o que é estatisticamente mais
   fácil de aprender do que uma distribuição mais espalhada.
4. Os métodos "nunca previstos" (isolation_forest, kmeans, cblof, cusum,
   media_movel, cada um só numa forma) não são necessariamente maus
   métodos — são métodos que raramente vencem *e* não têm um padrão de
   características claro o suficiente pro modelo aprender quando escolhê-los.

## Limitações a registrar na monografia

- **271 séries não é muito** para 12-19 classes — algumas classes têm
  poucos exemplos (`iqr` no rígido: só 5), tornando a métrica por classe
  instável pra essas.
- **LOSO é caro** (271×3 = 813 treinos) mas viável nesse tamanho de dados;
  não escalaria bem pra uma base muito maior sem paralelizar mais.
- **`HistGradientBoostingClassifier` foi a escolha direta pra aceitar
  `NaN` nativamente** ("pipeline generalista") — não foi comparado contra
  outras alternativas (ex.: imputação + Random Forest); se a monografia
  quiser justificar a escolha do algoritmo além do argumento do NaN, vale
  rodar essa comparação depois.
