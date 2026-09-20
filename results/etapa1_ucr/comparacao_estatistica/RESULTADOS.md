# Fase C (UCR) — Comparação estatística entre os 19 métodos

Equivalente ao `results/etapa1/comparacao_estatistica/RESULTADOS.md` (NAB),
rodado sobre `results/etapa1_ucr/nab_scores_validas.csv` — as 247 séries do
UCR Anomaly Archive sem erro de pontuação (3 séries excluídas, ver abaixo).

## As 3 séries excluídas

`079_DISTORTEDresperation2`, `108_NOISEresperation2`, `187_resperation2` —
as 3 variantes UCR do mesmo dataset `resperation2`. Todas têm uma janela de
anomalia de **exatamente 1 ponto** (`n_pontos_anomalos = 1` no manifesto),
o que causa `ZeroDivisionError` no cálculo do NAB Score (código vendorizado
do NAB, `src/vendor/nab_sweeper.py`) — um caso degenerado da própria janela,
não um bug introduzido aqui. 171 linhas (`3 séries × 19 métodos × 3
formas`) ficam com `erro` preenchido em `nab_scores.csv`; as outras 14.079
linhas (247×19×3) são válidas e usadas na Fase C.

## Resultado do teste de Friedman

| forma | χ² | p-valor | conclusão |
|---|---|---|---|
| rígido | 1547.17 | ≈0 | métodos **não** são equivalentes |
| adaptativo | 2090.31 | ≈0 | métodos **não** são equivalentes |
| fuzzy | 1510.08 | ≈0 | métodos **não** são equivalentes |

Com 247 séries (vs. 24 no NAB) o poder estatístico é muito maior — os
p-valores ficam essencialmente zero nas 3 formas.

## Top/pior 3 por forma (rank médio, menor = melhor)

| forma | top 3 | pior 3 |
|---|---|---|
| rígido | grubbs, zscore, cblof | lof, media_movel, cusum |
| adaptativo | iqr, media_movel, svm | kde, histogram, mahalanobis |
| fuzzy | iqr, cblof, knn | regressao, pca, svm |

## Comparação com o NAB

O padrão se repete: `grubbs`/`zscore` (corte teórico fixo) lideram sob o
limiar rígido, e `iqr` domina isolado sob o fuzzy — mesma leitura do NAB
(ver `results/etapa1/comparacao_estatistica/RESULTADOS.md`). Isso é evidência
a favor de que a escolha de finalistas feita a partir do NAB (Fase C) se
generaliza para uma base bem diferente (UCR: séries mais longas, sem
categorias do NAB, uma única anomalia por série, sem viés de rotulagem) —
não é um artefato específico do NAB.

## Próximo passo

Igual ao README já registra: selecionar finalistas e treinar o
meta-aprendiz, agora com a base combinada NAB (24 séries) + UCR (247
séries válidas). Pendência a decidir antes de treinar: `meta_features.csv`
(NAB) tem `forca_tendencia`/`forca_sazonalidade` preenchidos, enquanto
`meta_features_ucr.csv` tem esses dois campos sempre `NaN` (UCR não tem
taxa de amostragem real — ver `src/ucr_loader.py`) — o meta-aprendiz
precisa de uma estratégia pra essa assimetria (imputar, descartar as 2
colunas, ou tratar `origem` como feature) antes do treino.
