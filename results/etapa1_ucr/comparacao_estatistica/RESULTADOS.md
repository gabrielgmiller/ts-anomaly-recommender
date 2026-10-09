# Fase C (UCR) — Comparação estatística entre os 19 métodos

**Atualizado em 08/10/2026** com a pontuação nova da Etapa 1 (alarmes
esparsos com `frac_refratario = 0,01`, janela de 10% de n no padrão NAB,
probation = `fim_treino`; ver `docs/registro_alarmes_2026-10-07.md`). A
versão anterior (pontuação por ponto, 247 séries) está no histórico do git.

Gerado por:
```
python comparar_metodos.py --nab-scores results/etapa1_ucr/nab_scores_validas.csv \
    --saida results/etapa1_ucr/comparacao_estatistica
```

## Séries usadas

**250 de 250.** As 3 variantes de `resperation2`, antes excluídas por
`ZeroDivisionError` (região rotulada de 1 ponto), agora são pontuadas
normalmente, porque a janela de pontuação passou a ter 10% de n.
`nab_scores_validas.csv` é igual a `nab_scores.csv`.

## Friedman

| forma | χ² | p-valor | antes |
|---|---|---|---|
| rígido | 1.368,05 | 1,0 × 10⁻²⁷⁹ | χ² = 1.547,2 (247 séries) |
| adaptativo | 1.323,78 | 3,2 × 10⁻²⁷⁰ | χ² = 2.090,3 |
| fuzzy | 1.575,92 | < 10⁻³⁰⁰ | χ² = 1.510,1 |

## Ranks médios e Nemenyi

| forma | 3 melhores (rank médio) | 3 piores | indistinguíveis do 1º (p ≥ 0,05) |
|---|---|---|---|
| rígido | autoencoder 5,34 · mahalanobis 5,48 · pca 6,84 | arima 14,50 · lof 14,68 · media_movel 16,53 | mahalanobis, pca, grubbs |
| adaptativo | cusum 4,30 · svm 5,08 · iqr 6,24 | knn 13,07 · arima 14,23 · lof 15,06 | svm |
| fuzzy | cusum 3,68 · iqr 5,11 · regressao 7,93 | svm 15,33 · lof 15,48 · arima 15,77 | iqr |

Antes, os líderes eram grubbs (rígido) e iqr (adaptativo e fuzzy, este com
rank 1,9).

## Leitura

1. **Mesma mudança do NAB.** O domínio de grubbs/iqr vinha de marcarem
   pouco sob uma pontuação que punia cada ponto. Com alarmes, lideram
   métodos de reconstrução e estatística multivariada no rígido
   (autoencoder, mahalanobis, pca) e o cusum no adaptativo e no fuzzy.
2. **UCR e NAB agora concordam** nos líderes do rígido (mahalanobis,
   autoencoder, pca no top 5 das duas bases) e do fuzzy (cusum em 1º nas
   duas). Isso reforça que a leitura não é um artefato de uma base só.
3. **Com 250 séries, o UCR discrimina bem:** no adaptativo e no fuzzy, só
   1 método é indistinguível do primeiro.

## Limitação

O Friedman trata as 250 séries como blocos independentes, mas elas vêm de
só 100 séries-base (variantes DISTORTED/NOISE/original; ver
`src/grupos_series.py`). As estatísticas χ² e os p-valores ficam, portanto,
otimistas. A ordem dos ranks médios não depende disso. Na Fase D, os
testes pareados também são reportados com um par por grupo
(`results/recomendador/*/testes_wilcoxon_por_grupo.csv`).
