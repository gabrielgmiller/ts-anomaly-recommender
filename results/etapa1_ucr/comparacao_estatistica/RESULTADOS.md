# Fase C (UCR) — Comparação estatística entre os 19 métodos

**Atualizado em 08/10/2026** com a pontuação nova da Etapa 1 (alarmes
esparsos com `frac_refratario = 0,01`, janela de 10% de n no padrão NAB,
probation = `fim_treino`; ver `docs/registro_alarmes_2026-10-07.md`) e com
**blocos por grupo** (ver `docs/registro_fases_cd_2026-10-08.md`). A versão
anterior (pontuação por ponto, 247 séries) está no histórico do git.

Gerado por:
```
python comparar_metodos.py --nab-scores results/etapa1_ucr/nab_scores_validas.csv \
    --saida results/etapa1_ucr/comparacao_estatistica
```

## Séries e blocos

- **250 de 250 séries.** As 3 variantes de `resperation2`, antes excluídas
  por `ZeroDivisionError` (região rotulada de 1 ponto), agora são
  pontuadas normalmente, porque a janela de pontuação passou a ter 10% de
  n. `nab_scores_validas.csv` é igual a `nab_scores.csv`.
- **100 blocos.** As 250 séries vêm de 100 séries-base: as variantes
  DISTORTED/NOISE/original de cada uma são quase a mesma série
  (`src/grupos_series.py`). Cada série-base vira um bloco, com a média dos
  scores das suas variantes. Tratar as 250 como independentes deixava χ²
  e p-valores otimistas.

## Friedman

| forma | χ² (100 blocos) | p-valor | com 250 blocos (por série) | antes (pontuação por ponto, 247) |
|---|---|---|---|---|
| rígido | 617,41 | 1,8 × 10⁻¹¹⁹ | 1.368,05 | 1.547,2 |
| adaptativo | 702,37 | 1,8 × 10⁻¹³⁷ | 1.323,78 | 2.090,3 |
| fuzzy | 816,97 | 7,8 × 10⁻¹⁶² | 1.575,92 | 1.510,1 |

## Ranks médios e Nemenyi (100 blocos)

| forma | 3 melhores (rank médio) | 3 piores | indistinguíveis do 1º (p ≥ 0,05) |
|---|---|---|---|
| rígido | mahalanobis 5,15 · autoencoder 5,16 · pca 6,67 | arima 14,71 · lof 15,24 · media_movel 16,77 | autoencoder, pca, grubbs, isolation_forest |
| adaptativo | cusum 3,63 · svm 4,95 · iqr 5,29 | histogram 13,20 · arima 15,12 · lof 15,46 | svm, iqr |
| fuzzy | cusum 2,67 · iqr 4,06 · regressao 7,78 | lof 15,88 · svm 15,90 · arima 16,68 | iqr |

Antes (pontuação por ponto), os líderes eram grubbs (rígido) e iqr
(adaptativo e fuzzy, este com rank 1,9).

## Leitura

1. **Mesma mudança do NAB.** O domínio de grubbs/iqr vinha de marcarem
   pouco sob uma pontuação que punia cada ponto. Com alarmes, lideram
   métodos de estatística multivariada e reconstrução no rígido
   (mahalanobis, autoencoder, pca) e o cusum no adaptativo e no fuzzy.
2. **UCR e NAB agora concordam** nos líderes do rígido (mahalanobis,
   autoencoder, pca no top 5 das duas bases) e do fuzzy (cusum em 1º nas
   duas). Isso reforça que a leitura não é um artefato de uma base só.
3. **Agregar por grupo reduz o χ² à metade, mas não muda a ordem.** Os
   líderes são os mesmos da versão por série; no rígido, mahalanobis e
   autoencoder trocam de posição com ranks praticamente iguais (5,15 e
   5,16).
4. **Mesmo com 100 blocos o UCR discrimina bem:** no fuzzy, só iqr é
   indistinguível do cusum.
