# Fase C — Comparação estatística entre os 19 métodos (Friedman + Nemenyi), NAB-24

**Atualizado em 08/10/2026** com a pontuação nova da Etapa 1 (alarmes
esparsos, `frac_refratario = 0,01`; ver `docs/registro_alarmes_2026-10-07.md`
e `docs/registro_fases_cd_2026-10-08.md`). A versão anterior deste arquivo
(pontuação por ponto) está no histórico do git.

Gerado por `python comparar_metodos.py` sobre `results/etapa1/nab_scores.csv`.

## O que foi feito

Para cada forma de limiarização (`rigido`, `adaptativo`, `fuzzy`), em
separado:

1. matriz **série (24) × método (19)** de `score_normalizado`;
2. teste de **Friedman**, com cada série como bloco pareado;
3. post-hoc de **Nemenyi** (`scikit_posthocs.posthoc_nemenyi_friedman`);
4. **rank médio** por método (1 = melhor), que ordena os diagramas de
   diferença crítica em `figuras/`.

Nenhum detector foi re-rodado.

## Friedman

| forma | χ² | p-valor | antes (pontuação por ponto) |
|---|---|---|---|
| rígido | 73,20 | 1,3 × 10⁻⁸ | χ² = 157,3 |
| adaptativo | 171,85 | 3,9 × 10⁻²⁷ | χ² = 201,0 |
| fuzzy | 148,56 | 1,4 × 10⁻²² | χ² = 127,5 |

Significativo nas 3 formas: os 19 métodos não são equivalentes.

## Ranks médios e Nemenyi

| forma | 3 melhores (rank médio) | 3 piores | indistinguíveis do 1º (p ≥ 0,05) |
|---|---|---|---|
| rígido | zscore 7,04 · grubbs 7,50 · mahalanobis 7,65 | iqr 13,00 · media_movel 13,02 · svm 15,04 | 15 de 18 |
| adaptativo | pca 4,96 · svm 5,46 · mahalanobis 5,96 | isolation_forest 14,79 · knn 15,23 · lof 15,48 | 10 de 18 |
| fuzzy | cusum 4,56 · mahalanobis 4,62 · autoencoder 5,27 | isolation_forest 14,27 · media_movel 14,62 · svm 14,69 | 7 de 18 |

Antes (pontuação por ponto), os líderes eram grubbs/zscore no rígido,
svm/grubbs/zscore no adaptativo e iqr isolado no fuzzy.

## Leitura

1. **A liderança de grubbs/zscore/iqr era, em boa parte, um efeito da
   pontuação por ponto.** Esses métodos marcam pouquíssimos pontos, e cada
   ponto marcado fora da janela custava ≈ −0,11. Com alarmes, um evento
   longo vale um alarme só, e sobem métodos que detectam de fato:
   mahalanobis aparece no top 3 nas três formas; pca, cusum e autoencoder
   também sobem.
2. **Com 24 séries, o NAB discrimina pouco.** No rígido, 15 dos 18 métodos
   restantes são estatisticamente indistinguíveis do primeiro. As
   conclusões firmes sobre ordem vêm do UCR (250 séries; ver
   `results/etapa1_ucr/comparacao_estatistica/RESULTADOS.md`), que agora
   concorda com o NAB nos líderes do rígido (mahalanobis, autoencoder,
   pca) e do fuzzy (cusum).
3. **O ranking continua dependendo da forma de limiarização.** svm está
   entre os 2 melhores no adaptativo e entre os 3 piores no rígido e no
   fuzzy.
