# Fase C — Comparação estatística entre os 19 métodos (Friedman + Nemenyi), NAB-24

**Atualizado em 08/10/2026** com a pontuação nova da Etapa 1 (alarmes
esparsos, `frac_refratario = 0,01`; ver `docs/registro_alarmes_2026-10-07.md`)
e com **blocos por grupo** (ver `docs/registro_fases_cd_2026-10-08.md`). A
versão anterior deste arquivo (pontuação por ponto) está no histórico do git.

Gerado por `python comparar_metodos.py` sobre `results/etapa1/nab_scores.csv`.

## O que foi feito

Para cada forma de limiarização (`rigido`, `adaptativo`, `fuzzy`), em
separado:

1. matriz **série (24) × método (19)** de `score_normalizado`;
2. **agregação por grupo** (`src/grupos_series.py`): séries que medem a
   mesma entidade viram um bloco só, com a média dos scores. No NAB-24
   são 3 pares: `exchange-2` cpc/cpm, `speed_6005`/`occupancy_6005` e
   `rogue_agent_key_hold`/`updown`. Resultado: **21 blocos**;
3. teste de **Friedman** sobre os blocos;
4. post-hoc de **Nemenyi**;
5. **rank médio** por método (1 = melhor), que ordena os diagramas de
   diferença crítica em `figuras/`.

Nenhum detector foi re-rodado. `--agrupamento serie` reproduz a versão com
1 bloco por série.

## Friedman

| forma | χ² (21 blocos) | p-valor | com 24 blocos (por série) | antes (pontuação por ponto) |
|---|---|---|---|---|
| rígido | 67,66 | 1,1 × 10⁻⁷ | 73,20 | 157,3 |
| adaptativo | 162,43 | 2,8 × 10⁻²⁵ | 171,85 | 201,0 |
| fuzzy | 146,46 | 3,6 × 10⁻²² | 148,56 | 127,5 |

Significativo nas 3 formas: os 19 métodos não são equivalentes.

## Ranks médios e Nemenyi

| forma | 3 melhores (rank médio) | 3 piores | indistinguíveis do 1º (p ≥ 0,05) |
|---|---|---|---|
| rígido | zscore 6,76 · grubbs 7,38 · mahalanobis 7,45 | iqr 13,07 · media_movel 13,21 · svm 15,05 | 15 de 18 |
| adaptativo | pca 5,00 · mahalanobis 5,86 · svm 6,00 | kde 15,00 · knn 15,31 · lof 15,57 | 10 de 18 |
| fuzzy | cusum 4,17 · mahalanobis 4,40 · autoencoder 4,88 | isolation_forest 14,33 · media_movel 14,81 · svm 15,02 | 8 de 18 |

Antes (pontuação por ponto), os líderes eram grubbs/zscore no rígido,
svm/grubbs/zscore no adaptativo e iqr isolado no fuzzy.

## Leitura

1. **A liderança de grubbs/zscore/iqr era, em boa parte, um efeito da
   pontuação por ponto.** Esses métodos marcam pouquíssimos pontos, e cada
   ponto marcado fora da janela custava ≈ −0,11. Com alarmes, um evento
   longo vale um alarme só, e sobem métodos que detectam de fato:
   mahalanobis aparece no top 3 nas três formas; pca, cusum e autoencoder
   também sobem.
2. **Com 21 blocos, o NAB discrimina pouco.** No rígido, 15 dos 18 métodos
   restantes são estatisticamente indistinguíveis do primeiro. As
   conclusões firmes sobre ordem vêm do UCR (100 blocos; ver
   `results/etapa1_ucr/comparacao_estatistica/RESULTADOS.md`), que
   concorda com o NAB nos líderes do rígido (mahalanobis, autoencoder,
   pca) e do fuzzy (cusum).
3. **O ranking continua dependendo da forma de limiarização.** svm está
   entre os 3 melhores no adaptativo e é o pior no rígido e no fuzzy.
4. **Agregar por grupo quase não muda a ordem**, só reduz um pouco o χ²:
   os 3 melhores de cada forma são os mesmos da versão por série.
