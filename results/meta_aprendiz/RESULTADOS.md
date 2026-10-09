# Meta-aprendiz — resultados e o que significam

**Atualizado em 08/10/2026** (ver `docs/registro_fases_cd_2026-10-08.md`).
A versão anterior, com acurácia LOSO de 69–79%, está no histórico do git.
Ela estava inflada por três motivos, todos corrigidos aqui:

1. **vazamento:** a feature `taxa_anomalia_rotulada` vem dos rótulos;
2. **validação:** o LOSO deixava no treino as variantes
   DISTORTED/NOISE/original da série de teste (a "gêmea");
3. **rótulo ruidoso:** na pontuação antiga, 221 das 247 séries do UCR não
   tinham método melhor que "não detectar nada", e o rótulo era o método
   "menos ruim", em geral um dos que quase não marcam.

## O que foi feito

- **X:** `meta_features.csv` (NAB-24) + `meta_features_ucr.csv` (UCR),
  com as features `n_observacoes`, `forca_tendencia`,
  `forca_sazonalidade`, `ruido_desvio_padrao`, `acf1`,
  `adf_estatistica`, `adf_pvalor`, `estacionaria` e `origem_ucr`.
  **Sem `taxa_anomalia_rotulada`.** O NAB extra (28 séries) não entra,
  porque não tem meta-características calculadas.
- **y:** método vencedor da série naquela forma (`vencedores.csv`, já com a
  pontuação nova por alarmes), **só nas séries informativas** (vencedor
  com score > 0).
- **Modelo:** `HistGradientBoostingClassifier`, um por forma.
- **Validação:** leave-one-group-out (`src/grupos_series.py`, grupos
  `base`). Todas as variantes de uma série saem juntas do treino.
- **Referência:** acurácia da "classe majoritária do treino do fold", na
  mesma validação.

Comando: `python treinar_meta_aprendiz.py`. O diagnóstico com LOSO por
série está em `diagnostico_loso/`
(`python treinar_meta_aprendiz.py --agrupamento serie --saida results/meta_aprendiz/diagnostico_loso`).

## Resultado

| forma | séries (NAB+UCR) | grupos | acurácia (LOGO) | classe majoritária | LOSO (diagnóstico) | antes (LOSO, com vazamento) |
|---|---|---|---|---|---|---|
| rígido | 211 (24+187) | 109 | **33,2%** | 23,2% (mahalanobis) | 44,5% | 69,4% |
| adaptativo | 120 (23+97) | 70 | **40,8%** | 30,0% (cusum) | 50,8% | 73,1% |
| fuzzy | 101 (23+78) | 63 | **45,5%** | **53,5%** (cusum) | 51,5% | 78,6% |

F1 nas classes mais frequentes:
- rígido: mahalanobis 0,50 (49 séries), autoencoder 0,35 (37), pca 0,46
  (27), cusum 0,58 (17), grubbs 0,21 (11);
- adaptativo: cusum 0,72 (36), svm 0,53 (28), iqr 0,08 (12);
- fuzzy: cusum 0,71 (54); as demais classes ficam com F1 = 0.

Importância (permutation): `acf1`, `ruido_desvio_padrao`,
`adf_estatistica` e `n_observacoes` dominam nas 3 formas; `origem_ucr`
tem importância 0.

## Leitura

1. **O meta-aprendiz real é modesto.** No rígido e no adaptativo ele supera
   a classe majoritária por ~10 pontos percentuais. **No fuzzy ele perde
   para a classe majoritária** (45,5% contra 53,5%): ali cusum vence mais
   da metade das séries, e o modelo não acrescenta nada.
2. **Só a validação por grupo já tira ~10 pontos** (LOSO 44,5% → LOGO
   33,2% no rígido). O resto da queda em relação aos 69–79% antigos vem da
   remoção da feature vazada e da troca de rótulo (só séries informativas,
   pontuação por alarmes). Esses dois efeitos não foram separados.
3. **Comparação com o recomendador por similaridade:** este classificador
   escolhe um método só. O recomendador (`results/recomendador/`) ordena os
   19 e, sob a mesma validação por grupo, supera o classificador HGB
   equivalente em regret@1 e Spearman (p ≤ 0,006 com um par por grupo).
   Ele é a abordagem principal; o meta-aprendiz fica como contraste.
