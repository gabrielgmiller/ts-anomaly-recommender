# Fase C — Comparação estatística entre os 19 métodos (Friedman + Nemenyi)

Documento de apoio à leitura dos resultados gerados por `comparar_metodos.py`
sobre `results/etapa1/nab_scores.csv`. Não substitui a análise que vai pra
monografia (`Texto/diario_execucao_tcc2.md`, fora deste repositório) — é um
resumo local de "o que foi feito, o que saiu, o que significa", pra
referência rápida antes de decidir os próximos passos.

## O que foi feito

Para cada uma das 3 formas de limiarização (`rigido`, `adaptativo`, `fuzzy`)
disponíveis em `nab_scores.csv`, separadamente:

1. Montada uma matriz **série (24 linhas) × método (19 colunas)** de
   `score_normalizado` (NAB Score).
2. Teste de **Friedman** (`scipy.stats.friedmanchisquare`) — testa a
   hipótese nula de que os 19 métodos têm desempenho igual, tratando cada
   série como um bloco pareado (mesma lógica de um teste não-paramétrico de
   medidas repetidas).
3. Como o Friedman rejeitou a hipótese nula nas 3 formas, post-hoc de
   **Nemenyi** (`scikit_posthocs.posthoc_nemenyi_friedman`) — compara todos
   os pares de métodos e diz quais são estatisticamente indistinguíveis
   (p ≥ 0.05) e quais não são.
4. **Rank médio** por método nas 24 séries (1 = melhor série a série, 19 =
   pior) — é o que ordena os diagramas de diferença crítica.

Nada disso reprocessa os detectores nem os scores da Etapa 1 — é uma
camada de análise só sobre a matriz já calculada.

## Resultado do teste de Friedman

| forma de limiarização | χ² | p-valor | conclusão |
|---|---|---|---|
| rígido | 157.31 | 2.8 × 10⁻²⁴ | métodos **não** são equivalentes |
| adaptativo | 200.95 | 6.5 × 10⁻³³ | métodos **não** são equivalentes |
| fuzzy | 127.48 | 1.6 × 10⁻¹⁸ | métodos **não** são equivalentes |

Nas 3 formas o p-valor é muito menor que 0.05 — a diferença entre os 19
métodos não é ruído estatístico, é real (ao menos parte dela; o post-hoc
diz que parte). Isso justifica seguir para o post-hoc e, depois, para a
seleção de finalistas.

## Post-hoc de Nemenyi — quem se distingue de quem

O rank médio ordena os métodos; o post-hoc diz **quais faixas contíguas
nessa ordem não são estatisticamente diferentes entre si** (grupo
"indistinguível"). Como essa relação não é transitiva, grupos podem se
sobrepor — por isso aparecem várias barras paralelas nos diagramas
(`figuras/diagrama_diferenca_critica_<forma>.png`).

### Forma rígida

- **Top 3** (menor rank médio = melhor): `grubbs` (3.81), `zscore` (5.17), `gmm` (7.15)
- **Pior 3**: `autoencoder` (13.00), `pca` (13.44), `cusum` (18.21)
- Grupos indistinguíveis: `grubbs..kde`, `gmm..svm`, `knn..autoencoder`, `cblof..pca`, `svm..cusum`
- Leitura: `grubbs`/`zscore` (corte teórico fixo, fora da separação
  ajuste/teste) lideram isolados na ponta boa; `cusum` é o único
  claramente pior que todo o resto — só se junta ao grupo de `svm..pca`,
  nunca aos líderes.

### Forma adaptativa

- **Top 3**: `svm` (4.54), `grubbs` (5.10), `zscore` (5.10)
- **Pior 3**: `histogram` (13.83), `autoencoder` (13.96), `mahalanobis` (15.83)
- Grupos indistinguíveis: `svm..cblof`, `grubbs..pca`, `iqr..cusum`, `media_movel..histogram`, `arima..autoencoder`, `pca..mahalanobis`
- Leitura: o limiar adaptativo (mediana + k·MAD, causal) favorece `svm`,
  que caiu pro meio do ranking na forma rígida — a mitigação de deriva
  prevista no README parece funcionar para esse método. `mahalanobis`
  vira o pior isolado (era mediano na forma rígida).

### Forma fuzzy

- **Top 3**: `iqr` (3.56), `cblof` (6.46), `knn` (6.83)
- **Pior 3**: `cusum` (13.42), `isolation_forest` (13.44), `regressao` (17.67)
- Grupos indistinguíveis: `iqr..media_movel`, `cblof..svm`, `grubbs..isolation_forest`, `pca..regressao`
- Leitura: bate com o que já estava registrado no README — sob fuzzy o
  corte por percentil achata a vantagem de `grubbs`/`zscore` e `iqr`
  passa a dominar isolado. `regressao` (tendência global, sensível a
  deriva) é o pior isolado aqui — o oposto do que acontece nas outras
  duas formas.

## O que isso significa pro projeto

1. **O ranking dos métodos depende fortemente da forma de limiarização.**
   Não existe "o melhor método" sem contexto — `grubbs`/`zscore` lideram
   no rígido e no adaptativo, mas `iqr` assume no fuzzy. Isso é
   metodologicamente relevante: qualquer escolha de finalistas para o
   meta-aprendiz precisa dizer *sob qual forma de limiarização*, ou
   incluir a forma como parte da recomendação.
2. **Os métodos de corte teórico fixo (`grubbs`, `zscore`) e `iqr` são
   consistentemente fortes** — aparecem no top 3 em pelo menos duas das
   três formas. São candidatos naturais a finalistas.
3. **`cusum` e `mahalanobis` aparecem isolados na cauda ruim** em rígido e
   adaptativo respectivamente — candidatos a excluir da lista de
   finalistas, ou a manter só como contraste ("pior caso") na discussão.
4. A significância do Friedman **não diz o quanto** um método é melhor
   nem **em quais características de série** — só que a diferença é real.
   Isso é exatamente o papel do meta-aprendiz: usar `meta_features.csv`
   (tendência, sazonalidade, ruído, ACF1, ADF) para prever, série a série,
   qual método (dentre os finalistas) tende a ganhar — em vez de usar um
   único "campeão global".

## Próximo passo sugerido

Conforme o cronograma no README ("Ainda falta: selecionar os finalistas e
treinar o meta-aprendiz"):

1. **Selecionar os métodos finalistas** com base neste resultado (ex.: os
   que aparecem no top do rank médio em pelo menos uma forma de
   limiarização, ou os que nunca caem no grupo isolado de pior
   desempenho) — decisão a confirmar com o Gabriel antes de fixar a
   lista, já que define o espaço de rótulos do meta-aprendiz.
2. **Treinar o meta-aprendiz** (árvore/Random Forest) com
   `data/processed/meta_features.csv` como X e o "método vencedor por
   série" (ver `results/etapa1/vencedores.csv`, ou uma versão restrita aos
   finalistas) como y, validado por leave-one-series-out (24 folds, uma
   série de cada vez).
3. Continua em aberto, **sem decisão tomada**: o que fazer com o UCR Time
   Series Anomaly Archive (validação secundária vs. integração completa)
   — não afeta os passos 1-2, mas precisa ser resolvido antes de fechar o
   escopo final da monografia.
