# Detecção de Anomalias em Séries Temporais

Base experimental do TCC **Detecção de Anomalias em Séries Temporais
Utilizando Aprendizado de Máquina** (UFOP). O repositório carrega, prepara,
executa e avalia métodos de detecção de anomalias em séries temporais
univariadas, usando o Numenta Anomaly Benchmark (NAB) como fonte de dados
reais.

## Objetivo do projeto

Construir um mecanismo de recomendação que, a partir de características
estatísticas de uma série temporal (tendência, sazonalidade, ruído,
autocorrelação, estacionariedade), sugere qual método de detecção de
anomalias tende a funcionar melhor — em vez de depender de um único
algoritmo fixo. A validação é feita comparando os métodos contra rótulos
reais do NAB.

## Resumo: onde estamos (06/10/2026)

Posição frente ao cronograma do TCC-II (Tabela 2 do projeto do TCC-I):

| período | atividade | situação |
|---|---|---|
| ago/26 (1) | Preparação e padronização do NAB | ✅ 24 séries + 28 extras |
| ago/26 (2) | Núcleo inicial de detectores e validação unitária | ✅ |
| set/26 (1) | Conclusão dos candidatos; hiperparâmetros e limiares | ✅ 19 métodos × 3 formas de limiarização |
| set/26 (2) | Execução dos experimentos nas séries elegíveis | ✅ Etapa 1 no NAB, NAB extra e UCR (250 séries) |
| out/26 (1) | Seleção de finalistas e meta-características | ✅ Fase C (Friedman + Nemenyi, finalistas) + base de conhecimento |
| out/26 (2) | Treinamento e validação do recomendador | ✅ Fase D: recomendador validado contra 5 baselines (ressalvas abaixo) |
| nov/26 (1) | Análise estatística, discussão e limitações | ⏳ próximo |
| nov/26 (2) | Revisão final, repositório e defesa | ⏳ |

**O que temos até agora:** pipeline completo e reproduzível, desde a série
bruta até a recomendação. São 19 detectores e 3 formas de limiarização,
pontuados pelo NAB Score por série em 299 séries (NAB 24 + 28 extras + UCR
247), além da comparação estatística entre métodos, da seleção de
finalistas e de dois recomendadores:
- **Recomendador por similaridade** (Fase D, abordagem principal): melhor
  ordem completa dos 19 métodos (Spearman 0.70 contra 0.44 do melhor
  baseline, Wilcoxon p ≤ 2e-4), mas no top-1/top-6 **empata** com os
  baselines fortes.
- **Meta-aprendiz** (HistGradientBoosting): acurácias LOSO provavelmente
  infladas por vazamento (`taxa_anomalia_rotulada` vem dos rótulos).

## Próximos passos

Experimento (fechar antes de escrever os resultados):
1. **Séries não informativas — tratado em 07-08/10/2026** com o
   pós-processamento em alarmes (seção "NAB Score"): a Etapa 1 foi
   repontuada com `frac_refratario=0.01` e as séries informativas foram de
   68/299 para **241/302** (UCR: 26/247 → 191/250). Fases C e D refeitas
   em 08/10/2026, com validação leave-one-group-out
   (`docs/registro_fases_cd_2026-10-08.md`).
2. **Vazamento no meta-aprendiz: resolvido em 08/10/2026** (feature
   removida, validação por grupo). Ele ficou modesto e perde para a classe
   majoritária no fuzzy; sugestão: tratá-lo como contraste, não como
   abordagem principal.
3. **Definir qual recomendador vai para a monografia.** Com a validação por
   grupo, o recomendador por similaridade supera todos os baselines em
   regret@1 e Spearman, empata em regret@6 e **perde a vantagem para tipos
   de sinal inéditos** (agrupamento `familia`). Essa limitação precisa
   aparecer na discussão.

Documentação do repositório:
4. Atualizar textos defasados: `CLAUDE.md` (ainda lista Fase C e
   meta-aprendiz como pendentes e o UCR como não decidido), a seção "Relação
   com o TCC" (ainda fala em 271 séries) e a pendência de
   `forca_tendencia`/`forca_sazonalidade` na seção UCR, que já foi
   resolvida na seção do meta-aprendiz.
5. Atualizar `notebooks/04_metodos_chandola_completo.ipynb` dos 15 para os 19
   métodos (ou marcá-lo como histórico).

Monografia e defesa:
6. **nov/26 (1):** capítulos de resultados e discussão, com as tabelas e
   figuras de `results/etapa1*/comparacao_estatistica/`,
   `results/etapa1/selecao_finalistas/` e `results/recomendador/`, mais as
   limitações (séries não informativas, número de séries independentes,
   diferença entre NAB e UCR, foco univariado).
7. **nov/26 (2):** revisão final, verificar a reprodutibilidade do zero
   (`pytest` + scripts na ordem da seção "Como preparar e executar") e
   preparar a apresentação da defesa.

## Estado atual (TCC-II, detalhado)

- **Os 19 métodos de detecção candidatos estão implementados** em
  `src/anomaly_methods.py`, organizados pela taxonomia de Chandola et al.
  (2009):
  - *Estatísticos paramétricos:* Z-Score, Mahalanobis (janela deslizante),
    GMM, Regressão polinomial, PCA (erro de reconstrução, janela deslizante).
  - *Estatísticos não-paramétricos:* IQR, Histograma (HBOS simplificado), KDE.
  - *Temporais/sequenciais:* Média móvel com desvio padrão, CUSUM, Grubbs,
    ARIMA (grid pequeno de ordens, resíduo one-step-ahead).
  - *Baseados em proximidade:* KNN por distância média, LOF.
  - *Agrupamento:* K-Means por distância ao centroide, CBLOF.
  - *Classificação/ML:* One-Class SVM, Isolation Forest.
  - *Reconstrução:* PCA, **Autoencoder raso** (19º método — extensão
    prometida em `relatorio_anexoII.tex` a pedido do orientador; `MLPRegressor`
    de uma camada como gargalo, mesma representação de janela deslizante do
    PCA, sem framework de deep learning — ver seção
    "Autoencoder e formas de limiarização" abaixo).
- **`src/evaluation.py` e `run_real_experiment.py` cobrem os 19 métodos**;
  `main.py` (experimento didático) continua rodando apenas 4, como
  demonstração rápida.
- **As 3 formas de limiarização prometidas no relatório estão implementadas**
  em `src/thresholding.py` (limiar rígido, estatístico/adaptativo e *fuzzy*)
  — mecanismos de decisão aplicados aos escores de qualquer método, não
  detectores novos. Ver seção "Autoencoder e formas de limiarização" abaixo.
- **Base do NAB selecionada e padronizada (24 séries, 6 categorias)** —
  entrega "ago/26 (1)" do cronograma do TCC-II. Ver seção
  "Seleção e preparação da base (NAB)" abaixo.
- **Extração de características implementada** (`src/feature_extraction.py`:
  força de tendência/sazonalidade via STL, ACF1, ADF, ruído) e já rodada
  sobre as 24 séries (`data/processed/meta_features.csv`) — adianta parte de
  "out/26 (1)" do cronograma.
- **NAB Score implementado** (`src/nab_score.py`) — a métrica alvo
  prioritária prometida no relatório do TCC-I ("Não se usará F1 ponto a
  ponto como critério único"). Reusa a implementação de referência do NAB
  (`src/vendor/nab_sweeper.py`, vendorizada sem modificações,
  `github.com/numenta/NAB`, licença MIT em `src/vendor/NAB_LICENSE.txt`) em
  vez de reimplementar a pontuação por janela. Normaliza 0-100 contra os
  detectores de referência "nulo" e "perfeito", **por série** (adaptação do
  NAB original, que normaliza por corpus inteiro — documentado no docstring
  do módulo). **Rodado em escala** na Etapa 1 (ver seção abaixo).
- **Separação ajuste/teste implementada** — 15 dos 19 métodos
  (`src/anomaly_methods.py`) *e* as formas de limiarização a posteriori
  (`src/thresholding.py`) calibram modelo/limiar **apenas** sobre o segmento
  inicial de AJUSTE (`train_fraction=0.15` por padrão; `n_ajuste =
  min(floor(0.15·n), 750)`, mesma fórmula do "probation" do NAB — logo
  nenhum ponto de calibração entra no NAB Score). A fórmula tem uma
  definição única em `src/particao_ajuste.py` (módulo-folha). Ver seção
  "Separação ajuste/teste" abaixo.
- **Etapa 1 executada** (`run_etapa1.py` + `pontuar_limiarizacao.py` →
  `results/etapa1/`): os 19 métodos sobre as 24 séries, pontuados por NAB
  Score nas **3 formas de limiarização** — "rígido" embutido, "adaptativo" e
  "fuzzy". `nab_scores.csv` tem 1368 linhas (3 × 19 × 24). Ver seção
  "Etapa 1" abaixo.
- **Comparação estatística Friedman + post-hoc Nemenyi executada**
  (`comparar_metodos.py` → `results/etapa1/comparacao_estatistica/`) — Fase
  C concluída. Ver seção "Comparação estatística (Fase C)" abaixo.
- **Seleção de finalistas executada** (`selecionar_finalistas.py` →
  `results/etapa1/selecao_finalistas/`): forma de limiarização fixada por
  método, filtros de inviabilidade/redundância/inferioridade e pool por
  cobertura. Ver seção "Seleção de finalistas (Fase C)" abaixo.
- **Recomendador por similaridade (Fase D)** — `src/recomendador.py`,
  `recomendar.py`: devolve as n melhores opções (método + forma) para uma
  série nova sem rodar detector, a partir das séries parecidas já
  executadas (299: NAB 24 + 28 extras + UCR 247); validado por LOSO
  aninhado contra 5 baselines. Ver seção "Recomendador por similaridade
  (Fase D)" abaixo.
- **UCR Time Series Anomaly Archive integrado ao pipeline** (decisão
  tomada: integração completa, não só validação secundária) — as 250
  séries processadas (`prepare_ucr_dataset.py`, `build_features_table_ucr.py`,
  `run_etapa1_ucr.py`), Etapa 1 e Fase C completas em
  `results/etapa1_ucr/`. Ver seção "UCR Time Series Anomaly Archive"
  abaixo.
- **Meta-aprendiz treinado e validado** (`treinar_meta_aprendiz.py`,
  `HistGradientBoostingClassifier`, NAB+UCR combinados, leave-one-series-out)
  — "out/26" concluído. Ver seção "Meta-aprendiz" abaixo.
- Dependências: **`statsmodels`** (ARIMA e `feature_extraction.py`) e
  **`scikit-learn`** (já usado nos demais métodos; `MLPRegressor` do
  autoencoder não adiciona pacote novo), ambas já em `requirements.txt`.
  `nab_score.py`, `thresholding.py` e `particao_ajuste.py` não adicionam
  dependência nova. `comparar_metodos.py` adiciona **`scikit-posthocs`**
  (post-hoc Nemenyi).

## Estrutura do código

```text
src/
├── data_loader.py         # carrega CSV (timestamp, value) e janelas rotuladas do NAB (combined_windows.json)
├── preprocessing.py       # limpeza e ordenação temporal da série
├── anomaly_methods.py     # os 19 métodos de detecção (uma função detect_* por método)
├── detection_pipeline.py  # aplica os 19 métodos a uma série (regras de parâmetro por série); usado por run_real_experiment.py e run_etapa1.py
├── particao_ajuste.py     # primitivas da partição ajuste/teste (comprimento_ajuste, decisão por quantil no ajuste); módulo-folha só numpy
├── thresholding.py        # 3 formas de limiarização (rígido, adaptativo, fuzzy) aplicadas aos escores
├── evaluation.py          # comparação entre métodos e cálculo de precision/recall/f1 (19 métodos)
├── feature_extraction.py  # características estatísticas por série (STL, ACF1, ADF, ruído)
├── nab_score.py           # NAB Score por série (métrica alvo prioritária), sobre src/vendor/
├── vendor/                # código de terceiros vendorizado sem modificações (ver LICENSE em cada arquivo)
│   ├── nab_sweeper.py     #   Sweeper original do NAB (github.com/numenta/NAB, MIT)
│   ├── nab_profiles.json  #   os 3 perfis oficiais de custo (standard, reward_low_FP/FN_rate)
│   └── NAB_LICENSE.txt    #   licença MIT do NAB, para atribuição
└── visualization.py       # plot da série e das anomalias detectadas

notebooks/
├── 01_experimento_didatico.ipynb     # série sintética curta, inspeção manual
├── 02_experimento_base_real.ipynb    # fluxo completo em uma série real do NAB
├── 03_analise_comparativa.ipynb      # comparação entre métodos
└── 04_metodos_chandola_completo.ipynb # os métodos organizados por taxonomia (ainda reflete os 15 originais, não os 19 atuais)

tests/                       # suíte pytest (data_loader, anomaly_methods, evaluation, integration,
                              # dataset_preparation, feature_extraction, nab_score, thresholding, etapa1,
                              # consistencia_limiarizacao, pontuar_limiarizacao, comparacao_estatistica,
                              # ucr_loader, prepare_ucr_dataset, run_etapa1_ucr, treinar_meta_aprendiz)
main.py                      # roda o experimento didático (série sintética)
run_real_experiment.py       # roda UMA série real do NAB (via src/detection_pipeline.py) + métricas F1
                              # ponto a ponto; para a métrica alvo (NAB Score) em escala, ver run_etapa1.py
select_nab_series.py         # seleciona 24 séries do NAB, diversas e reprodutíveis (ver seção abaixo)
prepare_nab_dataset.py       # carrega/padroniza as 24 séries selecionadas (data/processed/)
build_features_table.py      # roda feature_extraction.py sobre as 24 séries -> meta_features.csv
run_etapa1.py                # Etapa 1: os 19 métodos × as 24 séries, pontuados por NAB Score (formas rígido + adaptativo) -> results/etapa1/
pontuar_limiarizacao.py      # Fase B.2: pontua a forma "fuzzy" a partir de results/etapa1/deteccoes/ (sem re-rodar detector); anexa a nab_scores.csv
comparar_metodos.py          # Fase C: Friedman + post-hoc Nemenyi entre os 19 métodos, por forma de limiarização -> results/etapa1/comparacao_estatistica/
selecionar_finalistas.py     # Fase C (seleção de finalistas): forma por método, filtros, pool por cobertura, baselines -> results/etapa1/selecao_finalistas/
prepare_ucr_dataset.py       # equivalente UCR de prepare_nab_dataset.py -> data/processed_ucr/ (ver seção "UCR Time Series Anomaly Archive")
build_features_table_ucr.py  # equivalente UCR de build_features_table.py -> meta_features_ucr.csv
run_etapa1_ucr.py            # equivalente UCR de run_etapa1.py (retomável) -> results/etapa1_ucr/
treinar_meta_aprendiz.py     # treina/valida o meta-aprendiz (NAB+UCR, LOSO) -> results/meta_aprendiz/
construir_base_conhecimento.py # Fase D: perfil (sem rótulo) + desempenho das 57 opções de cada série já executada -> data/base_conhecimento/
validar_recomendador.py      # Fase D: LOSO aninhado do recomendador por similaridade vs. baselines -> results/recomendador/
recomendar.py                # Fase D: recomenda as n melhores opções para uma série nova (sem rodar detector)
```

## Como preparar e executar

Requer Python 3.10 ou superior.

```bash
cd anomaly-detection-tcc
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python main.py
```

No macOS/Linux, se `python` não estiver disponível antes da ativação, use
`python3 -m venv .venv`. Depois de ativar o ambiente, o comando `python`
aponta para o executável correto.

O script salva os resultados em:

- `results/tables/resultado_experimento_didatico.csv`
- `results/figures/grafico_experimento_didatico.png`

Para abrir os notebooks:

```bash
jupyter notebook notebooks/
```

## Dados reais e rótulos (NAB)

Para rodar o exemplo real completo, baixe do repositório oficial do NAB
(disponível também em `Fontes/NAB-master` neste projeto):

1. Série temporal, ex.: `data/realKnownCause/ambient_temperature_system_failure.csv`
2. Janelas rotuladas: `labels/combined_windows.json`

Organize localmente assim:

```text
data/
├── labels/
│   └── combined_windows.json
└── raw/
    └── ambient_temperature_system_failure.csv
```

O CSV precisa conter `timestamp` e `value`. Execute:

```bash
python run_real_experiment.py
```

Para outra série NAB, informe o arquivo e a chave usada no JSON:

```bash
python run_real_experiment.py \
  --csv data/raw/machine_temperature_system_failure.csv \
  --labels data/labels/combined_windows.json \
  --series-key realKnownCause/machine_temperature_system_failure.csv
```

O comando gera as detecções, métricas (`precision`, `recall`, `f1` e matriz de
confusão) e o gráfico em `results/`. Essas métricas tratam cada ponto dentro
de uma janela NAB como anômalo; são úteis para comparação inicial, mas não
substituem o score temporal oficial do NAB (`Fontes/NAB-master/results/final_results.json`,
usado apenas como referência externa).

## Seleção e preparação da base (NAB)

O NAB tem 58 séries rotuladas em 7 categorias; `artificialNoAnomaly` (5
séries) não tem nenhuma janela de anomalia e por isso é excluída — sem
anomalia não há "método vencedor" para rotular o meta-aprendiz. Das 6
categorias restantes (53 séries), `select_nab_series.py` escolhe até 4 por
categoria em posições igualmente espaçadas pelo número de observações
(cobrindo série curta/mediana/longa da categoria, não as primeiras por ordem
alfabética) — resultando em 24 séries, dentro da faixa de 20-25 planejada.
A regra é determinística e documentada no próprio script; rodar de novo
reproduz a mesma seleção.

```bash
python select_nab_series.py --nab-source ../../Fontes/NAB-master
python prepare_nab_dataset.py --nab-source ../../Fontes/NAB-master
python build_features_table.py
```

- `select_nab_series.py` → `data/nab_selecao_series.csv` (quais séries e por quê).
- `prepare_nab_dataset.py` → copia os CSVs brutos para `data/raw/`, aplica
  `load_csv_series` + `prepare_time_series` + `add_window_labels` (mesmas
  funções do `run_real_experiment.py`) e salva cada série padronizada em
  `data/processed/<categoria>__<arquivo>.csv` (`timestamp`, `value`,
  `anomalia_real`), além do manifesto `data/processed/dataset_manifest.csv`
  (linhas, período coberto, intervalo de amostragem, % de pontos anômalos —
  a "documentação da base" do cronograma).
- `build_features_table.py` → roda `src/feature_extraction.py` (decomposição
  STL robusta, força de tendência/sazonalidade, ACF1, teste ADF) sobre as 24
  séries processadas e salva `data/processed/meta_features.csv` — o X do
  meta-aprendiz. **Atenção**: a STL robusta é lenta nas séries maiores
  (~40s nas séries de ~15-23 mil pontos); rodar o script completo leva
  alguns minutos.

Os 19 métodos já foram executados sobre essas 24 séries (`run_etapa1.py`,
seção "Etapa 1" abaixo), usando `data/processed/*.csv` como entrada.

## Etapa 1 — os 19 métodos × as 24 séries

`run_etapa1.py` roda o pipeline completo de detecção (`src/detection_pipeline.py`,
os 19 métodos com regras de parâmetro por série) sobre cada uma das 24
séries de `data/processed/` e pontua cada método com o **NAB Score**
(`src/nab_score.py`) — não F1 ponto a ponto. Usa as versões corrigidas na
Fase A (separação ajuste/teste).

```bash
python run_etapa1.py --nab-source ../../Fontes/NAB-master
# opções: --contamination 0.01  --train-fraction 0.15  --perfil standard  --limit N
#         --frac-refratario 0.01
python pontuar_limiarizacao.py --nab-source ../../Fontes/NAB-master
# opções: --percentil-baixo 70  --percentil-alto 95  --corte-defuzzificacao 0.5  --forcar
#         --frac-refratario 0.01
```

As **3 formas de limiarização**, todas causais, são pontuadas:
- `forma_limiar = "rigido"` — a decisão embutida em cada `detect_*` (quantil
  de `contamination` sobre o segmento de ajuste), gravada por `run_etapa1.py`;
- `"adaptativo"` — `thresholding.limiar_adaptativo` (mediana + k·MAD em
  janela móvel causal), gravada por `run_etapa1.py`;
- `"fuzzy"` — `thresholding.limiar_fuzzy` (grau de pertinência entre dois
  percentis do escore, calibrados só no segmento de ajuste),
  gravada por `pontuar_limiarizacao.py` a partir de `deteccoes/<slug>.csv.gz`
  (**sem re-rodar detector**) e **anexada** a `nab_scores.csv`.

`nab_scores.csv` fica com **1368 linhas** = 3 formas × 19 métodos × 24
séries.

Saída em `results/etapa1/`:

- `nab_scores.csv` — a matriz: 1 linha por (série, método, forma_limiar).
  Colunas: `serie`, `categoria`, `chave_rotulo`, `n_obs`, `metodo`,
  `forma_limiar`, `perfil`, `score_bruto`, `score_nulo`, `score_perfeito`,
  `score_normalizado`, `n_anomalias_detectadas`, `frac_anomalias_detectadas`,
  `n_alarmes`, `frac_refratario`, `tempo_deteccao_s`, `erro`.
  `n_anomalias_detectadas` conta **pontos** marcados pelo método;
  `n_alarmes`, os **alarmes** que efetivamente entram no NAB Score depois do
  pós-processamento (ver "Pós-processamento em alarmes" abaixo).
- `deteccoes/<slug>.csv.gz` — escores (`score_*`) e decisões (`anomalia_*`,
  `anomalia_*_adaptativo`) por ponto, para reprocessar (outro perfil, outra
  forma de limiarização) sem re-rodar os detectores. `pd.read_csv` lê o
  `.gz` direto.
- `vencedores.csv` — por (série, forma): método de maior `score_normalizado`,
  o score, e a margem para o 2º (preview do alvo do meta-aprendiz).
- `resumo_execucao.json` — data, tempos, parâmetros, lista de falhas
  (série × método × motivo), versões das bibliotecas.
- `resumo_limiarizacao.json` — metadados da rodada `pontuar_limiarizacao.py`,
  incluindo a checagem de consistência do "rígido recalibrado" (o
  `limiar_rigido` de `thresholding.py`, recalibrado no ajuste, tem de
  reproduzir `anomalia_<metodo>` — 0 divergências reais / 336 checagens).

Um método que falha numa série (ex.: ARIMA não converge) é registrado em
`resumo_execucao.json` e na coluna `erro`, sem interromper os demais.

**Leitura dos resultados** (ver `Texto/diario_execucao_tcc2.md`, entradas de
02/09/2026): com `contamination` fixo, o quantil não-supervisionado
super-marca em séries com deriva — a maioria dos `score_normalizado` fica
negativa. Sob a forma **rígida**, os dois métodos de corte teórico fixo
(`grubbs`, `zscore`) são os melhores; sob a forma **fuzzy**, o corte por
percentil achata essa vantagem e o `iqr` passa a dominar (13/24 séries). O
ranking *relativo por série* — o que as Fases C/D usam — continua válido em
qualquer forma.

## Comparação estatística (Fase C)

`comparar_metodos.py` roda, **separadamente para cada uma das 3 formas de
limiarização** (rígido, adaptativo, fuzzy), a comparação estatística entre
os 19 métodos prometida no protocolo do relatório (`capitulos/04-metodologia.tex`
§4.7.1 — arquivo fora deste repositório, vive na monografia):

1. Pivota `results/etapa1/nab_scores.csv` numa matriz série (24 linhas) ×
   método (19 colunas) de `score_normalizado`; aborta com erro claro se
   houver linha com `erro` preenchido ou valor faltante (não deveria haver,
   a Etapa 1 não teve falhas).
2. Teste de **Friedman** (`scipy.stats.friedmanchisquare`) sobre essa
   matriz, tratando cada série como um bloco.
3. Se `p < 0.05`, post-hoc de **Nemenyi**
   (`scikit_posthocs.posthoc_nemenyi_friedman`) — matriz de p-values
   pareados entre os 19 métodos.
4. Rank médio por método (base do diagrama de diferença crítica, Demšar
   2006).

```bash
python comparar_metodos.py
# opções: --nab-scores results/etapa1/nab_scores.csv  --saida results/etapa1/comparacao_estatistica
```

Saída em `results/etapa1/comparacao_estatistica/`:

- `friedman_resumo.json` — estatística, p-valor e significância por forma
  de limiarização.
- `tabelas/ranks_medios_<forma>.csv` — método × rank médio, ordenado do
  melhor pro pior.
- `tabelas/nemenyi_<forma>.csv` — matriz 19×19 de p-values pareados
  (só gerada se o Friedman for significativo).
- `figuras/diagrama_diferenca_critica_<forma>.png` — rank médio por método
  com barras ligando os grupos estatisticamente indistinguíveis (p ≥ 0.05).

**Blocos por grupo** (desde 08/10/2026, `--agrupamento`, padrão `base`):
séries que não são independentes (no UCR, as variantes
DISTORTED/NOISE/original da mesma série-base; no NAB, a mesma entidade;
ver `src/grupos_series.py`) viram um bloco só, com a média dos scores.
NAB-24 → 21 blocos; UCR → 100 blocos. `--agrupamento serie` reproduz a
versão antiga.

**Resultado obtido** (08/10/2026, pontuação por alarmes, 21 blocos;
detalhes em `results/etapa1/comparacao_estatistica/RESULTADOS.md`):
Friedman significativo nas 3 formas (`rigido`: χ²=67.7, p≈1.1e-7;
`adaptativo`: χ²=162.4, p≈2.8e-25; `fuzzy`: χ²=146.5, p≈3.6e-22). Os 3
melhores por rank médio: rígido zscore, grubbs, mahalanobis; adaptativo
pca, mahalanobis, svm; fuzzy cusum, mahalanobis, autoencoder. Com 21
blocos o NAB discrimina pouco (no rígido, 15 de 18 métodos são
indistinguíveis do 1º).
A leitura antiga ("grubbs/zscore no topo do rígido, iqr no topo do fuzzy")
era, em boa parte, efeito da pontuação por ponto, que favorecia métodos
que marcam pouco.

Depende de **`scikit-posthocs`** (novo em `requirements.txt`; traz
`seaborn` como dependência transitiva, usado internamente pela biblioteca).

## Seleção de finalistas (Fase C)

`selecionar_finalistas.py` escolhe o pool de métodos finalistas **só a
partir de `results/etapa1/nab_scores.csv`** (nenhum detector é re-rodado),
nas 24 séries do NAB:

1. **Forma de limiarização por método** — para cada método, rankeia as 3
   formas dentro de cada série e fixa a de menor rank mediano (desempate:
   rank médio, score mediano). Em separado, compara as 3 formas por
   Friedman + Iman-Davenport + Nemenyi (bloco = par série × método).
2. **Filtros de eliminação** sobre os 19 métodos (forma fixada):
   a) inviáveis — `erro` preenchido, score `NaN`, ou custo desproporcional
      (tempo mediano > 1 s/série **e** > 100× a mediana dos 19);
   b) redundância — Spearman entre pares ao longo das séries, calculado
      sobre o **rank de cada método dentro da série** (`correlacao_metodos`);
      se ρ > 0.9, mantém o de melhor rank médio. Sobre o score bruto o ρ
      fica inflado pela dificuldade comum da série (série difícil → todos
      baixos); essa versão é salva só como comparação;
   c) inferioridade — Friedman + Iman-Davenport + Nemenyi (α=0.05) sobre
      os 19; elimina quem fica além da diferença crítica do líder;
   d) **resgate por contribuição marginal** (`resgatar_por_contribuicao`) —
      um método eliminado em (b)/(c) volta se cobrir ≥ 1 série que nenhum
      aceito cobre (iterativo, o que cobre mais primeiro). O rank médio
      mede desempenho *geral*; o recomendador precisa de *complementaridade*.
   `candidatos_pos_filtros(matriz, series_subset, ...)` roda b-c-d só com
   as séries dadas (para a Fase D refazer tudo dentro de cada fold LOSO).
3. **Pool por cobertura** — `selecionar_pool(scores_df, series_subset, eps,
   max_por_familia, tamanho)`: série *s* é coberta por *m* se
   `score(m,s) ≥ max_score(s) − eps`; greedy set cover sobre os
   candidatos, no máximo `max_por_familia` por família (Tabela 1 da
   proposta do TCC-I; dicionário `FAMILIAS`), e depois o que mais reduz o
   regret médio. O regret é sempre contra o oráculo dos 19. Tamanho final
   `--k 6` (decisão registrada); a regra de cotovelo (`escolher_cotovelo`)
   continua calculada e reportada (`--k 0` usa ela). Curvas de
   sensibilidade: só sobreviventes (sem resgate) e os 19 sem filtros.
4. **Baselines** (regret vs. oráculo dos 19, média e mediana): single-best
   (melhor média), vencedor mais frequente, aleatório (esperança analítica);
   e **taxa de empates** (fração de séries com 1º e 2º a até `eps` pontos).

```bash
python selecionar_finalistas.py
# opções: --k 6  --rho-max 0.9  --base-redundancia ranks  --eps 5  --min-unicas 1
#         --max-por-familia 2  --alvo 6  --faixa 5 8  --tamanho-curva 10
python -m pytest tests/test_selecionar_finalistas.py
```

Saída em `results/etapa1/selecao_finalistas/`:

- `resumo_selecao.json` — parâmetros, forma por método, Friedman/ID/CD
  (formas e métodos), eliminados por filtro, resgatados, candidatos, pool
  final, cotovelo pela regra, sensibilidades, taxas de empate.
- `tabelas/` — `forma_por_metodo.csv`, `comparacao_formas_{ranks,nemenyi}.csv`,
  `matriz_forma_fixada.csv` (série × método), `filtro_a_inviaveis.csv`,
  `filtro_b_redundancia.csv`, `filtro_b_redundancia_sobre_scores.csv`,
  `spearman_metodos_{ranks,scores}.csv`, `filtro_c_inferioridade.csv`,
  `nemenyi_metodos.csv`, `resgate_contribuicao_marginal.csv`,
  `status_filtros.csv` (inclui vitórias e séries cobertas por método),
  `curva_regret_pool{,_sem_resgate,_sem_filtros}.csv`, `pool_final.csv`,
  `baselines_regret.csv`.
- `figuras/` — `diagrama_cd_metodos.png`, `diagrama_cd_formas.png`,
  `matriz_spearman.png` (ranks), `matriz_spearman_scores.png`,
  `curva_regret_pool.png`.

**Resultado obtido (08/10/2026, pontuação por alarmes):** rígido fixado em
16/19 métodos (adaptativo em `svm`; fuzzy em `cusum` e `iqr`); Friedman
entre formas χ²=259.2 (p≈5.3e-57). Entre os 19 métodos: χ²=44.7
(p≈4.6e-4), CD=5.71. Nenhum inviável nem redundante; 2 inferiores (`iqr`,
`media_movel`), dos quais `media_movel` é resgatado (cobre 1 série
sozinho). **Pool final (k=6): `grubbs` (rígido), `svm` (adaptativo),
`zscore` (rígido), `autoencoder` (rígido), `lof` (rígido), `media_movel`
(rígido)**: regret médio do oráculo do pool 1.57 (mediano 0) contra
28.97 do single-best (`zscore`). Cotovelo pela regra em k=8 (cobertura
máxima 92%).

*Resultado anterior* (30/09/2026, pontuação por ponto): o rígido é a forma fixada em 16/19
métodos (adaptativo em `svm`, `iqr`, `cusum`); Friedman entre formas
χ²=371.7 (p≈1.9e-81), F_ID(2, 910)=313.0 (p≈3.5e-104), CD=0.155; as 3
formas diferem par a par (rank médio 1.33 / 2.09 / 2.58). Entre os 19
métodos: χ²=116.0 (p≈2.4e-16), F_ID(18, 414)=8.44 (p≈2.3e-19), CD=5.71.
Nenhum inviável; nenhum redundante (maior ρ sobre ranks = 0.61); 8
inferiores ao líder `grubbs`, dos quais `mahalanobis`, `regressao` e
`autoencoder` são resgatados (cobrem 5 séries que nenhum sobrevivente
cobre). Pool final (k=6): `grubbs` (rígido, estatísticos), `regressao`
(rígido, previsão/resíduos), `isolation_forest` (rígido,
fronteira/isolamento), `mahalanobis` (rígido, estatísticos), `kmeans`
(rígido, agrupamento), `knn` (rígido, proximidade/densidade) — cobre 88%
das séries, regret médio 2.58 (mediano 0) contra 22.35 (mediano 11.63) do
single-best (`grubbs`). Ver o diário de 30/09/2026.

## UCR Time Series Anomaly Archive

Pipeline paralelo ao do NAB (mesmos 19 métodos, mesmo NAB Score, mesmas 3
formas de limiarização), aplicado às 250 séries do UCR Anomaly Archive
(`data/ucr_anomaly_archive/`, incluindo o PDF de Wu & Keogh, "Current Time
Series Anomaly Detection Benchmarks are Flawed", que motivou a criação
desse arquivo — cada série tem uma única janela de anomalia, curada, e um
corte treino/teste explícito, evitando os problemas de rotulagem do NAB).
Decisão registrada: **integração completa** ao pipeline (não só validação
secundária), com o segmento de ajuste vindo do **corte do próprio arquivo
UCR** (`fim_treino` embutido no nome, não a fórmula `0.15/750` do NAB).

Formato do UCR (bem diferente do NAB): um arquivo `.txt` por série, uma
coluna de valores sem cabeçalho, sem timestamp — `<indice>_UCR_Anomaly_
<nome>_<fim_treino>_<inicio_anomalia>_<fim_anomalia>.txt`. `src/ucr_loader.py`
faz o parsing e sintetiza timestamps só para reaproveitar `add_window_labels`
(mesmo mecanismo de janela do NAB) — a frequência sintética é `"ms"`
(1 milissegundo/ponto), não algo maior, para não estourar o intervalo
representável por `datetime64[ns]` nas séries de até ~900 mil pontos.

```bash
python prepare_ucr_dataset.py        # -> data/processed_ucr/ (não versionado, ver .gitignore)
python build_features_table_ucr.py   # -> data/processed_ucr/meta_features_ucr.csv
python run_etapa1_ucr.py             # -> results/etapa1_ucr/ (retomável, ver abaixo)
                                     #    opção: --frac-refratario 0.01
python comparar_metodos.py --nab-scores results/etapa1_ucr/nab_scores_validas.csv \
  --saida results/etapa1_ucr/comparacao_estatistica
```

**Duas correções em `src/` foram necessárias** (série real de até ~900 mil
pontos, segmento de ajuste de até 250 mil — muito maior que qualquer coisa
que o NAB produz), ambas com teste de regressão e comportamento default
inalterado para o NAB:

- **Teto de `comprimento_ajuste`** (`min(train_fraction·n, train_fraction·5000)`,
  pensado para as ~20 mil observações do NAB): os 15 métodos que calibram
  no ajuste ganharam um parâmetro `n_ajuste` explícito (`src/anomaly_methods.py`,
  `src/detection_pipeline.py`) que sobrepõe `train_fraction` e bypassa esse
  teto — sem ele, o segmento de ajuste do UCR ficaria travado em ~750
  pontos mesmo quando o arquivo garante um trecho livre de anomalia muito
  maior.
- **`detect_one_class_svm` inviável em treinos grandes**: o solver RBF do
  libsvm (`sklearn.svm.OneClassSVM`) escala muito pior que quadrático em
  dados reais — uma série do UCR com ~190 mil pontos de ajuste levou
  **12h37min** nesse único método antes da correção. `svm_max_treino`
  (novo parâmetro, default `5000` em `run_etapa1_ucr.py`) treina numa
  subamostra igualmente espaçada do segmento de ajuste em vez do segmento
  inteiro — a mesma série passou a levar **53 minutos** (a etapa inteira,
  os 19 métodos, não só a SVM).
- Também ajustado (sem exigir mudança em `src/`): `feature_extraction.py`
  ganhou `adf_maxlag` (defasagem fixa pro teste ADF, em vez da busca
  `autolag="AIC"`) — a busca padrão levava ~60s/~12GB de RAM por série de
  900 mil pontos mesmo limitada a 50 defasagens; `build_features_table_ucr.py`
  usa `adf_maxlag=20` (~0.8s/~0.8GB).

**`run_etapa1_ucr.py` é retomável** (`retomar=True`, default): se
`deteccoes/<slug>.csv.gz` já existir de uma rodada anterior (ex.:
interrompida por um problema como o da SVM acima), pontua a partir dele em
vez de re-rodar os detectores — só séries novas são (re)processadas. Usado
na prática: a correção da SVM foi feita a meio de uma rodada de 250
séries; retomar preservou as ~6h já gastas nas primeiras 239.

**Resultado obtido**: 250/250 séries processadas, 0 falha de execução —
3 séries (`resperation2`, em 3 variantes: `DISTORTED`/`NOISE`/original)
têm janela de anomalia de **1 único ponto**, o que causa `ZeroDivisionError`
no NAB Score (código vendorizado do NAB, `src/vendor/nab_sweeper.py`) — um
caso degenerado da própria janela, documentado, sem interromper as demais
(171 de 14250 linhas em `nab_scores.csv` ficam com `erro` preenchido;
`nab_scores_validas.csv` é a mesma tabela sem essas 3 séries, usada pela
Fase C). **Corrigido em 07/10/2026** (refletido em `results/etapa1_ucr/`
desde a repontuação de 08/10/2026 — 250/250 séries, 0 falhas): a causa era a janela de
pontuação igual à região rotulada estrita — o `Sweeper` divide a distância
pós-janela por `largura - 1`. Com a janela no padrão NAB (10% de n, ver
abaixo) a largura nunca é 1, e `calcular_nab_score` passou a recusar
janela de < 2 pontos com mensagem clara. Fase C (08/10/2026, 250 séries
em 100 blocos por série-base, pontuação por alarmes): lideram
mahalanobis, autoencoder e pca no rígido e cusum no adaptativo e no
fuzzy, **concordando com o NAB** nos líderes do rígido e do fuzzy (ver
`results/etapa1_ucr/comparacao_estatistica/RESULTADOS.md`).

`forca_tendencia`/`forca_sazonalidade` saem sempre `NaN` em
`meta_features_ucr.csv`: o UCR não tem taxa de amostragem real (timestamps
são sintéticos), então a hipótese de sazonalidade diária de
`feature_extraction.inferir_periodo_sazonal` não se aplica — pendência a
decidir antes de treinar o meta-aprendiz combinando NAB + UCR (imputar,
descartar as 2 colunas, ou usar `origem` como feature).

Dados grandes e regeneráveis (`data/processed_ucr/`,
`results/etapa1_ucr/deteccoes/`, ~3.2GB) ficam fora do git (`.gitignore`) —
regenerados a partir de `data/ucr_anomaly_archive/` (já versionado) com os
comandos acima.

## NAB Score (métrica alvo do meta-rótulo)

### Pós-processamento em alarmes e pontuação do UCR (07/10/2026)

Diagnóstico: no UCR, 221 de 247 séries tinham o "não detectar nada" como
vencedor. Os métodos emitem decisão **por ponto**, e o NAB Score pune cada
ponto fora da janela como FP (≈ −0,11 no perfil `standard`). Com 1 janela
por série, nulo = −1 e perfeito = +1, logo ~9 FPs já levam o score abaixo
de zero — e a mediana UCR (30 mil pontos, anomalia de 101) tinha ~280 flags
no rígido e 3.000+ no adaptativo/fuzzy. Baixar `contamination` não é a
solução (o valor "certo" dependeria do rótulo — vazamento). Três mudanças,
aplicadas igualmente às 3 formas de limiarização:

1. **Alarmes esparsos** (`src/alarmes.py`, NAB e UCR): imediatamente antes
   do NAB Score, cada coluna `anomalia_*` é convertida em alarmes — cada
   sequência de pontos marcados consecutivos vira **1 evento → 1 alarme no
   primeiro ponto**, e eventos que começam dentro de um **período
   refratário** de `r = round(frac_refratario · n)` pontos após o último
   alarme são descartados (`--frac-refratario`, default `0.01`; `0` = só
   dedup de eventos). `r` depende só de `n` — nenhum rótulo é usado. Isso
   imita a saída esparsa dos detectores do NAB original, para os quais o
   NAB Score foi desenhado. `nab_scores.csv` registra os dois números
   (`n_anomalias_detectadas` em pontos, `n_alarmes`).
2. **Janela UCR no padrão NAB** (`src/ucr_loader.janela_nab_ucr`): largura
   = 10% de n (1 anomalia por série), centrada no meio da região rotulada,
   deslocada para caber na série e sempre contendo a região rotulada
   inteira. `anomalia_real` continua sendo a região rotulada estrita; só a
   janela de *pontuação* muda.
3. **Probation UCR = `fim_treino`** (`calcular_nab_score(n_probation=...)`):
   o `Sweeper` do NAB limita o probation a `min(floor(f·n), f·5000)`.
   Passar `f = fim_treino/n` (como antes) dava, por esse teto, ~1.500
   pontos de probation na série mediana em vez de ~9.000 — em **todas** as
   250 séries (a menor tem 6.684 pontos) — e as flags do adaptativo/fuzzy
   dentro do segmento de ajuste viravam FP. A subclasse
   `_SweeperProbationFixo` (o vendor segue sem modificações) usa o
   comprimento absoluto. **O NAB não tem esse problema**: lá
   `n_ajuste = comprimento_ajuste(n, 0.15) = min(floor(0,15n), 750)`, a
   mesma fórmula do probation do `Sweeper`.

Efeito medido no piloto (20 séries UCR + 5 NAB, repontuadas a partir das
detecções salvas, sem re-rodar detectores): ver `results/piloto_alarmes/`
e a seção "Piloto de alarmes" abaixo.

`src/nab_score.py` calcula o NAB Score de UM método sobre UMA série, a
partir da decisão binária já calculada (a coluna `anomalia_<metodo>` — não
varre limiares usando os rótulos, para não violar a separação ajuste/teste
prometida no relatório):

```python
from src.data_loader import load_nab_windows
from src.nab_score import calcular_nab_score, avaliar_nab_score_todos_metodos

windows = load_nab_windows("data/labels/combined_windows.json", "realTraffic/speed_7578.csv")

# um método:
calcular_nab_score(serie["timestamp"], serie["anomalia_zscore"], windows, "realTraffic/speed_7578.csv")
# {'score_bruto': ..., 'score_nulo': ..., 'score_perfeito': ..., 'score_normalizado': ...}

# todos os métodos já calculados no dataframe de uma vez (uma linha por método):
avaliar_nab_score_todos_metodos(serie, "timestamp", windows, "realTraffic/speed_7578.csv")
```

`score_normalizado` fica em 0-100 (0 = "detectar nada", 100 = "acertar
exatamente as janelas, sem falso positivo"; pode passar de 100 ou ficar
negativo em séries degeneradas — o denominador da normalização, ver
docstring do módulo). Reusa a implementação de referência do NAB
(`src/vendor/nab_sweeper.py`), com uma diferença documentada: o NAB
original normaliza por *corpus inteiro*; aqui a normalização é **por
série**, porque cada série é uma observação do meta-aprendiz. Os 3 perfis
oficiais do NAB (`standard`, `reward_low_FP_rate`, `reward_low_FN_rate`)
estão disponíveis via o parâmetro `perfil`.

**Pendente**: `run_real_experiment.py` ainda usa F1 ponto a ponto — migrar
para `nab_score.py` faz parte da Etapa 1 (rodar os 19 métodos nas 24
séries), para que a matriz série×método já saia na métrica prometida no
relatório em vez de precisar ser recalculada depois.

### Piloto de alarmes (07/10/2026)

`python piloto_alarmes.py` — 20 séries UCR (estratificadas por tipo no
nome: 12 original, 7 DISTORTED, 1 NOISE; seed 42) + 5 do NAB (1 por
categoria sorteada), repontuadas a partir de `results/etapa1*/deteccoes/`
(sem re-rodar detector, sem escrever em `results/etapa1*/`). `atual` = scores
gravados; `sem_pos` = nova janela/probation sem alarmes (controle; no NAB
reproduz `atual` com diferença máxima de 2e-12); `frac=<f>` = com alarmes.
"Vencedor mudou" compara o vencedor efetivo (`nulo` se nenhum método tem
score > 0) com o de `atual`.

| fonte | forma | config | séries | melhor > 0 | mediana score | mediana vencedor | mínimo | mediana alarmes | vencedor mudou |
|---|---|---|---|---|---|---|---|---|---|
| NAB | adaptativo | atual | 5 | 4 | -738.3 | 25.7 | -4.65e+03 | 313 | 0/5 |
| NAB | adaptativo | sem_pos | 5 | 4 | -738.3 | 25.7 | -4.65e+03 | 313 | 0/5 |
| NAB | adaptativo | frac=0 | 5 | 4 | -208.9 | 66.3 | -2.26e+03 | 89 | 1/5 |
| NAB | adaptativo | frac=0.005 | 5 | 4 | -38.2 | 82.9 | -351 | 43 | 0/5 |
| NAB | adaptativo | frac=0.01 | 5 | 5 | -3.0 | 82.9 | -166 | 29 | 1/5 |
| NAB | adaptativo | frac=0.02 | 5 | 5 | 24.7 | 82.9 | -82.5 | 22 | 1/5 |
| NAB | fuzzy | atual | 5 | 3 | -1020.3 | 3.9 | -8.85e+03 | 373 | 0/5 |
| NAB | fuzzy | sem_pos | 5 | 3 | -1020.3 | 3.9 | -8.85e+03 | 373 | 0/5 |
| NAB | fuzzy | frac=0 | 5 | 5 | -296.9 | 56.5 | -3.41e+03 | 151 | 4/5 |
| NAB | fuzzy | frac=0.005 | 5 | 5 | -69.5 | 67.4 | -473 | 49 | 4/5 |
| NAB | fuzzy | frac=0.01 | 5 | 5 | -20.9 | 71.4 | -242 | 38 | 3/5 |
| NAB | fuzzy | frac=0.02 | 5 | 5 | 17.9 | 77.3 | -75.9 | 27 | 3/5 |
| NAB | rigido | atual | 5 | 5 | -44.0 | 87.6 | -1.59e+04 | 59 | 0/5 |
| NAB | rigido | sem_pos | 5 | 5 | -44.0 | 87.6 | -1.59e+04 | 59 | 0/5 |
| NAB | rigido | frac=0 | 5 | 5 | -10.6 | 87.6 | -956 | 26 | 1/5 |
| NAB | rigido | frac=0.005 | 5 | 5 | 29.6 | 87.6 | -137 | 14 | 1/5 |
| NAB | rigido | frac=0.01 | 5 | 5 | 33.9 | 87.6 | -114 | 12 | 1/5 |
| NAB | rigido | frac=0.02 | 5 | 5 | 45.7 | 88.4 | -74.9 | 11 | 1/5 |
| UCR | adaptativo | atual | 20 | 0 | -13925.8 | -22.0 | -2.99e+05 | 2726.5 | 0/20 |
| UCR | adaptativo | sem_pos | 20 | 1 | -7620.9 | -21.9 | -1.89e+05 | 2726.5 | 1/20 |
| UCR | adaptativo | frac=0 | 20 | 8 | -1683.9 | 0.0 | -3.53e+04 | 730.5 | 8/20 |
| UCR | adaptativo | frac=0.005 | 20 | 10 | -287.3 | 2.4 | -755 | 167 | 10/20 |
| UCR | adaptativo | frac=0.01 | 20 | 10 | -103.7 | 2.4 | -330 | 91 | 10/20 |
| UCR | adaptativo | frac=0.02 | 20 | 13 | -14.7 | 29.3 | -121 | 47 | 13/20 |
| UCR | fuzzy | atual | 20 | 0 | -17629.8 | -22.0 | -1.13e+06 | 3485.5 | 0/20 |
| UCR | fuzzy | sem_pos | 20 | 0 | -10916.8 | -5.5 | -7.15e+05 | 3485.5 | 0/20 |
| UCR | fuzzy | frac=0 | 20 | 3 | -1721.5 | 0.0 | -5.29e+04 | 717 | 3/20 |
| UCR | fuzzy | frac=0.005 | 20 | 4 | -311.7 | 0.0 | -753 | 172.5 | 4/20 |
| UCR | fuzzy | frac=0.01 | 20 | 6 | -118.4 | 0.0 | -333 | 92 | 6/20 |
| UCR | fuzzy | frac=0.02 | 20 | 12 | -19.1 | 12.2 | -122 | 48 | 12/20 |
| UCR | rigido | atual | 20 | 0 | -1042.2 | 0.0 | -4.94e+06 | 202 | 0/20 |
| UCR | rigido | sem_pos | 20 | 2 | -761.6 | 0.0 | -3.13e+06 | 202 | 2/20 |
| UCR | rigido | frac=0 | 20 | 11 | -245.1 | 43.7 | -2.31e+04 | 80 | 11/20 |
| UCR | rigido | frac=0.005 | 20 | 16 | -72.3 | 49.2 | -619 | 40 | 16/20 |
| UCR | rigido | frac=0.01 | 20 | 16 | -39.8 | 60.8 | -300 | 30 | 16/20 |
| UCR | rigido | frac=0.02 | 20 | 18 | 0.0 | 66.3 | -107 | 21 | 18/20 |

Leitura:
- **UCR:** com `frac=0.01`, as séries com algum método acima do nulo vão de
  0/20 para 16/20 (rígido), 10/20 (adaptativo) e 6/20 (fuzzy). Os
  vencedores que surgem são variados (rígido: mahalanobis 5, cusum 4,
  autoencoder 3, pca 2, ...), não um único método. A janela/probation
  sozinhos (`sem_pos`) quase não mudam o quadro (0→2 no rígido) — o efeito
  vem dos alarmes.
- **Piso do score:** o mínimo cai de −4,9·10⁶ para −300 (`frac=0.01`). Isso
  é em parte **mecânico**: o refratário limita os alarmes a ≈ 1/frac por
  série (máximo observado: 100 com 0,01; 50 com 0,02), o que limita o pior
  score possível. Com `frac=0` (só dedup) o mínimo ainda chega a −2·10⁴/
  −5·10⁴.
- **NAB:** mesma direção, menos intensa (já eram 5/5, 4/5 e 3/5
  informativas; fuzzy vai a 5/5).

### Etapa 1 repontuada com alarmes (08/10/2026)

`frac_refratario = 0.01` (fixado antes do piloto; justificativa: metade da
janela mais estreita do NAB — 2% de n numa série com 5 anomalias — de modo
que um FP logo antes da janela não apaga o acerto dentro dela; ranking dos
métodos estável entre 0,005 e 0,01, Spearman 0,89–0,99 no piloto). 0,005 e
0,02 ficam como análise de sensibilidade.

**Nenhum detector foi re-rodado** — só a pontuação mudou:
- UCR: `python run_etapa1_ucr.py --frac-refratario 0.01` (caminho de
  retomada, 250/250 séries a partir de `deteccoes/`, 0 falhas, 87 min).
  `nab_scores_validas.csv` regenerado (agora = todas as 250).
- NAB e NAB extra: `python repontuar_etapa1_nab.py --frac-refratario 0.01`
  (+ `--processed-dir data/processed_nab_extra --output-dir
  results/etapa1_nab_extra`). Script novo porque **re-rodar
  `run_etapa1.py` nesta máquina não reproduz as detecções do NAB-24**: elas
  foram geradas no outro computador (Python 3.14, numpy 2.4.6, scipy
  1.17.1, scikit-learn 1.9.0 × aqui 3.13 / 2.5.3 / 1.18.1 / 1.9.1), e LOF,
  One-Class SVM e ARIMA trocam decisões perto do limiar (23/24 séries;
  ~5 mil decisões da SVM). O NAB extra, gerado nesta máquina, se reproduz
  sem nenhuma decisão trocada. Para isolar a mudança de pontuação, as
  detecções originais (versionadas) foram mantidas. Checagem de
  consistência do rígido recalibrado: NAB 0/336 divergências (igual ao
  registro original), NAB extra 24/392 (igual ao original).
  `resumo_execucao.json`/`resumo_limiarizacao.json` continuam descrevendo a
  rodada de detecção; a repontuação está em `resumo_repontuacao.json`.

| base | forma | antes: informativas | depois: informativas | antes: mediana | depois: mediana | antes: mínimo | depois: mínimo | antes: mediana alarmes/pontos | depois: mediana alarmes |
|---|---|---|---|---|---|---|---|---|---|
| NAB | adaptativo | 12/24 | 23/24 | -450.9 | 13.2 | -6280.0 | -253.0 | 283.5 | 38 |
| NAB | fuzzy | 10/24 | 23/24 | -1031.4 | -1.9 | -24800.0 | -254.0 | 486 | 49 |
| NAB | rigido | 21/24 | 24/24 | -55.7 | 35.8 | -23400.0 | -166.0 | 83 | 17 |
| NAB extra | adaptativo | 9/28 | 22/28 | -774.4 | -11.6 | -26100.0 | -368.0 | 445.5 | 52 |
| NAB extra | fuzzy | 6/28 | 24/28 | -1724.5 | -15.5 | -59200.0 | -373.0 | 827 | 56 |
| NAB extra | rigido | 21/28 | 26/28 | -220.2 | 23.6 | -40700.0 | -357.0 | 149.5 | 24.5 |
| UCR | adaptativo | 9/247 | 97/250 | -15595.4 | -152.0 | -439000.0 | -360.0 | 3102 | 89 |
| UCR | fuzzy | 4/247 | 78/250 | -19125.7 | -162.6 | -1430000.0 | -364.0 | 3760.5 | 90 |
| UCR | rigido | 24/247 | 187/250 | -1381.4 | -55.2 | -4940000.0 | -350.0 | 283 | 34 |

"Informativas" = séries em que o melhor método da forma tem score > 0.
Em qualquer forma: NAB 21 → 24/24, NAB extra 21 → 26/28, UCR 26/247 →
191/250. Vencedores efetivos no UCR (rígido): nulo 63, mahalanobis 46,
autoencoder 35, pca 27, cusum 15, grubbs 9, isolation_forest 9, ...; no
adaptativo e no fuzzy o `cusum` é o vencedor mais frequente (34 e 48).
Lembrete: o refratário limita os alarmes a ≈ 100 por série com 0,01, o que
limita por construção o pior score (mínimo ≈ −370).

## Separação ajuste/teste

O relatório do TCC-I (`relatorio_anexoII.tex`, seção "Hiperparâmetros,
limiares e análise estatística") promete "separação estrita entre ajuste e
teste, sem uso de dados futuros nem dos rótulos de teste para calibrar
limiares". Até 19/08 isso não valia para ~10 métodos, que ajustavam o
modelo e calculavam o limiar (quantil de `contamination`) sobre a **série
inteira sob avaliação**, inclusive pontos "futuros" em relação a cada ponto
testado.

A fórmula do segmento de ajuste vive num módulo-folha,
`src/particao_ajuste.py` (só `numpy`): `comprimento_ajuste`,
`decidir_por_quantil_no_ajuste` (limiar por quantil só no ajuste + máscara)
e `validar_segmento_ajuste`. `anomaly_methods.py` reexporta com os aliases
privados históricos; `thresholding.py` importa direto (sem criar ciclo, sem
arrastar `scikit-learn` para um módulo que só transforma escore em decisão).

**Como ficou** (`src/anomaly_methods.py` + `src/particao_ajuste.py`):

- Cada método afetado ganhou o parâmetro **keyword-only**
  `train_fraction: float = 0.15`. O segmento inicial de AJUSTE tem
  `n_ajuste = min(floor(train_fraction · n), train_fraction · 5000)` — a
  **mesma fórmula** de `Sweeper._getProbationaryLength`
  (`src/vendor/nab_sweeper.py`). Com o default 0.15, esse segmento coincide
  com o período de "probation" que `src/nab_score.py` já ignora na
  pontuação: **nenhum ponto usado para calibrar entra na métrica alvo**.
- Modelo/estatística **e** limiar de escore são estimados só em
  `valores[:n_ajuste]`; os pontos de `[n_ajuste:]` são puro teste. Para os
  métodos de janela (`pca`, `mahalanobis`, `autoencoder`) o `fit` usa só as
  janelas cujo índice-alvo cai no ajuste — a representação de janela já era
  causal.
- A coluna `anomalia_*` sai sempre como `False` no segmento de ajuste
  (mesma convenção do *warm-up* de janela); a coluna `score_*` continua
  completa (necessária para `src/thresholding.py` e inspeção).
- `detect_lof`, `detect_one_class_svm` e `detect_isolation_forest` deixaram
  de usar o `predict`/`fit_predict` in-sample do próprio estimador e passaram
  a decidir pelo quantil de `contamination` sobre os escores de ajuste
  (LOF agora roda em modo `novelty=True`) — as decisões mudam em relação à
  versão anterior.

**15 métodos** recebem a divisão: `knn`, `kmeans`, `cblof`, `lof`,
`one_class_svm`, `isolation_forest`, `gmm`, `iqr`, `histogram`, `kde`,
`regressao`, `arima`, `mahalanobis`, `pca`, `autoencoder`.

**4 métodos ficam de fora, documentado**: `zscore`, `cusum` e `grubbs` usam
um corte teórico fixo (z; h = k·σ; valor crítico de Grubbs), não um quantil
calibrado na distribuição da série sob teste — são testes estatísticos
clássicos de amostra completa por definição, não por conveniência.
`rolling_statistics` já é estritamente causal (`shift(1).rolling`).

**Observação para a análise dos resultados**: com calibração estritamente
causal, métodos de estatística/tendência global (ex.: `regressao`) tendem a
marcar muitos pontos em séries com deriva forte — o limiar vem de um
retrato dos primeiros 15%. É o comportamento esperado, e a mitigação
prevista é o `limiar_adaptativo` de `src/thresholding.py` (janela causal
que se re-adapta) na comparação das 3 formas de limiarização.

**Fechado na Fase B.2** (02/09/2026): `limiar_rigido` e
`grau_pertinencia_fuzzy` de `src/thresholding.py` aceitam `n_ajuste` (com o
default `None` = comportamento global histórico) e calibram o corte só no
segmento de ajuste. `limiar_rigido` recalibrado reproduz `anomalia_<metodo>`
por construção — verificado sobre as 24 séries (`resumo_limiarizacao.json`,
0 divergências reais) e em `tests/test_consistencia_limiarizacao.py`.

## Autoencoder e formas de limiarização

A tabela "Métodos candidatos" de `relatorio_anexoII.tex` promete dois itens
além dos 18 métodos originais do TCC-I, ambos agora implementados:

1. **Autoencoder** (`detect_autoencoder` em `src/anomaly_methods.py`) — 19º
   método, na mesma família de erro de reconstrução do PCA. Usa a mesma
   representação de janela deslizante de `detect_pca`
   (`[x_t, ..., x_{t-w+1}]`), mas reconstrói a janela com um autoencoder raso
   (`sklearn.neural_network.MLPRegressor`, uma única camada oculta como
   gargalo, treinado X→X) em vez de uma projeção linear — deliberadamente
   sem framework de deep learning, para respeitar o escopo "sem deep
   learning pesado" do TCC. O score é o erro quadrático médio de
   reconstrução (nas variáveis padronizadas); a decisão usa o mesmo
   limiar por quantil de `contamination` dos demais métodos.

   ```python
   from src.anomaly_methods import detect_autoencoder

   resultado = detect_autoencoder(serie, "value", window_size=24, contamination=0.05)
   # -> colunas score_autoencoder, anomalia_autoencoder
   ```

2. **As três formas de limiarização** (`src/thresholding.py`) — o relatório
   é explícito: a lógica *fuzzy* "não é um detector independente, mas um
   mecanismo de decisão aplicado aos escores"; por isso `thresholding.py` é
   genérico, aplicável ao `score_*` de qualquer um dos 19 métodos, em vez de
   duplicar lógica de limiarização método a método:
   - `limiar_rigido`: quantil do escore, fixo para toda a série (a mesma
     lógica de `contamination` já embutida em cada `detect_*`). Com
     `n_ajuste`, calibra só no segmento de ajuste e delega a
     `particao_ajuste.decidir_por_quantil_no_ajuste`.
   - `limiar_adaptativo`: mediana + k·MAD em janela móvel **causal**
     (usa só escores estritamente anteriores ao ponto avaliado, via
     `shift(1)` antes do `rolling`), para se adaptar a mudanças de
     nível/dispersão do escore ao longo do tempo.
   - `limiar_fuzzy`: grau de pertinência trapezoidal/linear entre dois
     percentis do escore (zona de incerteza, sem corte abrupto),
     defuzzificado por um corte no grau de pertinência. Com `n_ajuste`, os
     percentis vêm só do segmento de ajuste.

   Nenhuma das três usa os rótulos verdadeiros para calibrar o limiar —
   mesma restrição de separação ajuste/teste que vale para os 19 métodos.
   Na Etapa 1 (`pontuar_limiarizacao.py`) o fuzzy roda com
   `n_ajuste = comprimento_ajuste(n, 0.15)`; `pca`/`mahalanobis`/`autoencoder`
   recebem ainda a máscara de warm-up de janela.

   ```python
   from src.thresholding import aplicar_formas_limiarizacao

   # aplica as 3 formas a todas as colunas score_* do dataframe de uma vez
   comparado = aplicar_formas_limiarizacao(
       resultado, contaminacao=0.05, train_fraction=0.15
   )
   # -> anomalia_autoencoder_rigido, anomalia_autoencoder_adaptativo, anomalia_autoencoder_fuzzy, ...
   # train_fraction=None (default) mantém a calibração global histórica.
   ```

Ambos validados nas 24 séries processadas (`data/processed/*.csv`),
incluindo a maior (~22,7 mil pontos): tempo de execução da ordem de
segundos por série, sem gargalo para a Etapa 1.

## Recomendador por similaridade (Fase D)

O "agente" recomenda, para uma série nova, as `n` melhores opções
(método + forma de limiarização; 6 por padrão, expansível até os 19)
**sem executar nenhum detector**: extrai o *perfil* da série e combina os
rankings das séries mais parecidas de uma *base de conhecimento* de séries
já executadas (meta-aprendizado baseado em instâncias; Brazdil, Soares &
Costa, 2003). A base cresce sem retreino (`RecomendadorSimilaridade.adicionar`).

- **Perfil** (`src/feature_extraction.extrair_perfil`, 16 medidas): sem
  rótulo nenhum e invariante a escala (série z-normalizada), para comparar
  séries de bases diferentes: tamanho, ACF (lags 1 e 10, e das diferenças),
  aspereza, assimetria, curtose, fração de atípicos robustos, valores
  únicos, moda, R² de tendência linear, mudança de nível, entropia e pico
  espectral, variabilidade do desvio local, estatística ADF. ~0.06 s numa
  série de 80 mil pontos.
- **Base de conhecimento** (`construir_base_conhecimento.py` →
  `data/base_conhecimento/`): perfil + score das 57 opções (19 métodos × 3
  formas) de 299 séries — NAB 24 + **28 séries extras do NAB**
  (`data/nab_selecao_extra.csv`, as elegíveis fora da amostra, rodadas com a
  mesma configuração da Etapa 1 em `results/etapa1_nab_extra/`) + UCR 247.
- **Recomendação** (`src/recomendador.py`): rank de cada opção *dentro* de
  cada série (comparável entre bases de escala diferente); rank esperado =
  média dos k vizinhos mais próximos (distância euclidiana sobre o perfil
  com escala robusta mediana/IQR); um método por posição, na forma de menor
  rank esperado. Cada linha traz rank esperado, fração de vizinhos em que a
  opção ficou a até 5 pontos do melhor, score mediano e tempo mediano nos
  vizinhos, e os vizinhos que a sustentam.

```bash
python construir_base_conhecimento.py              # perfis + desempenho -> data/base_conhecimento/
python validar_recomendador.py --base todas        # validação aninhada por grupo (~6 min) -> results/recomendador/base_todas/
python validar_recomendador.py --base informativas # variante: só séries com algum score > 0 como vizinhas
python validar_recomendador.py --base todas --agrupamento familia  # sensibilidade (grupos maiores)
python validar_recomendador.py --base todas --agrupamento serie    # diagnóstico: o LOSO antigo
python recomendar.py caminho/serie.csv --n 6       # recomendação para uma série nova (--n 0 = os 19)
python -m pytest tests/test_recomendador.py
```

**Validação** (`validar_recomendador.py`): **leave-one-group-out**
*aninhado* (desde 08/10/2026; antes era leave-one-series-out). Grupos de
`src/grupos_series.py`: no UCR, as variantes DISTORTED/NOISE/original da
mesma série-base (250 séries → 100 grupos); no NAB, séries da mesma
entidade (52 → 46). O grupo inteiro da série avaliada sai do treino, e o
laço interno escolhe k ∈ {1,3,5,7,10,15,20,30} e peso
(uniforme/distância) só com as séries de treino. Baselines refeitos em cada
fold: ranking global, vencedor mais frequente, pool estático da Fase C
(`selecionar_finalistas.py` refeito no treino), classificador
HistGradientBoosting sobre o mesmo perfil, aleatório. Métricas: regret@k
(score truncado em [−100, 100]), acerto@k (melhor real a até 5 pontos entre
as k primeiras), Spearman da ordem dos 19; Wilcoxon pareado. Saída em
`results/recomendador/base_<base>/`: `por_serie.csv`, `resumo.csv`,
`testes_wilcoxon.csv` (1 par por série), `testes_wilcoxon_por_grupo.csv`
(1 par por grupo, o teste correto), `config_por_fold.csv`,
`config_final.json`, `figuras/curvas_regret_acerto.png`.

**Resultado obtido (08/10/2026, base = todas, 302 séries / 146 grupos;
pontuação por alarmes):**

| validação | abordagem | regret@1 | regret@6 | acerto@6 | Spearman |
|---|---|---|---|---|---|
| **grupo `base`** | recomendador | **38.3** | **9.4** | 71.5% | **0.61** |
| | baselines (melhor–pior) | 48.6–50.3 | 10.3–13.2 | 68.5–72.8% | 0.49–0.36 |
| grupo `familia` (sensibilidade) | recomendador | 55.9 | 15.1 | 62.9% | 0.45 |
| | baselines (melhor–pior) | 49.1–66.3 | 10.3–16.0 | 61.9–72.8% | 0.49–0.31 |
| `serie` (LOSO antigo, diagnóstico) | recomendador | 34.4 | 7.4 | 76% | 0.65 |

Wilcoxon com 1 par por grupo (146): o recomendador supera **todos** os
baselines em regret@1 (p ≤ 0.025) e em Spearman (p < 1e-4); em regret@6
empata (p ≥ 0.18), e no acerto@6 o pool da Fase C (72.8%) fica ligeiramente acima. **Mas, quando a família inteira de sinais sai do
treino (`familia`, 74 grupos), ele perde a vantagem**: fica pior que o
ranking global, o vencedor frequente e o pool da Fase C em regret@1
(p ≤ 0.006) e empata em Spearman (exceto contra o classificador HGB, que ainda supera). Ou seja, o recomendador funciona quando
existe na base algum sinal parecido com a série nova, não para tipos de
sinal inéditos. O LOSO antigo inflava levemente os resultados (Spearman
0.65 contra 0.61). Os regrets não são comparáveis com os de 30/09, porque
a pontuação mudou. Detalhes em `docs/registro_fases_cd_2026-10-08.md`.

*Resultado anterior* (30/09/2026, base = todas, 299 séries; k=7, uniforme; LOSO, pontuação por ponto):

| recorte | abordagem | regret@1 | regret@6 | acerto@6 | Spearman |
|---|---|---|---|---|---|
| todas (299) | recomendador | 10.8 | 3.8 | 86% | **0.70** |
| | ranking global | 9.7 | 6.2 | 74% | 0.44 |
| | pool Fase C | 9.7 | 3.6 | 89% | 0.40 |
| | classificador HGB | 15.0 | 3.4 | 90% | 0.31 |
| | aleatório | 78.5 | 50.4 | 25% | 0.00 |
| informativas (68) | recomendador | 39.0 | 15.2 | 69% | **0.53** |
| | ranking global | 35.5 | 20.8 | 59% | 0.38 |
| | pool Fase C | 35.5 | 14.7 | 68% | 0.30 |
| | classificador HGB | 52.0 | 12.1 | 74% | 0.27 |

Leitura: o recomendador dá a **melhor ordem completa** dos 19 (Spearman
maior que todos os baselines, Wilcoxon p ≤ 2e-4 em todos os recortes), mas
no regret do top-1/top-6 **empata** com os baselines fortes (nenhuma
diferença significativa a favor), e todos superam o aleatório (p < 1e-6).

**Limitação (resolvida em 07-08/10/2026 com a pontuação por alarmes; agora
241/302 informativas):** só 68 das 299 séries eram *informativas* (alguma
opção com score > 0). No UCR, 221 de 247 séries não têm método melhor que
"não detectar nada" — o "vencedor" ali é o método que ficou em silêncio
(`contamination=0.01` com uma única anomalia por série). Vizinhos do UCR
puxam a recomendação para métodos "silenciosos". Ver diário de 30/09/2026.

## Interface gráfica do recomendador (gm)

```bash
python app_recomendador.py        # abre http://127.0.0.1:8765 no navegador
python app_recomendador.py --porta 9000 --sem-navegador
```

Página local, minimalista, com tema claro e escuro automático e a marca gm.
Só usa a biblioteca padrão do Python (`http.server`) e HTML/CSS/JS próprios
em `interface/`: nada a instalar além do `requirements.txt`, nada carregado
da internet (funciona offline na defesa) e escuta só em `127.0.0.1`.

Fluxo:
1. **Entrada:** arrastar um CSV (o navegador lê o arquivo e escolhe a coluna
   `value` ou a primeira numérica; havendo várias, aparece um seletor) ou
   escolher um exemplo da base (NAB, NAB extra e, se `data/processed_ucr/`
   existir, UCR). Valores não numéricos são descartados; a série é
   **recusada se tiver menos de 50 pontos** (`MIN_PONTOS` em
   `src/servico_recomendacao.py`) ou se for constante. 50 é só o piso
   técnico (com 15% de ajuste sobram 7 pontos para calibrar; medidas como
   `acf10` ficam instáveis). Na prática, abaixo de ~1.000 pontos a série já
   fica longe da base (a menor série da base tem 1.126 pontos; `log10_n`
   faz parte do perfil) e tende a cair no ranking global.
2. **Recomendação:** perfil da série → as 15 séries mais parecidas da base →
   os 19 métodos ordenados. Por método: forma de limiarização, % dos
   vizinhos em que ele ficou a até 5 pontos do melhor ("quase ótimo") e
   NAB Score mediano nos vizinhos. A lista de vizinhos usados fica num
   painel recolhível.
3. **Detecção:** clicar num método roda só aquele método, naquela forma,
   com as mesmas regras da Etapa 1 e o mesmo pós-processamento em alarmes;
   o gráfico mostra os alarmes e o segmento de ajuste
   (`comprimento_ajuste(n, 0.15)`, já que uma série nova não tem corte
   treino/teste).
4. **Série que já está na base:** com peso por distância, a própria série
   (d = 0) dominaria a recomendação. A interface avisa e oferece **excluir
   a série e as variantes dela** (`src/grupos_series.py`), como na
   validação.
5. **Recurso ao ranking global** (adicionado em 09/12/2026): se a distância
   da série ao vizinho mais próximo (perfil padronizado, a mesma do kNN)
   passar de **τ**, a lista mostrada é o **ranking global** (rank médio de
   todas as séries da base, peso igual, sem o grupo excluído) em vez da
   recomendação por vizinhos. A interface mostra o selo laranja "ranking
   global em uso", a distância e τ, e oferece a chave "ver recomendação por
   vizinhos mesmo assim" (só inspeção; o padrão é a regra). É a regra da
   monografia (seção "Recurso ao ranking global"), avaliada por fold em
   `analises_extras.py fallback`.
6. **Mapa de distâncias** (botão "mapa" no canto da caixa de métodos):
   grafo radial centrado na série. Raio = distância real a cada série da
   base (escala log; exata), ângulo = direção da diferença projetada nas 2
   componentes principais da base (aproximado, só agrupa parecidas), anel
   de τ, arestas da série aos k vizinhos e de cada vizinho ao vizinho mais
   parecido. Os dados vêm em `mapa` na resposta de `/api/recomendar`.

### Como τ é definido

τ é **fixo** para todas as execuções da interface: lido de
`results/recomendador/base_todas/recurso_global.json`, que é gerado uma vez
por `python calibrar_recurso_global.py`. O script aplica sobre a base
inteira (302 séries, grupos `base`) a mesma regra do laço interno de
`analises_extras.py`: para cada série, distância ao vizinho mais próximo
fora do próprio grupo; para cada q em {nunca, 0,50, 0,75, 0,90, 0,95},
τ = quantil q dessas distâncias; escolhe-se o q de menor regret@1 médio
(desempate regret@6), com k = 15 e peso por distância de
`config_final.json` e o ranking global de cada série calculado sem o seu
grupo. É o análogo, para τ, do que `config_final` faz para (k, peso).
Resultado (09/12/2026): **q = 0,50, τ = 0,3725** (regret@1 36,95 contra
38,46 sem recurso; 50% das séries da base cairiam no ranking global).
Conferência: com q = nunca, o regret@1 (38,458) bate com
`regret_medio_top1_loso` de `config_final.json`. Na validação da
monografia τ não é fixo: é escolhido dentro de cada fold (q = 0,50 em
214 de 302 folds no nível `base`). Só muda se a base mudar e o script for
rodado de novo; sem o JSON, a interface nunca recorre.

Consequência prática: τ é pequeno porque a base é dominada por famílias do
UCR com séries quase iguais entre si (mediana da distância no UCR 0,23;
no NAB 6,7). **Todas as 52 séries do NAB** ficam acima de τ quando o grupo
delas sai da base, e séries de fora (ex.: Nile, DAX) também. Grande parte
da distância nas séries com tendência vem de `r2_tendencia_linear`, cuja
escala robusta (IQR) é minúscula porque quase toda a base tem R² ≈ 0.

Visual: animações curtas e discretas (linha que se desenha, alarmes que
surgem em sequência, lista em cascata, destaque que desliza), desligadas
quando o sistema pede "reduzir movimento"; layout próprio para celular.
**Modo apresentação** (botão "Apresentar" ou tecla P; Esc sai): gráfico e
lista maiores; as setas ↑/↓ trocam de método e rodam na hora.

Link direto, útil para demonstrar (acrescente `&apresentar=1` para abrir no modo apresentação e `&mapa=1` para abrir o mapa):
`http://127.0.0.1:8765/?exemplo=realTweets__Twitter_volume_KO&excluir=1&metodo=mahalanobis&forma=rigido`.

Código: `src/servico_recomendacao.py` (lógica, testável),
`app_recomendador.py` (servidor), `interface/` (página),
`calibrar_recurso_global.py` (τ); testes em
`tests/test_servico_recomendacao.py`. Capturas em `docs/interface/`
(anteriores ao recurso e ao mapa).

**Lançador no Windows:** `lancador/AbrirTCC.cs` e `lancador/PararTCC.cs`,
compilados por `lancador\compilar.bat` (csc do .NET Framework, já vem no
Windows) em `AbrirTCC.exe`/`PararTCC.exe` na pasta `TCC/`, três níveis
acima. `AbrirTCC.exe` sobe `app_recomendador.py --sem-navegador` com o
Python do `.venv` sem janela (se a porta 8765 ainda não estiver aberta),
espera até 60 s e abre o navegador; `PararTCC.exe` encerra o servidor. O
caminho do projeto está fixo no `.cs`: se a pasta mudar, editar e
recompilar. Usa `python.exe` oculto, não `pythonw.exe`: sem stderr o
`http.server` falha ao registrar as requisições.

## Meta-aprendiz

> **Atualizado em 08/10/2026:** `taxa_anomalia_rotulada` (vazamento) foi
> removida, a validação passou a ser leave-one-group-out e só séries
> informativas entram. Resultado novo em `results/meta_aprendiz/RESULTADOS.md`:
> acurácia de **33.2% (rígido), 40.8% (adaptativo), 45.5% (fuzzy)**, contra
> 23.2%, 30.0% e **53.5%** da classe majoritária: modesto no rígido e no
> adaptativo, e pior que a maioria no fuzzy. Os números de 69–79% abaixo
> são da versão antiga, inflada.


`treinar_meta_aprendiz.py` treina e valida o recomendador de método —
o objetivo central do projeto (ver "Objetivo do projeto" no topo deste
arquivo): dado o vetor de características de uma série (`meta_features.csv`),
prever qual dos 19 métodos tende a vencer.

- **Dados**: combina `data/processed/meta_features.csv` (NAB, 24 séries)
  e `data/processed_ucr/meta_features_ucr.csv` (UCR, 247 séries válidas)
  = 271 séries, com uma coluna `origem_ucr` (0/1). `forca_tendencia`/
  `forca_sazonalidade` são `NaN` em toda linha do UCR (sem taxa de
  amostragem real) — usadas como estão (`HistGradientBoostingClassifier`
  aceita `NaN` nativamente), sem imputar nem descartar. Decisão registrada:
  "pipeline generalista", em vez de tratamento por origem.
- **Um modelo por forma de limiarização** (rígido/adaptativo/fuzzy) — a
  Fase C já mostrou que o vencedor muda bastante entre as 3. Sem pré-filtro
  de finalistas: todos os 19 métodos são classes possíveis (decisão
  registrada: deixar o LOSO mostrar quais nunca são previstos, em vez de
  um corte a priori no rank médio da Fase C).
- **Validação por leave-one-series-out** (271 treinos por forma) — a
  métrica realista pra "qual método recomendar numa série nova".

```bash
python treinar_meta_aprendiz.py
```

Saída em `results/meta_aprendiz/<forma>/`: `relatorio_classificacao.json`
(precision/recall/f1 por método), `matriz_confusao.csv`,
`importancia_features.csv` (permutation importance) e `resumo.json`
(acurácia LOSO, métodos nunca previstos). Resumo interpretado em
`results/meta_aprendiz/RESULTADOS.md`.

**Resultado obtido**: acurácia LOSO de 69.4% (rígido), 73.1% (adaptativo)
e 78.6% (fuzzy) — bem acima do acaso (~6-8% com 12-17 classes possíveis).
`acf1`, `ruido_desvio_padrao` e `adf_estatistica` dominam a importância
das características nas 3 formas; `origem_ucr` tem importância **zero**
nas 3 — evidência de que o modelo generaliza entre NAB e UCR a partir das
características da série, não de um atalho ligado à base de origem.

## Testes automatizados

```bash
python -m pip install -r requirements-dev.txt
python -m pytest
python -m pytest --cov=src --cov=main --cov=run_real_experiment
```

Os testes usam dados temporários pequenos; os arquivos reais do NAB não são
necessários para validar o código, apenas para produzir resultados
experimentais válidos para o TCC.

## Relação com o TCC

Este repositório é a base experimental do trabalho: padroniza a execução dos
métodos de detecção, registra scores e decisões, gera a tabela
série×método×score (NAB + UCR, 271 séries no total) cruzada com
`meta_features.csv`/`meta_features_ucr.csv`, e treina o meta-learner
(`treinar_meta_aprendiz.py`) que recomenda o melhor método por
característica — objetivo central do projeto, concluído. Escopo: séries
univariadas, anomalias pontuais/contextuais, sem deep learning pesado,
baseado nos benchmarks públicos NAB e UCR Time Series Anomaly Archive.
