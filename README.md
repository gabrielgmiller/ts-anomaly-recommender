<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/header-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/header-light.svg">
  <img alt="ts-anomaly-recommender: which anomaly detector should you run on this time series?" src="docs/assets/header-light.svg" width="100%">
</picture>

<p align="center">
  <a href="#in-30-seconds">in 30 seconds</a> ·
  <a href="#how-it-works">how it works</a> ·
  <a href="#install-and-use">install and use</a> ·
  <a href="#results">results</a> ·
  <a href="#reproduce">reproduce</a> ·
  <a href="#cite">cite</a>
</p>

> **Em português.** Este é o código do Trabalho de Conclusão de Curso de Gabriel Miller (Engenharia de Computação, UFOP, 2026). Dada uma série temporal nova, o recomendador ordena 19 detectores de anomalias a partir de 16 medidas estatísticas da série, sem usar rótulos. Para instalar e abrir a interface, veja [install and use](#install-and-use); os resultados da monografia correspondem à tag [`resultados-v1`](../../tree/resultados-v1).

## in 30 seconds

**The problem.** No anomaly detector wins on every time series. The right one depends on the series, and on a new, unlabeled series you can't even run them all and pick the best: there are no labels to tell you which one was right.

**The idea.** Describe the series with 16 label-free statistical measures (autocorrelation, spectral entropy, trend, distribution shape and others). Look up the 15 most similar series in a knowledge base of 302 labeled series, where every detector has already been scored. Rank the detectors by how they did there.

**What you get.** A ranked list of 19 detectors, each with the thresholding scheme to use and the evidence behind it, in a fraction of a second, without running a single detector. Under group-wise validation, the first recommendation is about 10 NAB Score points better than any fixed strategy. When the series looks like nothing in the knowledge base, the recommender says so and falls back to the global ranking.

<p align="center">
  <img src="docs/assets/interface.png" alt="The local interface: a Twitter volume series with its alarms on the left and the ranked detectors on the right" width="100%">
  <br><sub>The local interface, offline: the series and the alarms of the chosen detector on the left, the ranked detectors on the right.</sub>
</p>

## how it works

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/pipeline-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/pipeline-light.svg">
  <img alt="Pipeline: offline, 302 labeled series are run through every detector and thresholding scheme, scored and ranked into a knowledge base. For a new series, a label-free profile finds the 15 nearest series, whose ranks are combined into the recommended list; if nothing is close enough, the global ranking is used." src="docs/assets/pipeline-light.svg" width="100%">
</picture>

The approach is instance-based meta-learning: instead of training a model to predict the best detector, the recommender remembers how every detector did on past series and asks *which past series look like this one?* Each term in the diagram, in one line:

| term | what it means here |
|---|---|
| **detector** | An algorithm that gives every point of the series an anomaly score. There are 19, from simple statistics (Z-Score, CUSUM) to models (ARIMA, Isolation Forest, autoencoder). Each one is fitted only on the first part of the series, never on what it is scoring. |
| **thresholding scheme** | How scores become alarms: **rigid** (one fixed cut), **adaptive** (a moving median + *k*·MAD cut that follows changes in level and spread) or **fuzzy** (a degree of membership instead of a hard yes/no). A detector plus a scheme is an *option*: 19 × 3 = 57. |
| **NAB Score** | The metric of the [Numenta Anomaly Benchmark](https://github.com/numenta/NAB): rewards an alarm that fires early inside a labeled anomaly window and charges for false alarms and missed windows. Normalized so that 0 is a detector that never fires and 100 is a perfect one. |
| **profile** | 16 measures computed on the z-normalized series, so scale and units don't matter, and without labels: length, memory (autocorrelation at lags 1 and 10, roughness), distribution shape (skewness, kurtosis, outlier fraction, repeated values), trend and level changes, stationarity (ADF statistic) and frequency content (spectral entropy and peak). |
| **knowledge base** | For each of the 302 series: its profile and the rank of each of the 57 options on it, ranked *within* the series so that NAB and UCR scores are comparable. It grows without retraining: a new labeled series is just one more row. |
| **nearest series** | The 15 series whose standardized profiles are closest (Euclidean distance). Closer series count more (weight ∝ 1/distance). |
| **ranked detectors** | Each option's expected rank is the weighted mean of its rank among those 15 neighbours; each detector is listed once, with its best scheme. The interface also shows how often each detector was near-optimal (within 5 points of the best) among the neighbours. |
| **global ranking** | When the new series is far from every series in the base (distance above a fixed τ = 0.37), local evidence is weak, so the recommender says so and shows the mean rank over the whole base instead. |

## install and use

You need **Python 3.10 or newer** and **git**. Everything runs on your machine, offline: the interface is a local page served by Python's standard library, and nothing is sent anywhere. The repository is about 0.5 GB, mostly the processed benchmark series that make up the knowledge base.

**1. Get the code and create an environment**

*macOS / Linux*

```bash
git clone https://github.com/gabrielgmiller/ts-anomaly-recommender
cd ts-anomaly-recommender
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

*Windows (PowerShell)*

```powershell
git clone https://github.com/gabrielgmiller/ts-anomaly-recommender
cd ts-anomaly-recommender
py -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

<sub>On Windows, if PowerShell refuses to run the activation script, run <code>Set-ExecutionPolicy -Scope CurrentUser RemoteSigned</code> once.</sub>

**2. Open the interface**

```bash
python app_recomendador.py
```

Your browser opens at `http://127.0.0.1:8765`. To use another port or open the browser yourself: `python app_recomendador.py --porta 9000 --sem-navegador`. Stop it with `Ctrl+C`.

**3. Get a recommendation**

1. **Send a series**: click *enviar CSV* or drop the file on the page. Or pick one of the benchmark series under *exemplo da base*.
2. **Read the list**: the 19 detectors in recommended order. For each one: the thresholding scheme to use, its expected rank, and how often it was near-optimal on the similar series. *mapa* shows where your series sits among its neighbours.
3. **Run a detector**: click any row. Only that detector runs, and the chart marks its alarms. The grey band at the start is the fitting window, where no alarms are raised.

If the page shows ***ranking global em uso***, your series is far from everything in the knowledge base, and the list is the global ranking rather than a local recommendation. The switch below it shows the neighbour-based list anyway, for comparison.

**What a CSV should look like**

One numeric column is enough. If there are several, the page uses `value`, or else the first numeric column, and lets you choose. Timestamps and non-numeric columns are ignored.

```csv
timestamp,value
2024-03-01 00:00,21.4
2024-03-01 00:05,21.9
2024-03-01 00:10,22.3
```

A series needs **at least 50 points** and cannot be constant. In practice, recommendations are more reliable above about 1,000 points: the shortest series in the knowledge base has 1,126, and length is part of the profile.

**Prefer the terminal?**

```bash
python recomendar.py my_series.csv --n 6          # top 6 options; --n 0 lists all 57
python recomendar.py my_series.csv --coluna sensor_2
```

The terminal version does not exclude a series that is already in the knowledge base, so use it on series from outside the base (the interface handles that case for you).

## results

Evaluated on 302 series (52 from [NAB](https://github.com/numenta/NAB), 250 from the [UCR Anomaly Archive](https://www.cs.ucr.edu/~eamonn/time_series_data_2018/)) with **group-wise nested validation**: a series and all its variants (the same signal with noise, distortion, or from the same source) leave the knowledge base together, and every setting (number of neighbours, weighting) is chosen using training series only. Without that, a series would find its own copy as nearest neighbour and the numbers would look much better than they are.

Three ways to read a recommendation:

- **regret@k**: how many NAB Score points you lose by trying only the first *k* options instead of the best one for that series. Lower is better; 0 means the best was among the first *k*.
- **hit@k**: how often the best option (within 5 points) is among the first *k*.
- **Spearman**: agreement between the recommended order of the 19 detectors and their true order on the series (1 = identical, 0 = unrelated).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/regret-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/regret-light.svg">
  <img alt="Mean regret at k, k from 1 to 12: the recommender starts at 38.3 against 48.6 to 50.3 for the baselines and stays lowest as k grows." src="docs/assets/regret-light.svg" width="100%">
</picture>

| approach | regret@1 ↓ | regret@6 ↓ | hit@1 ↑ | hit@6 ↑ | Spearman ↑ |
|---|---:|---:|---:|---:|---:|
| **recommender (this work)** | **38.3** | **9.4** | **33.1%** | 71.5% | **0.61** |
| classifier on the same profile (gradient boosting) | 48.6 | 13.2 | 27.2% | 68.5% | 0.36 |
| fixed pool of 6 finalists | 49.1 | 10.3 | 24.8% | **72.8%** | 0.49 |
| most frequent winner | 49.1 | 13.2 | 24.8% | 68.9% | 0.38 |
| global ranking | 50.3 | 13.0 | 24.8% | 67.9% | 0.46 |
| random order | 101.9 | 53.9 | 3.8% | 19.8% | 0.00 |

<sub>Means over 302 series. Significance with a paired Wilcoxon test using one pair per group (146 groups), so that variants of one signal don't count as independent evidence.</sub>

**What holds up.** The recommender beats every baseline at regret@1 (p ≤ 0.025) and gives the best full order of the 19 detectors (Spearman, p < 10⁻⁴).

**Where it doesn't, stated plainly:**

- **Top 6, it's a tie.** At regret@6 the differences are not significant (p ≥ 0.18), and the fixed pool of finalists has a slightly higher hit@6.
- **The first pick is right one time in three.** hit@1 is 33%. Treat the output as an ordered shortlist, not a single answer.
- **NAB on its own.** On the 52 NAB series, the global ranking does better at regret@1 (31.8 against 37.4).
- **New kinds of signal.** When a whole family of signals leaves the base, not just one series and its variants, the advantage disappears: regret@1 rises to 55.9, worse than the global ranking. The recommender works when *something similar* is already in the knowledge base, which is exactly what the global-ranking fallback is for.

**Known limitation.** Three detectors (Z-Score, Grubbs, CUSUM) estimate their mean and standard deviation on the whole series instead of on the fitting window only, which may favour them. This is declared in the thesis and kept as is: the numbers here are those of the defended version, tag [`resultados-v1`](../../tree/resultados-v1).

## reproduce

The repository ships the detections and scores behind the thesis, so most of the pipeline reruns in minutes without touching the raw benchmarks. All commands run from the repository root with the environment active.

**Check the installation**

```bash
pip install -r requirements-dev.txt
python prepare_ucr_dataset.py     # builds data/processed_ucr/ from the UCR series in data/ (not versioned)
pytest                            # 247 tests
```

**From the saved detections to the thesis numbers** (about 10 minutes)

```bash
python construir_base_conhecimento.py           # profiles + scores -> knowledge base
python validar_recomendador.py --base todas     # nested group-wise validation (results above)
python validar_recomendador.py --base todas --agrupamento familia   # unseen signal families
python treinar_meta_aprendiz.py                 # classifier used as contrast
python calibrar_recurso_global.py               # τ for the global-ranking fallback
python analises_extras.py                       # ablation, fallback, multiple-comparison corrections
```

Outputs go to `results/recomendador/`, `results/meta_aprendiz/` and `results/analises_extras/`.

**From scratch** (hours; needs the [NAB repository](https://github.com/numenta/NAB) cloned next to this one)

```bash
python run_etapa1.py --nab-source ../NAB          # 19 detectors × NAB series
python run_etapa1_ucr.py                          # 19 detectors × 250 UCR series (resumable)
python comparar_metodos.py                        # Friedman + Nemenyi, per group
python selecionar_finalistas.py                   # fixed pool of finalists
```

<sub>Detections of a few detectors (LOF, One-Class SVM, ARIMA) are not bit-for-bit identical across library versions. Rescoring the saved detections (<code>repontuar_etapa1_nab.py</code>) reproduces the thesis numbers exactly; rerunning the detectors reproduces them closely.</sub>

## repository layout

```
├── app_recomendador.py        local interface (standard library only)
├── recomendar.py              recommendation from the terminal
├── src/                       detectors, thresholding, scoring, profile, recommender
├── interface/                 HTML, CSS and JS of the interface
├── data/                      processed NAB and UCR series, labels, knowledge base
├── results/                   detections, scores, statistical tests, figures (tag resultados-v1)
├── tests/                     pytest suite
├── docs/                      full research log (diario.md) and figures
└── *.py                       one script per pipeline step (see reproduce)
```

The complete research log, with every decision, dead end and intermediate result in Portuguese, is in [`docs/diario.md`](docs/diario.md).

## cite

If this work is useful to you, please cite the thesis. GitHub's **Cite this repository** button gives the same reference in APA and BibTeX.

```bibtex
@misc{godoi2026recommender,
  author       = {Godoi, Gabriel Abreu Miller},
  title        = {Seleção automática de métodos de detecção de anomalias em séries temporais
                  por meta-aprendizado baseado em características estatísticas},
  howpublished = {Trabalho de Conclusão de Curso (Engenharia de Computação),
                  Universidade Federal de Ouro Preto},
  year         = {2026},
  url          = {https://github.com/gabrielgmiller/ts-anomaly-recommender}
}
```

Code under the [MIT License](LICENSE). The NAB and UCR series keep their original licenses.

<p align="center"><sub><b>gm<span>.</span></b> · AI, made clear · <a href="https://github.com/gabrielgmiller">github.com/gabrielgmiller</a></sub></p>
