"""Consistência entre `thresholding.limiar_rigido` (recalibrado no segmento
de ajuste) e a decisão `anomalia_<metodo>` já embutida em cada `detect_*`.

Depois da Fase B.2, `limiar_rigido(score, ..., n_ajuste=..., valido=...)`
delega a `particao_ajuste.decidir_por_quantil_no_ajuste` — exatamente a
função que cada `detect_*` usa internamente (via o alias
`_decidir_com_segmento_ajuste`). Logo a igualdade abaixo é **por
construção**: o teste trava a fiação (mesmo `n_ajuste`, mesmo
`contamination`, mesma máscara `valido`), de modo que uma regressão futura
em qualquer um dos dois caminhos seja detectada.

Escopo: os 14 métodos que decidem por quantil de `contamination` sobre a
coluna `score_<metodo>`. Ficam de fora:
  - `iqr`  — decide por cercas de Tukey sobre o *valor*, não sobre o score;
  - `zscore`, `cusum`, `grubbs`, `media_movel` — corte teórico fixo
    (z; h = k·σ; valor crítico de Grubbs), não um quantil calibrado.
O `fuzzy`, por ser transformação genérica escore→decisão, aplica-se aos 19
(coberto em `test_thresholding.py`); aqui só entra na checagem de calibração.
"""

import numpy as np
import pandas as pd
import pytest

from src.detection_pipeline import executar_deteccoes
from src.particao_ajuste import comprimento_ajuste
from src.thresholding import grau_pertinencia_fuzzy, limiar_rigido

CONTAMINATION = 0.01
TRAIN_FRACTION = 0.15

# Métodos cuja decisão embutida é `score >= quantil(1 - contamination)` do
# segmento de ajuste — os únicos que `limiar_rigido` pode reproduzir.
METODOS_QUANTIL = [
    "knn",
    "kmeans",
    "cblof",
    "histogram",
    "kde",
    "gmm",
    "regressao",
    "lof",
    "svm",
    "isolation_forest",
    "mahalanobis",
    "pca",
    "autoencoder",
    "arima",
]
# Desses, os que passam uma máscara `valido` (pontos de warm-up sem score
# real, preenchidos com zero por `detect_*`).
METODOS_JANELA = {"mahalanobis", "pca", "autoencoder"}


@pytest.fixture(scope="module")
def deteccoes():
    """Uma série sintética longa o bastante para os 14 métodos rodarem e
    para `n_ajuste` (180) passar do mínimo exigido por `limiar_rigido`
    (`ceil(1/0.01) = 100`)."""
    rng = np.random.default_rng(7)
    n = 1200
    valores = 10.0 + rng.standard_normal(n)
    valores[900] = 60.0  # picos no segmento de teste (não entram na calibração)
    valores[1100] = -40.0
    df = pd.DataFrame(
        {
            "timestamp": pd.date_range("2024-01-01", periods=n, freq="5min"),
            "value": valores,
        }
    )
    resultado, _, erros = executar_deteccoes(
        df, contamination=CONTAMINATION, train_fraction=TRAIN_FRACTION
    )
    assert not erros, f"detecção falhou numa série sintética: {erros}"
    return resultado, n


def _mascara_valido(metodo: str, score: np.ndarray, n: int):
    """Reconstrói a máscara `valido` que `detect_<metodo>` passou a
    `_decidir_com_segmento_ajuste`, a partir só de `n` e do score salvo."""
    if metodo in METODOS_JANELA:
        window_size = min(24, max(2, n // 10))  # regra de detection_pipeline
        valido = np.zeros(n, dtype=bool)
        valido[window_size - 1 :] = True
        return valido
    if metodo == "arima":
        # detect_arima: residuals[:n_missing] = NaN -> score_arima[:n_missing]
        # = 0 (nan_to_num); valid = índice >= n_missing (offset de
        # diferenciação, d > 0). Reconstruído pelo primeiro score não-nulo.
        nao_zero = np.flatnonzero(score != 0.0)
        n_missing = int(nao_zero[0]) if nao_zero.size else n
        return np.arange(n) >= n_missing
    return None


@pytest.mark.parametrize("metodo", METODOS_QUANTIL)
def test_rigido_recalibrado_bate_com_a_decisao_embutida(deteccoes, metodo):
    resultado, n = deteccoes
    score = resultado[f"score_{metodo}"].to_numpy()
    esperado = resultado[f"anomalia_{metodo}"].to_numpy().astype(bool)
    n_ajuste = comprimento_ajuste(n, TRAIN_FRACTION)
    valido = _mascara_valido(metodo, score, n)

    obtido = limiar_rigido(
        score, contaminacao=CONTAMINATION, n_ajuste=n_ajuste, valido=valido
    )

    np.testing.assert_array_equal(
        obtido,
        esperado,
        err_msg=f"limiar_rigido recalibrado divergiu de anomalia_{metodo}",
    )


def test_fuzzy_calibra_so_no_segmento_de_ajuste(deteccoes):
    """O fuzzy com `n_ajuste` deve estimar os percentis só nos primeiros
    `n_ajuste` pontos — um pico plantado depois disso não pode mudar o
    grau de pertinência de pontos anteriores."""
    resultado, n = deteccoes
    score = resultado["score_regressao"].to_numpy()
    n_ajuste = comprimento_ajuste(n, TRAIN_FRACTION)

    grau_base = grau_pertinencia_fuzzy(score, n_ajuste=n_ajuste)

    perturbado = score.copy()
    perturbado[n_ajuste + 50 :] += 1e6  # só o futuro do segmento de ajuste
    grau_perturbado = grau_pertinencia_fuzzy(perturbado, n_ajuste=n_ajuste)

    np.testing.assert_allclose(grau_base[:n_ajuste], grau_perturbado[:n_ajuste])


def test_arima_offset_de_diferenciacao_e_pequeno(deteccoes):
    """Sanidade da nota do diário: o offset de diferenciação do ARIMA
    (pontos zerados no início de `score_arima`) é ≤ 2 — desprezível perto
    dos 23 pontos de warm-up dos métodos de janela."""
    resultado, n = deteccoes
    score = resultado["score_arima"].to_numpy()
    nao_zero = np.flatnonzero(score != 0.0)
    n_missing = int(nao_zero[0]) if nao_zero.size else n
    assert n_missing <= 2
