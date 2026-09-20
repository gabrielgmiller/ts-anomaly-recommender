import numpy as np
import pandas as pd
import pytest

from src.anomaly_methods import (
    _comprimento_ajuste,
    detect_arima,
    detect_autoencoder,
    detect_cblof,
    detect_gmm,
    detect_histogram,
    detect_iqr,
    detect_isolation_forest,
    detect_kde,
    detect_kmeans_distance,
    detect_knn_distance,
    detect_lof,
    detect_mahalanobis,
    detect_one_class_svm,
    detect_pca,
    detect_regression,
    detect_rolling_statistics,
    detect_zscore,
)
from src.data_loader import create_didactic_series


def _serie_com_outlier(
    n: int = 120,
    idx_outlier: int = 90,
    base: float = 10.0,
    escala: float = 1.0,
    valor_outlier: float = 60.0,
    seed: int = 0,
) -> pd.DataFrame:
    """Série sintética com ruído baixo e um pico claro no SEGMENTO DE TESTE.

    `idx_outlier` fica bem depois de `n_ajuste = min(0.15 n, 750)`, garantindo
    que o pico não entra na calibração de nenhum método.
    """
    rng = np.random.default_rng(seed)
    valores = base + escala * rng.standard_normal(n)
    valores[idx_outlier] = valor_outlier
    return pd.DataFrame({"value": valores})


# Métodos com separação ajuste/teste (escopo da Fase A), com parâmetros que
# funcionam numa série sintética curta.
METODOS_COM_SEGMENTO_AJUSTE = {
    "knn": lambda df: detect_knn_distance(df, "value", k_neighbors=3),
    "kmeans": lambda df: detect_kmeans_distance(df, "value", n_clusters=2),
    "cblof": lambda df: detect_cblof(df, "value", n_clusters=2),
    "lof": lambda df: detect_lof(df, "value", n_neighbors=5),
    "svm": lambda df: detect_one_class_svm(df, "value"),
    "isolation_forest": lambda df: detect_isolation_forest(df, "value"),
    "gmm": lambda df: detect_gmm(df, "value", n_components=2),
    "iqr": lambda df: detect_iqr(df, "value"),
    "histogram": lambda df: detect_histogram(df, "value", n_bins=8),
    "kde": lambda df: detect_kde(df, "value"),
    "regressao": lambda df: detect_regression(df, "value", degree=1),
    "mahalanobis": lambda df: detect_mahalanobis(df, "value", window_size=5),
    "pca": lambda df: detect_pca(df, "value", window_size=5, n_components=2),
    "autoencoder": lambda df: detect_autoencoder(
        df, "value", window_size=5, bottleneck_size=2
    ),
    "arima": lambda df: detect_arima(df, "value", contamination=0.05),
}


def _coluna_anomalia(resultado: pd.DataFrame) -> str:
    (coluna,) = [
        c
        for c in resultado.columns
        if c.startswith("anomalia_") and not c.endswith("_real")
    ]
    return coluna


def test_all_methods_detect_the_didactic_outlier():
    result = create_didactic_series()
    result = detect_zscore(result, "value")
    result = detect_rolling_statistics(result, "value", window_size=3, threshold=4)

    outlier = result.loc[result["value"].eq(50)].iloc[0]
    assert outlier["anomalia_zscore"]
    assert outlier["anomalia_media_movel"]


def test_knn_and_kmeans_detect_outlier_in_test_segment():
    serie = _serie_com_outlier(n=120, idx_outlier=90)
    result = detect_knn_distance(serie, "value", k_neighbors=3)
    result = detect_kmeans_distance(result, "value", n_clusters=2)

    assert result.loc[90, "anomalia_knn"]
    assert result.loc[90, "anomalia_kmeans"]


@pytest.mark.parametrize("chave", sorted(METODOS_COM_SEGMENTO_AJUSTE))
def test_metodo_causal_ignora_valores_apos_o_ponto(chave):
    """Prova de causalidade: alterar valores DEPOIS de um ponto de teste não
    muda nem o escore nem a decisão nesse ponto (o ajuste e o limiar usam só
    o segmento inicial, e o escore de um ponto só depende do seu passado)."""
    aplicar = METODOS_COM_SEGMENTO_AJUSTE[chave]
    n, i = 200, 120
    serie = _serie_com_outlier(n=n, idx_outlier=i, seed=1)

    base = aplicar(serie.copy())
    col_anom = _coluna_anomalia(base)
    col_score = col_anom.replace("anomalia_", "score_")

    perturbada = serie.copy()
    perturbada.loc[i + 20 :, "value"] += 500.0  # só o futuro de i
    depois = aplicar(perturbada)

    assert base.loc[i, col_score] == pytest.approx(depois.loc[i, col_score], rel=1e-9, abs=1e-9)
    assert bool(base.loc[i, col_anom]) == bool(depois.loc[i, col_anom])


@pytest.mark.parametrize("chave", sorted(METODOS_COM_SEGMENTO_AJUSTE))
def test_segmento_de_ajuste_nunca_e_anomalo(chave):
    """Um pico plantado dentro do segmento de ajuste não pode ser sinalizado
    (o segmento de ajuste não é avaliado)."""
    serie = _serie_com_outlier(n=200, idx_outlier=5, valor_outlier=60.0, seed=2)
    resultado = METODOS_COM_SEGMENTO_AJUSTE[chave](serie)
    col_anom = _coluna_anomalia(resultado)
    n_ajuste = _comprimento_ajuste(len(serie))
    assert not resultado[col_anom].iloc[:n_ajuste].any()


@pytest.mark.parametrize("n,esperado", [(100, 15), (5000, 750), (20000, 750), (1127, 169)])
def test_comprimento_ajuste_espelha_probation_do_nab(n, esperado):
    assert _comprimento_ajuste(n) == esperado


def test_constant_series_has_no_zscore_anomalies():
    result = detect_zscore(pd.DataFrame({"value": [5, 5, 5]}), "value")
    assert not result["anomalia_zscore"].any()


@pytest.mark.parametrize("contamination", [0, 1, -0.1])
def test_distance_methods_reject_invalid_contamination(contamination):
    series = pd.DataFrame({"value": [1, 2, 3]})
    with pytest.raises(ValueError, match="contamination"):
        detect_knn_distance(series, "value", contamination=contamination)
    with pytest.raises(ValueError, match="contamination"):
        detect_kmeans_distance(series, "value", contamination=contamination)


def test_methods_reject_missing_values():
    with pytest.raises(ValueError, match="dados ausentes"):
        detect_zscore(pd.DataFrame({"value": [1, None]}), "value")


# ── CBLOF ──────────────────────────────────────────────────────────────────────


def test_cblof_detects_the_didactic_outlier():
    serie = _serie_com_outlier(n=120, idx_outlier=90)
    result = detect_cblof(serie, "value", n_clusters=2, contamination=0.1)

    assert result.loc[90, "anomalia_cblof"]
    assert (result["score_cblof"] >= 0).all()


def test_cblof_rejects_invalid_n_clusters():
    series = pd.DataFrame({"value": [1, 2, 3, 4]})
    with pytest.raises(ValueError, match="n_clusters"):
        detect_cblof(series, "value", n_clusters=1)
    with pytest.raises(ValueError, match="n_clusters"):
        detect_cblof(series, "value", n_clusters=10)


def test_cblof_rejects_invalid_contamination():
    series = pd.DataFrame({"value": [1, 2, 3, 4]})
    with pytest.raises(ValueError, match="contamination"):
        detect_cblof(series, "value", n_clusters=2, contamination=0)


# ── PCA ────────────────────────────────────────────────────────────────────────


def test_pca_detects_the_didactic_outlier():
    serie = _serie_com_outlier(n=120, idx_outlier=90)
    result = detect_pca(serie, "value", window_size=4, n_components=2, contamination=0.2)

    assert result.loc[90, "anomalia_pca"]


def test_pca_rejects_invalid_n_components():
    series = pd.DataFrame({"value": list(range(10))})
    with pytest.raises(ValueError, match="n_components"):
        detect_pca(series, "value", window_size=3, n_components=3)
    with pytest.raises(ValueError, match="n_components"):
        detect_pca(series, "value", window_size=3, n_components=0)


def test_pca_rejects_series_shorter_than_window():
    series = pd.DataFrame({"value": [1, 2, 3]})
    with pytest.raises(ValueError, match="curta"):
        detect_pca(series, "value", window_size=5)


# ── Autoencoder (19º método, extensão) ───────────────────────────────────────


def test_autoencoder_detects_the_didactic_outlier():
    serie = _serie_com_outlier(n=150, idx_outlier=110)
    result = detect_autoencoder(
        serie, "value", window_size=4, bottleneck_size=2, contamination=0.2, random_state=42
    )

    assert result.loc[110, "anomalia_autoencoder"]
    assert (result["score_autoencoder"] >= 0).all()


def test_autoencoder_rejects_invalid_bottleneck_size():
    series = pd.DataFrame({"value": list(range(10))})
    with pytest.raises(ValueError, match="bottleneck_size"):
        detect_autoencoder(series, "value", window_size=3, bottleneck_size=3)
    with pytest.raises(ValueError, match="bottleneck_size"):
        detect_autoencoder(series, "value", window_size=3, bottleneck_size=0)


def test_autoencoder_rejects_series_shorter_than_window():
    series = pd.DataFrame({"value": [1, 2, 3]})
    with pytest.raises(ValueError, match="curta"):
        detect_autoencoder(series, "value", window_size=5)


def test_autoencoder_rejects_invalid_contamination():
    series = pd.DataFrame({"value": list(range(10))})
    with pytest.raises(ValueError, match="contamination"):
        detect_autoencoder(series, "value", window_size=3, contamination=0)


def test_autoencoder_leaves_warmup_and_fit_segment_unflagged():
    series = pd.DataFrame({"value": [float(v) for v in range(80)]})
    result = detect_autoencoder(series, "value", window_size=4, bottleneck_size=1)
    n_ajuste = _comprimento_ajuste(len(series))
    # warm-up de janela (primeiros window_size - 1) e todo o segmento de
    # ajuste ficam como não-anômalos.
    assert not result["anomalia_autoencoder"].iloc[:n_ajuste].any()


# ── ARIMA ──────────────────────────────────────────────────────────────────────


def test_arima_detects_a_clear_outlier():
    rng = np.random.default_rng(42)
    values = 10 + 0.05 * rng.standard_normal(200)
    values[130] = 40.0
    result = detect_arima(pd.DataFrame({"value": values}), "value", contamination=0.05)

    assert result.loc[130, "anomalia_arima"]
    assert "ordem_arima" in result.columns


def test_arima_rejects_short_series():
    series = pd.DataFrame({"value": list(range(5))})
    with pytest.raises(ValueError, match="curta"):
        detect_arima(series, "value")


def test_arima_rejects_invalid_contamination():
    series = pd.DataFrame({"value": list(range(20))})
    with pytest.raises(ValueError, match="contamination"):
        detect_arima(series, "value", contamination=1.5)


# ── One-Class SVM: svm_max_treino ───────────────────────────────────────────────


def test_one_class_svm_max_treino_none_preserva_comportamento_historico():
    # svm_max_treino=None (default) tem que dar o resultado idêntico ao
    # comportamento anterior à correção -- regressão de compatibilidade.
    rng = np.random.default_rng(0)
    values = rng.standard_normal(300)
    df = pd.DataFrame({"value": values})

    sem_parametro = detect_one_class_svm(df, "value", n_ajuste=100)
    com_none = detect_one_class_svm(df, "value", n_ajuste=100, svm_max_treino=None)

    pd.testing.assert_series_equal(sem_parametro["score_svm"], com_none["score_svm"])
    pd.testing.assert_series_equal(sem_parametro["anomalia_svm"], com_none["anomalia_svm"])


def test_one_class_svm_max_treino_subamostra_quando_ajuste_e_maior():
    # n_ajuste (200) > svm_max_treino (50): o fit usa só 50 pontos
    # (subamostra igualmente espaçada), mas score/decisão continuam para
    # a série inteira -- shape inalterado, sem erro.
    rng = np.random.default_rng(1)
    values = rng.standard_normal(500)
    df = pd.DataFrame({"value": values})

    resultado = detect_one_class_svm(df, "value", n_ajuste=200, svm_max_treino=50)

    assert len(resultado["score_svm"]) == 500
    assert resultado["anomalia_svm"].dtype == bool


def test_one_class_svm_max_treino_nao_afeta_quando_ajuste_e_menor():
    # n_ajuste (50) <= svm_max_treino (200): nada pra subamostrar, resultado
    # idêntico a não passar o parâmetro.
    rng = np.random.default_rng(2)
    values = rng.standard_normal(200)
    df = pd.DataFrame({"value": values})

    sem_parametro = detect_one_class_svm(df, "value", n_ajuste=50)
    com_cap_maior = detect_one_class_svm(df, "value", n_ajuste=50, svm_max_treino=200)

    pd.testing.assert_series_equal(sem_parametro["score_svm"], com_cap_maior["score_svm"])
