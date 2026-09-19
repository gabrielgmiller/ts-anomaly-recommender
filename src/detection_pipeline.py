"""Aplicação dos 19 métodos de detecção a uma série, com regras de
parâmetro por série documentadas.

Fonte única das regras de parametrização usadas tanto pelo experimento de
uma série (`run_real_experiment.py`) quanto pela Etapa 1
(`run_etapa1.py` — os 19 métodos × as 24 séries de `data/processed/`).

As regras dependem apenas do tamanho da série `n` (nada de rótulos, nada de
dados futuros além do que cada `detect_*` já trata via `train_fraction` —
ver `src/anomaly_methods.py`, seção "Separação ajuste/teste"). NÃO é ainda a
"grade restrita e regras documentadas" prometida no relatório (esse é um
item à parte); é um conjunto único e fixo, suficiente para produzir a
matriz série×método×NAB Score.
"""

from time import perf_counter

import pandas as pd

from src.anomaly_methods import (
    detect_arima,
    detect_autoencoder,
    detect_cblof,
    detect_cusum,
    detect_gmm,
    detect_grubbs,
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

# Ordem canônica dos 19 métodos (mesma de src.evaluation.ANOMALY_COLUMNS,
# sem o prefixo "anomalia_").
METODOS = [
    "zscore",
    "mahalanobis",
    "gmm",
    "regressao",
    "iqr",
    "histogram",
    "kde",
    "media_movel",
    "cusum",
    "grubbs",
    "arima",
    "knn",
    "lof",
    "kmeans",
    "cblof",
    "svm",
    "isolation_forest",
    "pca",
    "autoencoder",
]


def _especificacoes(
    n: int, contamination: float, train_fraction: float
) -> list[tuple[str, callable]]:
    """(nome, função que recebe o dataframe e devolve o dataframe + colunas).

    Regras de parâmetro por série (idênticas às de `run_real_experiment.py`):
      window_size        = min(24, max(2, n // 10))
      cluster_count      = min(3, n)
      small_cluster_count= max(2, min(8, n // 50))
      n_bins (histograma)= min(20, max(5, n // 20))
      k_neighbors (knn)  = min(5, n - 1)
      n_neighbors (lof)  = min(20, max(2, n // 50))
    """
    window_size = min(24, max(2, n // 10))
    cluster_count = min(3, n)
    small_cluster_count = max(2, min(8, n // 50))
    n_bins = min(20, max(5, n // 20))
    k_neighbors = min(5, n - 1)
    lof_neighbors = min(20, max(2, n // 50))

    c = contamination
    tf = train_fraction
    return [
        ("zscore", lambda d: detect_zscore(d, "value", threshold=3.0)),
        ("mahalanobis", lambda d: detect_mahalanobis(
            d, "value", window_size=window_size, contamination=c, train_fraction=tf)),
        ("gmm", lambda d: detect_gmm(
            d, "value", n_components=2, contamination=c, train_fraction=tf)),
        ("regressao", lambda d: detect_regression(
            d, "value", degree=1, contamination=c, train_fraction=tf)),
        ("iqr", lambda d: detect_iqr(d, "value", k=1.5, train_fraction=tf)),
        ("histogram", lambda d: detect_histogram(
            d, "value", n_bins=n_bins, contamination=c, train_fraction=tf)),
        ("kde", lambda d: detect_kde(d, "value", contamination=c, train_fraction=tf)),
        ("media_movel", lambda d: detect_rolling_statistics(
            d, "value", window_size=window_size, threshold=3.0)),
        ("cusum", lambda d: detect_cusum(d, "value", drift=0.5, threshold=4.0)),
        ("grubbs", lambda d: detect_grubbs(d, "value", alpha=0.05)),
        ("arima", lambda d: detect_arima(
            d, "value", contamination=c, train_fraction=tf)),
        ("knn", lambda d: detect_knn_distance(
            d, "value", k_neighbors=k_neighbors, contamination=c, train_fraction=tf)),
        ("lof", lambda d: detect_lof(
            d, "value", n_neighbors=lof_neighbors, contamination=c, train_fraction=tf)),
        ("kmeans", lambda d: detect_kmeans_distance(
            d, "value", n_clusters=cluster_count, contamination=c, train_fraction=tf)),
        ("cblof", lambda d: detect_cblof(
            d, "value", n_clusters=small_cluster_count, contamination=c, train_fraction=tf)),
        ("svm", lambda d: detect_one_class_svm(
            d, "value", contamination=c, train_fraction=tf)),
        ("isolation_forest", lambda d: detect_isolation_forest(
            d, "value", contamination=c, train_fraction=tf)),
        ("pca", lambda d: detect_pca(
            d, "value", window_size=window_size, contamination=c, train_fraction=tf)),
        ("autoencoder", lambda d: detect_autoencoder(
            d, "value", window_size=window_size, contamination=c, train_fraction=tf)),
    ]


def executar_deteccoes(
    dataframe: pd.DataFrame,
    value_column: str = "value",
    *,
    contamination: float = 0.01,
    train_fraction: float = 0.15,
) -> tuple[pd.DataFrame, dict[str, float], dict[str, str]]:
    """Roda os 19 métodos sobre `dataframe`, isolando falhas por método.

    @return (resultado, tempos, erros):
      - `resultado`: `dataframe` + colunas `score_<metodo>`/`anomalia_<metodo>`
        de cada método que rodou sem erro.
      - `tempos`: {metodo: segundos} para todo método tentado.
      - `erros`: {metodo: "TipoErro: mensagem"} para os que falharam.
    Um método que falha numa série não interrompe os demais.
    """
    if value_column != "value":
        raise ValueError(
            "O pipeline assume a coluna de valor chamada 'value' "
            "(padrão de data/processed/)."
        )

    resultado = dataframe.copy()
    tempos: dict[str, float] = {}
    erros: dict[str, str] = {}

    for nome, funcao in _especificacoes(len(resultado), contamination, train_fraction):
        inicio = perf_counter()
        try:
            resultado = funcao(resultado)
        except Exception as exc:  # noqa: BLE001 — queremos registrar qualquer falha
            erros[nome] = f"{type(exc).__name__}: {exc}"
        tempos[nome] = perf_counter() - inicio

    return resultado, tempos, erros
