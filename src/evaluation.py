"""Comparação simples dos resultados dos métodos."""

import pandas as pd
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support


# Os 19 métodos candidatos do TCC (Chandola et al., 2009, + a extensão com
# autoencoder prometida em relatorio_anexoII.tex), na ordem em que aparecem
# em src/anomaly_methods.py. Usado como padrão de comparação/avaliação do
# pipeline completo (ver run_real_experiment.py); experimentos que rodam
# apenas um subconjunto dos métodos (ex.: o experimento didático em main.py)
# devem passar sua própria lista via `anomaly_columns`.
ANOMALY_COLUMNS = [
    "anomalia_zscore",
    "anomalia_mahalanobis",
    "anomalia_gmm",
    "anomalia_regressao",
    "anomalia_iqr",
    "anomalia_histogram",
    "anomalia_kde",
    "anomalia_media_movel",
    "anomalia_cusum",
    "anomalia_grubbs",
    "anomalia_arima",
    "anomalia_knn",
    "anomalia_lof",
    "anomalia_kmeans",
    "anomalia_cblof",
    "anomalia_svm",
    "anomalia_isolation_forest",
    "anomalia_pca",
    "anomalia_autoencoder",
]


def compare_detections(
    dataframe: pd.DataFrame,
    time_column: str,
    value_column: str,
    anomaly_columns: list[str] | None = None,
) -> pd.DataFrame:
    """Cria a tabela final com a decisão de cada método por ponto."""
    columns = anomaly_columns or ANOMALY_COLUMNS
    required_columns = [time_column, value_column, *columns]
    missing = [column for column in required_columns if column not in dataframe.columns]
    if missing:
        raise ValueError(f"Colunas ausentes para comparação: {missing}")

    comparison = dataframe[required_columns].copy()
    comparison[columns] = comparison[columns].astype(bool)
    return comparison


def summarize_detections(
    comparison: pd.DataFrame,
    anomaly_columns: list[str] | None = None,
) -> pd.DataFrame:
    """Conta quantos pontos cada método marcou como anomalia."""
    columns = anomaly_columns or [
        column for column in ANOMALY_COLUMNS if column in comparison.columns
    ]
    counts = comparison[columns].sum().rename("quantidade_anomalias")
    return counts.rename_axis("metodo").reset_index()


def evaluate_detections(
    dataframe: pd.DataFrame,
    label_column: str = "anomalia_real",
    anomaly_columns: list[str] | None = None,
) -> pd.DataFrame:
    """Calcula métricas binárias por método usando rótulos conhecidos."""
    methods = anomaly_columns or ANOMALY_COLUMNS
    required = [label_column, *methods]
    missing = [column for column in required if column not in dataframe.columns]
    if missing:
        raise ValueError(f"Colunas ausentes para avaliação: {missing}")

    y_true = dataframe[label_column].astype(bool)
    rows = []
    for method in methods:
        y_pred = dataframe[method].astype(bool)
        precision, recall, f1, _ = precision_recall_fscore_support(
            y_true, y_pred, average="binary", zero_division=0
        )
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[False, True]).ravel()
        rows.append(
            {
                "metodo": method.removeprefix("anomalia_"),
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "verdadeiros_positivos": tp,
                "falsos_positivos": fp,
                "falsos_negativos": fn,
                "verdadeiros_negativos": tn,
            }
        )
    return pd.DataFrame(rows)
