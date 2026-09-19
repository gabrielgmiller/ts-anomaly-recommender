import pandas as pd

from src.evaluation import (
    ANOMALY_COLUMNS,
    compare_detections,
    evaluate_detections,
    summarize_detections,
)


def test_evaluate_detections_calculates_binary_metrics():
    dataframe = pd.DataFrame(
        {
            "anomalia_real": [False, True, True, False],
            "detector": [False, True, False, True],
        }
    )

    metrics = evaluate_detections(dataframe, anomaly_columns=["detector"]).iloc[0]

    assert metrics["precision"] == 0.5
    assert metrics["recall"] == 0.5
    assert metrics["f1"] == 0.5
    assert metrics["verdadeiros_positivos"] == 1
    assert metrics["falsos_positivos"] == 1


def test_anomaly_columns_lists_all_19_methods():
    assert len(ANOMALY_COLUMNS) == 19
    assert len(set(ANOMALY_COLUMNS)) == 19
    for new_method in ("anomalia_cblof", "anomalia_pca", "anomalia_arima", "anomalia_autoencoder"):
        assert new_method in ANOMALY_COLUMNS


def test_compare_detections_defaults_to_all_19_methods():
    dataframe = pd.DataFrame({"tempo": [0, 1], "value": [10, 11]})
    for column in ANOMALY_COLUMNS:
        dataframe[column] = [False, True]

    comparison = compare_detections(dataframe, "tempo", "value")

    assert list(comparison.columns) == ["tempo", "value", *ANOMALY_COLUMNS]


def test_compare_detections_accepts_custom_subset():
    dataframe = pd.DataFrame(
        {
            "tempo": [0, 1],
            "value": [10, 11],
            "anomalia_zscore": [False, True],
        }
    )

    comparison = compare_detections(
        dataframe, "tempo", "value", anomaly_columns=["anomalia_zscore"]
    )

    assert list(comparison.columns) == ["tempo", "value", "anomalia_zscore"]


def test_summarize_detections_counts_true_values():
    comparison = pd.DataFrame(
        {
            "anomalia_zscore": [True, True, False],
            "anomalia_knn": [False, True, False],
        }
    )

    summary = summarize_detections(
        comparison, anomaly_columns=["anomalia_zscore", "anomalia_knn"]
    ).set_index("metodo")["quantidade_anomalias"]

    assert summary["anomalia_zscore"] == 2
    assert summary["anomalia_knn"] == 1


def test_summarize_detections_defaults_to_available_columns():
    # Simula uma comparação que só rodou um subconjunto dos 18 métodos.
    comparison = pd.DataFrame(
        {
            "anomalia_zscore": [True, False],
            "anomalia_kmeans": [True, True],
        }
    )

    summary = summarize_detections(comparison)

    assert set(summary["metodo"]) == {"anomalia_zscore", "anomalia_kmeans"}
