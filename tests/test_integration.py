import json

import pandas as pd

import main
import run_real_experiment
from src.evaluation import ANOMALY_COLUMNS


def test_didactic_experiment_generates_outputs(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "PROJECT_ROOT", tmp_path)

    comparison = main.run_didactic_experiment()

    assert comparison.loc[comparison["value"].eq(50), "anomalia_zscore"].all()
    assert (tmp_path / "results/tables/resultado_experimento_didatico.csv").is_file()
    assert (tmp_path / "results/figures/grafico_experimento_didatico.png").is_file()


def test_real_experiment_generates_metrics_and_outputs(tmp_path, monkeypatch):
    timestamps = pd.date_range("2020-01-01", periods=100, freq="h")
    values = [10 + (index % 3) for index in range(100)]
    values[50] = 100
    csv_path = tmp_path / "example.csv"
    pd.DataFrame({"timestamp": timestamps, "value": values}).to_csv(
        csv_path, index=False
    )
    labels_path = tmp_path / "combined_windows.json"
    labels_path.write_text(
        json.dumps(
            {
                "realKnownCause/example.csv": [
                    [str(timestamps[49]), str(timestamps[51])]
                ]
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(run_real_experiment, "PROJECT_ROOT", tmp_path)

    results, metrics = run_real_experiment.run_real_experiment(
        csv_path, labels_path, "realKnownCause/example.csv"
    )

    expected_methods = {column.removeprefix("anomalia_") for column in ANOMALY_COLUMNS}
    assert results["anomalia_real"].sum() == 3
    assert set(metrics["metodo"]) == expected_methods
    assert (tmp_path / "results/tables/deteccoes_example.csv").is_file()
    assert (tmp_path / "results/tables/metricas_example.csv").is_file()
    assert (tmp_path / "results/figures/deteccoes_example.png").is_file()


def test_labels_file_can_be_stored_in_raw_directory(tmp_path, monkeypatch):
    raw_dir = tmp_path / "data/raw"
    raw_dir.mkdir(parents=True)
    labels_path = raw_dir / "combined_windows.json"
    labels_path.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(run_real_experiment, "PROJECT_ROOT", tmp_path)

    resolved = run_real_experiment.resolve_labels_path(
        "data/labels/combined_windows.json"
    )

    assert resolved == labels_path
