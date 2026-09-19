"""Executa os métodos e avalia uma série real no formato NAB."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.data_loader import add_window_labels, load_csv_series, load_nab_windows
from src.detection_pipeline import executar_deteccoes
from src.evaluation import ANOMALY_COLUMNS, evaluate_detections
from src.preprocessing import prepare_time_series
from src.visualization import plot_detected_anomalies, save_figure


PROJECT_ROOT = Path(__file__).resolve().parent


def resolve_input_path(file_path: str | Path) -> Path:
    """Resolve caminhos relativos a partir da raiz do projeto."""
    path = Path(file_path).expanduser()
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path


def resolve_labels_path(labels_path: str | Path) -> Path:
    """Aceita rótulos em data/labels ou junto dos CSVs em data/raw."""
    path = resolve_input_path(labels_path)
    if path.is_file():
        return path

    fallback = PROJECT_ROOT / "data/raw" / path.name
    if fallback.is_file():
        return fallback
    return path


def run_real_experiment(
    csv_path: str | Path,
    labels_path: str | Path,
    series_key: str,
):
    """Executa e salva detecções e métricas para uma série rotulada."""
    csv_path = resolve_input_path(csv_path)
    labels_path = resolve_labels_path(labels_path)
    series = load_csv_series(csv_path)
    series = prepare_time_series(series, "value", "timestamp")
    if len(series) < 6:
        raise ValueError("A série deve possuir pelo menos 6 observações válidas.")

    windows = load_nab_windows(labels_path, series_key)
    results = add_window_labels(series, "timestamp", windows)

    results, _tempos, erros = executar_deteccoes(results, contamination=0.01)
    if erros:
        print("Métodos que falharam nesta série:")
        for metodo, motivo in erros.items():
            print(f"  - {metodo}: {motivo}")

    colunas_ok = [c for c in ANOMALY_COLUMNS if c in results.columns]

    stem = Path(csv_path).stem
    table_dir = PROJECT_ROOT / "results/tables"
    figure_dir = PROJECT_ROOT / "results/figures"
    table_dir.mkdir(parents=True, exist_ok=True)

    detections_path = table_dir / f"deteccoes_{stem}.csv"
    metrics_path = table_dir / f"metricas_{stem}.csv"
    results.to_csv(detections_path, index=False)
    metrics = evaluate_detections(results, anomaly_columns=colunas_ok)
    metrics.to_csv(metrics_path, index=False)

    figure, _ = plot_detected_anomalies(
        results,
        "timestamp",
        "value",
        colunas_ok,
        title=f"Detecção de anomalias: {stem}",
    )
    figure_path = figure_dir / f"deteccoes_{stem}.png"
    save_figure(figure, figure_path)
    plt.close(figure)

    print(metrics.to_string(index=False))
    print(f"\nDetecções: {detections_path}")
    print(f"Métricas: {metrics_path}")
    print(f"Gráfico: {figure_path}")
    return results, metrics


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--csv",
        default="data/raw/ambient_temperature_system_failure.csv",
        help="CSV com as colunas timestamp e value.",
    )
    parser.add_argument(
        "--labels",
        default="data/labels/combined_windows.json",
        help="Arquivo combined_windows.json do NAB.",
    )
    parser.add_argument(
        "--series-key",
        default="realKnownCause/ambient_temperature_system_failure.csv",
        help="Chave da série dentro do arquivo de rótulos.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    arguments = parse_args()
    run_real_experiment(arguments.csv, arguments.labels, arguments.series_key)
