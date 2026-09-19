"""Visualizações dos experimentos de detecção de anomalias."""

from itertools import cycle
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def plot_time_series(
    dataframe: pd.DataFrame,
    time_column: str,
    value_column: str,
    title: str = "Série temporal",
):
    """Plota a série temporal sem destacar detecções."""
    figure, axis = plt.subplots(figsize=(10, 5))
    axis.plot(dataframe[time_column], dataframe[value_column], marker="o")
    axis.set_title(title)
    axis.set_xlabel(time_column)
    axis.set_ylabel(value_column)
    axis.grid(alpha=0.3)
    figure.tight_layout()
    return figure, axis


def plot_detected_anomalies(
    dataframe: pd.DataFrame,
    time_column: str,
    value_column: str,
    anomaly_columns: list[str],
    title: str = "Anomalias detectadas",
):
    """Plota uma série e destaca as anomalias de cada método."""
    figure, axis = plot_time_series(dataframe, time_column, value_column, title)
    # Cicla os marcadores para suportar qualquer quantidade de métodos
    # (o pipeline completo compara os 18 métodos candidatos do TCC).
    markers = cycle(
        ["o", "s", "^", "D", "v", "P", "X", "*", "<", ">", "h", "p", "8", "1", "2", "3", "4", "+"]
    )

    for anomaly_column, marker in zip(anomaly_columns, markers):
        anomalies = dataframe[dataframe[anomaly_column].astype(bool)]
        label = anomaly_column.replace("anomalia_", "").replace("_", " ").title()
        axis.scatter(
            anomalies[time_column],
            anomalies[value_column],
            s=90,
            marker=marker,
            label=label,
        )

    axis.legend()
    figure.tight_layout()
    return figure, axis


def save_figure(figure, file_path: str | Path, dpi: int = 150) -> None:
    """Salva uma figura e cria seu diretório de destino quando necessário."""
    destination = Path(file_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(destination, dpi=dpi, bbox_inches="tight")

