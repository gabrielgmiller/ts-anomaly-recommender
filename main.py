"""Executa o experimento didático completo."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.anomaly_methods import (
    detect_kmeans_distance,
    detect_knn_distance,
    detect_rolling_statistics,
    detect_zscore,
)
from src.data_loader import create_didactic_series
from src.evaluation import compare_detections
from src.visualization import plot_detected_anomalies, save_figure


PROJECT_ROOT = Path(__file__).resolve().parent

# O experimento didático demonstra apenas 4 dos 18 métodos do TCC (um de
# cada grande grupo). Para a comparação com todos os métodos, ver
# run_real_experiment.py e src.evaluation.ANOMALY_COLUMNS.
DIDACTIC_ANOMALY_COLUMNS = [
    "anomalia_zscore",
    "anomalia_media_movel",
    "anomalia_knn",
    "anomalia_kmeans",
]


def run_didactic_experiment():
    """Aplica os quatro métodos e salva tabela e gráfico do experimento."""
    results = create_didactic_series()
    results = detect_zscore(results, "value")
    results = detect_rolling_statistics(
        results, "value", window_size=3, threshold=4.0
    )
    # A série didática tem só 10 pontos; usa metade como segmento de ajuste
    # (o default 0.15 daria 1 ponto, insuficiente para calibrar knn/k-means).
    results = detect_knn_distance(results, "value", k_neighbors=3, train_fraction=0.5)
    results = detect_kmeans_distance(
        results, "value", n_clusters=1, train_fraction=0.5
    )

    comparison = compare_detections(
        results, "tempo", "value", anomaly_columns=DIDACTIC_ANOMALY_COLUMNS
    )
    table_path = PROJECT_ROOT / "results/tables/resultado_experimento_didatico.csv"
    table_path.parent.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(table_path, index=False)

    figure, _ = plot_detected_anomalies(
        results,
        time_column="tempo",
        value_column="value",
        anomaly_columns=DIDACTIC_ANOMALY_COLUMNS,
        title="Experimento didático: comparação dos métodos",
    )
    figure_path = PROJECT_ROOT / "results/figures/grafico_experimento_didatico.png"
    save_figure(figure, figure_path)
    plt.close(figure)

    print(comparison.to_string(index=False))
    print(f"\nTabela salva em: {table_path}")
    print(f"Gráfico salvo em: {figure_path}")
    return comparison


if __name__ == "__main__":
    run_didactic_experiment()
