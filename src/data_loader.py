"""Funções de carregamento de séries temporais e rótulos."""

import json
from pathlib import Path

import pandas as pd


def load_csv_series(
    file_path: str | Path,
    timestamp_column: str = "timestamp",
    value_column: str = "value",
) -> pd.DataFrame:
    """Carrega um CSV e valida as colunas básicas da série temporal."""
    file_path = Path(file_path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Arquivo CSV não encontrado: {file_path}")

    dataframe = pd.read_csv(file_path)
    required_columns = {timestamp_column, value_column}

    if not required_columns.issubset(dataframe.columns):
        missing = required_columns.difference(dataframe.columns)
        raise ValueError(f"Colunas ausentes no CSV: {sorted(missing)}")

    dataframe[timestamp_column] = pd.to_datetime(
        dataframe[timestamp_column], errors="coerce"
    )
    dataframe[value_column] = pd.to_numeric(dataframe[value_column], errors="coerce")
    return dataframe


def load_nab_windows(
    labels_path: str | Path,
    series_key: str,
) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """Carrega as janelas anômalas de uma série no combined_windows.json."""
    labels_path = Path(labels_path)
    if not labels_path.is_file():
        raise FileNotFoundError(f"Arquivo de rótulos não encontrado: {labels_path}")

    with labels_path.open(encoding="utf-8") as labels_file:
        labels = json.load(labels_file)

    if series_key not in labels:
        raise ValueError(
            f"Série '{series_key}' não encontrada nos rótulos. "
            f"Exemplo esperado: 'realKnownCause/arquivo.csv'."
        )

    windows = []
    for window in labels[series_key]:
        if not isinstance(window, list) or len(window) != 2:
            raise ValueError(f"Janela NAB inválida para '{series_key}': {window}")
        start, end = pd.to_datetime(window, errors="raise")
        windows.append((start, end))
    return windows


def add_window_labels(
    dataframe: pd.DataFrame,
    timestamp_column: str,
    windows: list[tuple[pd.Timestamp, pd.Timestamp]],
    label_column: str = "anomalia_real",
) -> pd.DataFrame:
    """Marca pontos contidos em ao menos uma janela anômala."""
    if timestamp_column not in dataframe.columns:
        raise ValueError(f"A coluna temporal '{timestamp_column}' não existe.")

    result = dataframe.copy()
    timestamps = pd.to_datetime(result[timestamp_column], errors="coerce")
    if timestamps.isna().any():
        raise ValueError("A coluna temporal contém datas inválidas.")

    labels = pd.Series(False, index=result.index)
    for start, end in windows:
        labels |= timestamps.between(start, end, inclusive="both")
    result[label_column] = labels
    return result


def create_didactic_series() -> pd.DataFrame:
    """Cria a pequena série sintética utilizada no primeiro experimento."""
    values = [10, 11, 10, 12, 11, 10, 50, 11, 12, 10]
    return pd.DataFrame({"tempo": range(len(values)), "value": values})
