"""Pré-processamento simples para séries temporais."""

import pandas as pd


def prepare_time_series(
    dataframe: pd.DataFrame,
    value_column: str,
    timestamp_column: str | None = None,
) -> pd.DataFrame:
    """Remove valores inválidos e, quando aplicável, ordena pelo tempo."""
    if value_column not in dataframe.columns:
        raise ValueError(f"A coluna de valor '{value_column}' não existe.")

    result = dataframe.copy()
    result[value_column] = pd.to_numeric(result[value_column], errors="coerce")

    if timestamp_column:
        if timestamp_column not in result.columns:
            raise ValueError(f"A coluna temporal '{timestamp_column}' não existe.")
        result[timestamp_column] = pd.to_datetime(
            result[timestamp_column], errors="coerce"
        )
        result = result.dropna(subset=[timestamp_column])
        result = result.sort_values(timestamp_column)

    return result.dropna(subset=[value_column]).reset_index(drop=True)

