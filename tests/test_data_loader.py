import json

import pandas as pd
import pytest

from src.data_loader import add_window_labels, load_csv_series, load_nab_windows


def test_load_csv_series_validates_and_converts_columns(tmp_path):
    csv_path = tmp_path / "series.csv"
    csv_path.write_text(
        "timestamp,value\n2020-01-01 00:00:00,10\n2020-01-01 01:00:00,11\n",
        encoding="utf-8",
    )

    result = load_csv_series(csv_path)

    assert pd.api.types.is_datetime64_any_dtype(result["timestamp"])
    assert result["value"].tolist() == [10, 11]


def test_load_csv_series_rejects_missing_columns(tmp_path):
    csv_path = tmp_path / "invalid.csv"
    csv_path.write_text("date,measurement\n2020-01-01,10\n", encoding="utf-8")

    with pytest.raises(ValueError, match="Colunas ausentes"):
        load_csv_series(csv_path)


def test_nab_windows_are_loaded_and_applied(tmp_path):
    labels_path = tmp_path / "combined_windows.json"
    labels_path.write_text(
        json.dumps(
            {
                "realKnownCause/example.csv": [
                    ["2020-01-01 01:00:00", "2020-01-01 02:00:00"]
                ]
            }
        ),
        encoding="utf-8",
    )
    series = pd.DataFrame(
        {
            "timestamp": pd.date_range("2020-01-01", periods=4, freq="h"),
            "value": [10, 50, 40, 10],
        }
    )

    windows = load_nab_windows(labels_path, "realKnownCause/example.csv")
    result = add_window_labels(series, "timestamp", windows)

    assert result["anomalia_real"].tolist() == [False, True, True, False]
