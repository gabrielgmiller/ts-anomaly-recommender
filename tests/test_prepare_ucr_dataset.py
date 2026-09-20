import numpy as np
import pandas as pd

from prepare_ucr_dataset import preparar_dataset, preparar_serie


def _escrever_serie(pasta, nome_arquivo, n=100, fim_treino=50, inicio=70, fim=75):
    rng = np.random.default_rng(0)
    valores = rng.standard_normal(n)
    caminho = pasta / nome_arquivo
    np.savetxt(caminho, valores)
    return caminho


def test_preparar_serie_gera_csv_padronizado_com_metadados(tmp_path):
    series_dir = tmp_path / "ucr_source" / "series"
    series_dir.mkdir(parents=True)
    arquivo = _escrever_serie(series_dir, "001_UCR_Anomaly_teste_50_70_75.txt")
    processed_dir = tmp_path / "processed_ucr"

    registro = preparar_serie(arquivo, processed_dir)

    assert registro["slug"] == "001_teste"
    assert registro["n_observacoes"] == 100
    assert registro["fim_treino"] == 50
    assert registro["n_pontos_anomalos"] == 6  # 70..75 inclusive
    saida = pd.read_csv(processed_dir / "001_teste.csv")
    assert {"timestamp", "value", "anomalia_real"}.issubset(saida.columns)
    assert int(saida["anomalia_real"].sum()) == 6


def test_preparar_dataset_gera_manifesto_com_uma_linha_por_serie(tmp_path):
    ucr_source = tmp_path / "ucr_source"
    series_dir = ucr_source / "series"
    series_dir.mkdir(parents=True)
    _escrever_serie(series_dir, "001_UCR_Anomaly_a_50_70_75.txt")
    _escrever_serie(series_dir, "002_UCR_Anomaly_b_40_60_65.txt")

    manifest = preparar_dataset(ucr_source, processed_dir=tmp_path / "processed_ucr")

    assert len(manifest) == 2
    assert set(manifest["slug"]) == {"001_a", "002_b"}
    assert manifest["pct_pontos_anomalos"].between(0, 100).all()


def test_preparar_dataset_respeita_limit(tmp_path):
    ucr_source = tmp_path / "ucr_source"
    series_dir = ucr_source / "series"
    series_dir.mkdir(parents=True)
    _escrever_serie(series_dir, "001_UCR_Anomaly_a_50_70_75.txt")
    _escrever_serie(series_dir, "002_UCR_Anomaly_b_40_60_65.txt")

    manifest = preparar_dataset(ucr_source, processed_dir=tmp_path / "processed_ucr", limit=1)

    assert len(manifest) == 1
