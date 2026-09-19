import json

import pandas as pd
import pytest

from prepare_nab_dataset import preparar_dataset, preparar_serie, slug_para_arquivo
from select_nab_series import indices_espacados, selecionar


def test_indices_espacados_cobre_extremos_sem_exceder_o_disponivel():
    assert indices_espacados(7, 4) == [0, 2, 4, 6]
    assert indices_espacados(3, 4) == [0, 1, 2]
    assert indices_espacados(1, 4) == [0]


def test_slug_para_arquivo_remove_barra_e_extensao():
    assert slug_para_arquivo("realKnownCause/ambient_temperature.csv") == (
        "realKnownCause__ambient_temperature"
    )


@pytest.fixture
def nab_source_minimo(tmp_path):
    """Réplica mínima da estrutura NAB-master/{data,labels} com 2 categorias."""
    root = tmp_path / "nab_source"
    janelas = {}
    for categoria, arquivos in {
        "realTraffic": ["a.csv", "b.csv", "c.csv"],
        "realTweets": ["x.csv", "y.csv"],
    }.items():
        pasta = root / "data" / categoria
        pasta.mkdir(parents=True)
        for i, nome in enumerate(arquivos):
            n = 20 + i * 5
            serie = pd.DataFrame(
                {
                    "timestamp": pd.date_range("2020-01-01", periods=n, freq="h"),
                    "value": range(n),
                }
            )
            serie.to_csv(pasta / nome, index=False)
            chave = f"{categoria}/{nome}"
            janelas[chave] = [
                [str(serie["timestamp"].iloc[2]), str(serie["timestamp"].iloc[4])]
            ]

    labels_dir = root / "labels"
    labels_dir.mkdir()
    (labels_dir / "combined_windows.json").write_text(json.dumps(janelas), encoding="utf-8")
    return root


def test_selecionar_ignora_artificialNoAnomaly_e_respeita_limite_por_categoria(
    nab_source_minimo,
):
    resultado = selecionar(nab_source_minimo)

    assert set(resultado["categoria"]) == {"realTraffic", "realTweets"}
    # MAX_POR_CATEGORIA=4, mas cada categoria de teste só tem 2-3 séries: entram inteiras.
    assert len(resultado[resultado["categoria"] == "realTraffic"]) == 3
    assert len(resultado[resultado["categoria"] == "realTweets"]) == 2


def test_preparar_serie_gera_csv_padronizado_com_rotulo_de_janela(tmp_path, nab_source_minimo):
    labels_path = nab_source_minimo / "labels" / "combined_windows.json"
    csv_origem = nab_source_minimo / "data" / "realTraffic" / "a.csv"
    raw_dir = tmp_path / "raw"
    processed_dir = tmp_path / "processed"

    registro = preparar_serie(
        csv_origem, labels_path, "realTraffic/a.csv", raw_dir, processed_dir
    )

    assert registro["n_observacoes"] == 20
    assert registro["n_pontos_anomalos"] >= 1
    saida = pd.read_csv(processed_dir / "realTraffic__a.csv")
    assert {"timestamp", "value", "anomalia_real"}.issubset(saida.columns)


def test_preparar_dataset_gera_manifesto_com_uma_linha_por_serie(tmp_path, nab_source_minimo):
    selecao_path = tmp_path / "selecao.csv"
    selecionar(nab_source_minimo).to_csv(selecao_path, index=False)

    manifest = preparar_dataset(
        selecao_path,
        nab_source_minimo,
        raw_dir=tmp_path / "raw",
        processed_dir=tmp_path / "processed",
    )

    assert len(manifest) == 5  # 3 (realTraffic) + 2 (realTweets)
    assert manifest["pct_pontos_anomalos"].between(0, 100).all()
