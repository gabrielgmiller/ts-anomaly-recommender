import numpy as np
import pytest

from src.ucr_loader import carregar_serie_ucr, parse_nome_arquivo_ucr


def _escrever_serie_ucr(tmp_path, nome_arquivo, valores):
    caminho = tmp_path / nome_arquivo
    np.savetxt(caminho, valores)
    return caminho


def test_parse_nome_arquivo_ucr_extrai_metadados():
    meta = parse_nome_arquivo_ucr(
        "001_UCR_Anomaly_DISTORTED1sddb40_35000_52000_52620.txt"
    )
    assert meta.indice == "001"
    assert meta.nome == "DISTORTED1sddb40"
    assert meta.slug == "001_DISTORTED1sddb40"
    assert meta.fim_treino == 35000
    assert meta.inicio_anomalia == 52000
    assert meta.fim_anomalia == 52620


def test_parse_nome_arquivo_ucr_rejeita_nome_fora_do_padrao():
    with pytest.raises(ValueError, match="fora do padrão"):
        parse_nome_arquivo_ucr("serie_qualquer.csv")


def test_carregar_serie_ucr_marca_janela_e_expoe_fim_treino(tmp_path):
    valores = np.arange(20, dtype=float)
    caminho = _escrever_serie_ucr(tmp_path, "001_UCR_Anomaly_teste_10_15_17.txt", valores)

    dataframe, metadados = carregar_serie_ucr(caminho)

    assert list(dataframe.columns) == ["timestamp", "value", "anomalia_real"]
    assert len(dataframe) == 20
    assert dataframe["value"].tolist() == valores.tolist()
    # inicio_anomalia=15, fim_anomalia=17 (1-based, inclusive) -> índices 14..16
    assert dataframe["anomalia_real"].tolist() == (
        [False] * 14 + [True, True, True] + [False] * 3
    )
    assert metadados.fim_treino == 10


def test_carregar_serie_ucr_rejeita_janela_fora_do_intervalo(tmp_path):
    valores = np.arange(10, dtype=float)
    caminho = _escrever_serie_ucr(tmp_path, "001_UCR_Anomaly_teste_5_8_50.txt", valores)

    with pytest.raises(ValueError, match="janela de anomalia"):
        carregar_serie_ucr(caminho)


def test_carregar_serie_ucr_rejeita_fim_treino_fora_do_intervalo(tmp_path):
    valores = np.arange(10, dtype=float)
    caminho = _escrever_serie_ucr(tmp_path, "001_UCR_Anomaly_teste_50_3_5.txt", valores)

    with pytest.raises(ValueError, match="fim_treino"):
        carregar_serie_ucr(caminho)


def test_carregar_serie_ucr_nao_estoura_datetime64_em_serie_grande(tmp_path):
    # Regressão: FREQ_SINTETICA="D" (1 dia/ponto) estourava o intervalo
    # representável por datetime64[ns] (~1677-2262) em séries com muitos
    # pontos — a maior do UCR real tem ~900 mil. 950_000 dias a partir de
    # qualquer época facilmente passa de 2262.
    n = 950_000
    valores = np.zeros(n, dtype=float)
    caminho = _escrever_serie_ucr(tmp_path, f"001_UCR_Anomaly_teste_{n}_10_20.txt", valores)

    dataframe, metadados = carregar_serie_ucr(caminho)

    assert len(dataframe) == n
    assert metadados.fim_treino == n


def test_carregar_serie_ucr_real_do_arquivo_de_exemplo():
    caminho = (
        "data/ucr_anomaly_archive/series/"
        "001_UCR_Anomaly_DISTORTED1sddb40_35000_52000_52620.txt"
    )
    dataframe, metadados = carregar_serie_ucr(caminho)

    assert len(dataframe) == 79795
    assert metadados.fim_treino == 35000
    assert int(dataframe["anomalia_real"].sum()) == 52620 - 52000 + 1


# --- janela de pontuação no padrão NAB (janela_nab_ucr) --------------------

from src.ucr_loader import janela_nab_ucr  # noqa: E402


def test_janela_nab_ucr_tem_10pct_de_n_centrada_na_regiao():
    inicio, fim = janela_nab_ucr(10_000, 5001, 5100)
    assert fim - inicio + 1 == 1000
    assert inicio <= 5001 and fim >= 5100
    centro_regiao = (5001 + 5100) / 2
    assert abs((inicio + fim) / 2 - centro_regiao) <= 0.5


def test_janela_nab_ucr_desloca_na_borda_esquerda():
    assert janela_nab_ucr(10_000, 10, 20) == (1, 1000)


def test_janela_nab_ucr_desloca_na_borda_direita():
    assert janela_nab_ucr(10_000, 9_990, 10_000) == (9_001, 10_000)


def test_janela_nab_ucr_contem_regiao_maior_que_10pct():
    assert janela_nab_ucr(1_000, 200, 499) == (200, 499)


def test_janela_nab_ucr_regiao_de_um_ponto_vira_janela_larga():
    # Caso de 079_DISTORTEDresperation2 (inicio == fim), que quebrava o Sweeper.
    inicio, fim = janela_nab_ucr(30_000, 15_000, 15_000)
    assert fim - inicio + 1 == 3_000
    assert inicio <= 15_000 <= fim


def test_janela_nab_ucr_rejeita_regiao_fora_da_serie():
    with pytest.raises(ValueError, match="fora de"):
        janela_nab_ucr(100, 90, 101)
