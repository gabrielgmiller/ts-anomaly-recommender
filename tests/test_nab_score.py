import pandas as pd
import pytest

from src.nab_score import calcular_nab_score, carregar_perfis


@pytest.fixture
def serie_com_uma_janela():
    timestamps = list(pd.date_range("2020-01-01", periods=100, freq="h"))
    # Janela de anomalia entre os pontos 50 e 55 (inclusive).
    windows = [(timestamps[50], timestamps[55])]
    return timestamps, windows


def test_perfis_oficiais_estao_disponiveis():
    perfis = carregar_perfis()
    assert set(perfis) == {"standard", "reward_low_FP_rate", "reward_low_FN_rate"}
    assert perfis["standard"]["CostMatrix"]["fnWeight"] == 1.0
    assert perfis["reward_low_FN_rate"]["CostMatrix"]["fnWeight"] == 2.0


def test_deteccao_nula_tem_score_normalizado_zero(serie_com_uma_janela):
    timestamps, windows = serie_com_uma_janela
    decisao = [False] * len(timestamps)

    resultado = calcular_nab_score(timestamps, decisao, windows, "serie_teste")

    assert resultado["score_bruto"] == pytest.approx(resultado["score_nulo"])
    assert resultado["score_normalizado"] == pytest.approx(0.0, abs=1e-6)


def test_deteccao_perfeita_tem_score_normalizado_cem(serie_com_uma_janela):
    timestamps, windows = serie_com_uma_janela
    inicio, fim = windows[0]
    decisao = [inicio <= t <= fim for t in timestamps]

    resultado = calcular_nab_score(timestamps, decisao, windows, "serie_teste")

    assert resultado["score_normalizado"] == pytest.approx(100.0, abs=1e-6)


def test_falsos_positivos_generalizados_penalizam_o_score(serie_com_uma_janela):
    timestamps, windows = serie_com_uma_janela
    tudo_marcado = [True] * len(timestamps)  # marca a janela certa + 94 falsos positivos

    resultado = calcular_nab_score(timestamps, tudo_marcado, windows, "serie_teste")

    # Detecta a janela (TP), mas com tantos falsos positivos que fica pior
    # que "não detectar nada".
    assert resultado["score_normalizado"] < 0.0


def test_perfil_reward_low_fn_pune_falso_negativo_mais_que_o_standard(serie_com_uma_janela):
    timestamps, windows = serie_com_uma_janela
    decisao = [False] * len(timestamps)  # não detecta a janela = 1 falso negativo

    padrao = calcular_nab_score(timestamps, decisao, windows, "s", perfil="standard")
    baixo_fn = calcular_nab_score(timestamps, decisao, windows, "s", perfil="reward_low_FN_rate")

    # Ambos são a "detecção nula" dentro do próprio perfil, então o score
    # normalizado é 0 nos dois — o que muda é o score bruto (mais negativo
    # no perfil que pune mais o falso negativo).
    assert baixo_fn["score_bruto"] < padrao["score_bruto"]


def test_perfil_desconhecido_gera_erro_claro(serie_com_uma_janela):
    timestamps, windows = serie_com_uma_janela
    with pytest.raises(ValueError, match="Perfil desconhecido"):
        calcular_nab_score(timestamps, [False] * len(timestamps), windows, "s", perfil="xyz")
