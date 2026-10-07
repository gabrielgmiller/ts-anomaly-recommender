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


def test_janela_de_um_ponto_gera_erro_claro_em_vez_de_zerodivision():
    timestamps = list(pd.date_range("2020-01-01", periods=100, freq="h"))
    windows = [(timestamps[50], timestamps[50])]
    with pytest.raises(ValueError, match="menos de 2 pontos"):
        calcular_nab_score(timestamps, [False] * 100, windows, "s")


def test_n_probation_absoluto_ignora_o_teto_de_5000_do_nab():
    # n=20000, probation desejado = 8000 pontos (f=0.4). Com probation_percent
    # o Sweeper limita a 0.4*5000 = 2000 pontos, e um FP no ponto 3000 conta;
    # com n_probation=8000 ele fica no probation e não conta.
    n = 20_000
    timestamps = list(pd.date_range("2020-01-01", periods=n, freq="min"))
    windows = [(timestamps[15_000], timestamps[16_000])]
    decisao = [False] * n
    decisao[3_000] = True

    com_teto = calcular_nab_score(timestamps, decisao, windows, "s", probation_percent=0.4)
    sem_teto = calcular_nab_score(timestamps, decisao, windows, "s", n_probation=8_000)

    assert com_teto["score_bruto"] < com_teto["score_nulo"]
    assert sem_teto["score_bruto"] == pytest.approx(sem_teto["score_nulo"])
