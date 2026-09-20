import numpy as np
import pandas as pd
import pytest

from src.feature_extraction import (
    CaracteristicasSerie,
    extrair_caracteristicas,
    inferir_periodo_sazonal,
)


def _serie_diaria(n_dias=10, pontos_por_dia=24, tendencia=0.0, ruido=0.1, seed=0):
    rng = np.random.default_rng(seed)
    n = n_dias * pontos_por_dia
    t = pd.date_range("2020-01-01", periods=n, freq="h")
    sazonal = np.sin(2 * np.pi * np.arange(n) / pontos_por_dia)
    valores = tendencia * np.arange(n) / n + sazonal + rng.normal(0, ruido, n)
    return pd.DataFrame({"timestamp": t, "value": valores, "anomalia_real": False})


def test_inferir_periodo_sazonal_a_partir_do_intervalo_horario():
    timestamps = pd.date_range("2020-01-01", periods=48, freq="h")
    assert inferir_periodo_sazonal(pd.Series(timestamps)) == 24


def test_inferir_periodo_sazonal_com_menos_de_duas_observacoes_retorna_none():
    assert inferir_periodo_sazonal(pd.Series([pd.Timestamp("2020-01-01")])) is None


def test_extrair_caracteristicas_detecta_sazonalidade_forte_e_pouca_tendencia():
    serie = _serie_diaria(n_dias=14, pontos_por_dia=24, tendencia=0.0, ruido=0.05)

    resultado = extrair_caracteristicas(serie)

    assert isinstance(resultado, CaracteristicasSerie)
    assert resultado.periodo_sazonal_inferido == 24
    assert resultado.forca_sazonalidade > 0.8
    assert resultado.forca_tendencia < 0.3
    assert resultado.aviso is None


def test_extrair_caracteristicas_com_tendencia_forte_reflete_no_forca_tendencia():
    serie = _serie_diaria(n_dias=14, pontos_por_dia=24, tendencia=50.0, ruido=0.05)

    resultado = extrair_caracteristicas(serie)

    assert resultado.forca_tendencia > 0.8


def test_extrair_caracteristicas_serie_curta_demais_para_stl_gera_aviso():
    t = pd.date_range("2020-01-01", periods=10, freq="h")
    serie = pd.DataFrame({"timestamp": t, "value": range(10), "anomalia_real": False})

    resultado = extrair_caracteristicas(serie)

    assert resultado.aviso is not None
    assert np.isnan(resultado.forca_tendencia)


def test_extrair_caracteristicas_rejeita_series_muito_curtas():
    serie = pd.DataFrame(
        {"timestamp": pd.date_range("2020-01-01", periods=2, freq="h"), "value": [1, 2]}
    )
    with pytest.raises(ValueError, match="ao menos 4 observações"):
        extrair_caracteristicas(serie)


def test_extrair_caracteristicas_reporta_taxa_de_anomalia_rotulada():
    serie = _serie_diaria(n_dias=5, pontos_por_dia=24)
    serie.loc[:11, "anomalia_real"] = True  # 12 de 120 pontos

    resultado = extrair_caracteristicas(serie)

    assert resultado.taxa_anomalia_rotulada == pytest.approx(12 / 120)


def test_extrair_caracteristicas_adf_maxlag_pula_busca_por_aic():
    # adf_maxlag=None (default) usa autolag="AIC" (busca); adf_maxlag=N usa
    # defasagem fixa (autolag=None) -- mais barato em séries grandes (UCR),
    # sem exigir o comportamento histórico do NAB (default preservado).
    serie = _serie_diaria(n_dias=10, pontos_por_dia=24)

    com_busca = extrair_caracteristicas(serie)
    com_defasagem_fixa = extrair_caracteristicas(serie, adf_maxlag=5)

    assert not np.isnan(com_busca.adf_pvalor)
    assert not np.isnan(com_defasagem_fixa.adf_pvalor)
    # Não precisa dar o mesmo p-valor (defasagem diferente) -- só confirma
    # que o caminho alternativo roda e devolve um resultado válido.
    assert 0.0 <= com_defasagem_fixa.adf_pvalor <= 1.0
