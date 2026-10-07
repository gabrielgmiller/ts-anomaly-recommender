import numpy as np
import pandas as pd
import pytest

from src.alarmes import periodo_refratario, pontos_para_alarmes


def _flags(n, *trechos):
    """Vetor booleano de tamanho n com os trechos [inicio, fim) marcados."""
    flags = np.zeros(n, dtype=bool)
    for inicio, fim in trechos:
        flags[inicio:fim] = True
    return flags


def test_evento_contiguo_vira_um_alarme_no_primeiro_ponto():
    alarmes = pontos_para_alarmes(_flags(100, (40, 60)), frac_refratario=0)
    assert np.flatnonzero(alarmes).tolist() == [40]


def test_frac_zero_so_deduplica_eventos_separados():
    alarmes = pontos_para_alarmes(_flags(100, (10, 15), (17, 20), (90, 91)), frac_refratario=0)
    assert np.flatnonzero(alarmes).tolist() == [10, 17, 90]


def test_refratario_descarta_evento_que_comeca_dentro_dele():
    # n=100, frac=0.1 -> r=10: evento em 15 está a 5 pontos do alarme em 10.
    alarmes = pontos_para_alarmes(_flags(100, (10, 12), (15, 40)), frac_refratario=0.1)
    assert np.flatnonzero(alarmes).tolist() == [10]


def test_refratario_mantem_evento_que_comeca_depois_dele():
    # r=10: ponto 20 está exatamente 10 depois (descartado); 21 já fica fora.
    no_limite = pontos_para_alarmes(_flags(100, (10, 11), (20, 21)), frac_refratario=0.1)
    fora = pontos_para_alarmes(_flags(100, (10, 11), (21, 22)), frac_refratario=0.1)
    assert np.flatnonzero(no_limite).tolist() == [10]
    assert np.flatnonzero(fora).tolist() == [10, 21]


def test_refratario_conta_a_partir_do_ultimo_alarme_emitido():
    # Eventos descartados não reiniciam o refratário.
    alarmes = pontos_para_alarmes(
        _flags(100, (0, 1), (5, 6), (9, 10), (11, 12)), frac_refratario=0.1
    )
    assert np.flatnonzero(alarmes).tolist() == [0, 11]


def test_serie_toda_marcada_vira_um_alarme():
    assert pontos_para_alarmes(np.ones(50, dtype=bool)).sum() == 1


def test_sem_flags_e_vetor_vazio():
    assert not pontos_para_alarmes(np.zeros(30, dtype=bool)).any()
    assert pontos_para_alarmes(np.array([], dtype=bool)).size == 0


def test_alarmes_sao_subconjunto_dos_pontos_marcados():
    rng = np.random.default_rng(0)
    flags = rng.random(1000) < 0.2
    alarmes = pontos_para_alarmes(flags, frac_refratario=0.01)
    assert alarmes.shape == flags.shape
    assert not (alarmes & ~flags).any()
    assert 0 < alarmes.sum() <= flags.sum()


def test_aceita_pandas_series():
    flags = pd.Series([False, True, True, False, True], index=list("abcde"))
    assert pontos_para_alarmes(flags, frac_refratario=0).tolist() == [
        False, True, False, False, True,
    ]


def test_periodo_refratario_e_round_de_frac_vezes_n():
    assert periodo_refratario(30066, 0.01) == 301
    assert periodo_refratario(1000, 0.005) == 5
    assert periodo_refratario(1000, 0) == 0


@pytest.mark.parametrize("frac", [-0.1, 1.0, 2.0])
def test_frac_refratario_invalido_gera_erro(frac):
    with pytest.raises(ValueError, match="frac_refratario"):
        pontos_para_alarmes(np.zeros(10, dtype=bool), frac_refratario=frac)
