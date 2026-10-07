"""Testes do recomendador por similaridade (src/recomendador.py), do perfil
(src/feature_extraction.extrair_perfil) e das metricas de
validar_recomendador.py, com dados sinteticos."""

import numpy as np
import pandas as pd
import pytest

from src.feature_extraction import COLUNAS_PERFIL, extrair_perfil
from src.recomendador import FORMAS, BaseConhecimento, RecomendadorSimilaridade, ordem_por_rank_esperado
from validar_recomendador import metricas_ordens

METODOS = ["m_a", "m_b", "m_c"]


def _base(n_por_grupo=4):
    """Dois grupos de series com perfis bem separados: no grupo 'liso'
    vence m_a (forma rigido); no grupo 'aspero' vence m_c (forma fuzzy)."""
    rng = np.random.default_rng(0)
    perfis, linhas = [], []
    for g, (centro, vencedor, forma_v) in enumerate([(0.0, "m_a", "rigido"), (10.0, "m_c", "fuzzy")]):
        for i in range(n_por_grupo):
            s = f"g{g}_s{i}"
            perfis.append(pd.Series(centro + rng.normal(0, 0.1, len(COLUNAS_PERFIL)), index=COLUNAS_PERFIL, name=s))
            for m in METODOS:
                for f in FORMAS:
                    score = 50.0 if (m, f) == (vencedor, forma_v) else rng.uniform(-20, 10)
                    linhas.append({"serie": s, "metodo": m, "forma_limiar": f, "score_normalizado": score,
                                   "tempo_deteccao_s": 0.1, "origem": "SINT"})
    return BaseConhecimento(pd.DataFrame(perfis), pd.DataFrame(linhas))


def test_perfil_invariante_a_escala_e_sem_nan():
    rng = np.random.default_rng(1)
    x = np.sin(np.arange(2000) / 20) + rng.normal(0, 0.1, 2000)
    p1, p2 = extrair_perfil(x), extrair_perfil(1000 * x + 7)
    assert list(p1) == COLUNAS_PERFIL
    for c in COLUNAS_PERFIL:
        assert p1[c] == pytest.approx(p2[c], rel=1e-6, abs=1e-9), c
    constante = extrair_perfil(np.ones(100))
    assert all(np.isfinite(v) for v in constante.values())


def test_recomenda_o_vencedor_do_grupo_parecido():
    base = _base()
    rec = RecomendadorSimilaridade(k_vizinhos=3).ajustar(base)
    alvo = base.perfis.loc["g1_s0"].to_dict()
    tab = rec.recomendar(alvo, n=None, excluir=["g1_s0"])
    assert len(tab) == len(METODOS)  # lista completa, um metodo por linha
    assert tab.iloc[0][["metodo", "forma_limiar"]].tolist() == ["m_c", "fuzzy"]
    assert tab["frac_vizinhos_quase_otimo"].iloc[0] == pytest.approx(1.0)
    assert set(tab["vizinhos_mais_favoraveis"].iloc[0].split("; ")) <= {f"g1_s{i}" for i in range(1, 4)}
    assert rec.recomendar(alvo, n=2, excluir=["g1_s0"]).shape[0] == 2


def test_adicionar_serie_cresce_a_base_sem_retreino():
    base = _base()
    rec = RecomendadorSimilaridade(k_vizinhos=1).ajustar(base)
    perfil_novo = {c: 100.0 for c in COLUNAS_PERFIL}  # longe de todas
    desempenho = pd.DataFrame([{"metodo": m, "forma_limiar": f, "score_normalizado": 90.0 if m == "m_b" else 0.0,
                                "tempo_deteccao_s": 0.1, "origem": "SINT"} for m in METODOS for f in FORMAS])
    rec.adicionar("nova", perfil_novo, desempenho)
    assert len(rec.base) == 9
    assert rec.recomendar({c: 99.0 for c in COLUNAS_PERFIL}, n=1)["metodo"].item() == "m_b"


def test_ordem_um_metodo_por_posicao_na_melhor_forma():
    esperado = np.array([5.0, 1.0, 9.0,   2.0, 3.0, 4.0])  # m0: melhor forma 1; m1: forma 0
    ordem, rank = ordem_por_rank_esperado(esperado, 2)
    assert ordem.tolist() == [1, 3]
    assert rank.tolist() == [1.0, 2.0]


def test_metricas_regret_e_acerto():
    S = np.array([[10.0, 0.0, 50.0, -500.0, 48.0, 1.0]])  # 2 metodos x 3 formas
    U = np.clip(S, -100, 100)
    m = metricas_ordens(0, np.array([[3, 2]]), S, U, 2)  # 1o: opcao 3 (-500), 2o: opcao 2 (50)
    assert m["regret"][0].tolist() == [150.0, 0.0]  # U truncado em -100
    assert m["acerto"][0].tolist() == [False, True]
    assert m["spearman"][0] == pytest.approx(-1.0)  # previu m1 antes de m0; real: m0 (50) > m1 (48)
