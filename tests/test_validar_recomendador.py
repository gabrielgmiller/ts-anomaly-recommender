import numpy as np
import pandas as pd

import validar_recomendador as vr
from src.feature_extraction import COLUNAS_PERFIL
from src.recomendador import FORMAS, BaseConhecimento

METODOS = ["zscore", "iqr", "cusum", "lof", "knn", "pca", "gmm", "kmeans"]


def _base_com_gemeas(n_bases=6, seed=0):
    """n_bases séries-base do UCR, cada uma com a variante original e a
    DISTORTED -- perfis e scores quase idênticos entre as gêmeas."""
    rng = np.random.default_rng(seed)
    perfis, linhas = [], []
    for b in range(n_bases):
        perfil = rng.normal(size=len(COLUNAS_PERFIL))
        scores = rng.normal(0, 30, size=(len(METODOS), len(FORMAS)))
        for prefixo, idx in [("", 100 + b), ("DISTORTED", b + 1)]:
            slug = f"{idx:03d}_{prefixo}serie{chr(65 + b)}"
            perfis.append(pd.Series(perfil + rng.normal(0, 1e-3, len(perfil)), index=COLUNAS_PERFIL, name=slug))
            for i, m in enumerate(METODOS):
                for j, f in enumerate(FORMAS):
                    linhas.append({"serie": slug, "origem": "UCR", "metodo": m, "forma_limiar": f,
                                   "score_normalizado": scores[i, j] + rng.normal(0, 1e-3)})
    return BaseConhecimento(pd.DataFrame(perfis), pd.DataFrame(linhas))


def test_vizinhos_fora_do_grupo_remove_o_grupo_inteiro():
    g = np.array(["a", "a", "b", "c", "b"])
    indices = np.array([0, 1, 2, 3, 4])
    ordem = np.array([4, 0, 3, 1, 2])
    assert vr.vizinhos_fora_do_grupo(ordem, indices, g, "b").tolist() == [0, 3, 1]


def test_grupo_base_tira_a_gemea_do_treino_e_serie_nao():
    base = _base_com_gemeas()
    rng = np.random.default_rng(0)
    _, por_grupo = vr.avaliar(base, "todas", rng, agrupamento="base")
    _, por_serie = vr.avaliar(base, "todas", rng, agrupamento="serie")
    assert (por_grupo["n_treino"] == len(base) - 2).all()
    assert (por_serie["n_treino"] == len(base) - 1).all()


def test_loso_com_gemeas_e_otimista_em_relacao_ao_logo():
    # Com a gêmea no treino, o 1-NN acerta a ordem quase perfeitamente.
    base = _base_com_gemeas(n_bases=8)
    rng = np.random.default_rng(0)
    res_grupo, _ = vr.avaliar(base, "todas", rng, agrupamento="base")
    res_serie, _ = vr.avaliar(base, "todas", rng, agrupamento="serie")
    knn = lambda d: d[d["abordagem"] == "recomendador_knn"]["spearman"].mean()  # noqa: E731
    assert knn(res_serie) > knn(res_grupo)


def test_config_final_registra_agrupamento():
    final = vr.config_final(_base_com_gemeas(), "todas", "base")
    assert final["agrupamento"] == "base"
    assert final["n_grupos_base"] == 6


def test_testes_pareados_por_grupo_usa_um_par_por_grupo():
    base = _base_com_gemeas(n_bases=8)
    por_serie, _ = vr.avaliar(base, "todas", np.random.default_rng(0), agrupamento="base")
    por_serie_simples = vr.testes_pareados(por_serie)
    por_grupo = vr.testes_pareados(por_serie, vr.grupo_por_serie(por_serie, "base"))
    assert (por_serie_simples["n"] == 16).all()
    assert (por_grupo["n"] == 8).all()


def test_unidade_independente_nunca_e_a_serie():
    assert vr.unidade_independente("serie") == "base"
    assert vr.unidade_independente("base") == "base"
    assert vr.unidade_independente("familia") == "familia"
