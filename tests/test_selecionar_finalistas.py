"""Testes de `selecionar_finalistas.py` (Fase C, selecao de finalistas) com
matrizes sinteticas -- sem depender da rodada real da Etapa 1."""

import numpy as np
import pandas as pd
import pytest

from selecionar_finalistas import (
    candidatos_pos_filtros,
    correlacao_metodos,
    resgatar_por_contribuicao,
    escolher_cotovelo,
    filtrar_redundantes,
    fixar_forma_por_metodo,
    friedman_iman_davenport,
    regret_baselines,
    selecionar_pool,
    taxa_empates,
)

FAMILIAS_TESTE = {"a": "f1", "b": "f1", "c": "f1", "d": "f2", "e": "f3"}


def _matriz():
    # 5 series; "a" vence s1-s3, "d" vence s4, "e" vence s5; "b" e "c" nunca.
    return pd.DataFrame(
        {
            "a": [100, 90, 80, 0, 0],
            "b": [99, 50, 50, 0, 0],
            "c": [0, 0, 0, 0, 0],
            "d": [0, 0, 0, 70, 10],
            "e": [0, 0, 0, 10, 60],
        },
        index=[f"s{i}" for i in range(1, 6)],
        dtype=float,
    )


def test_greedy_cobre_tudo_e_zera_regret():
    res = selecionar_pool(_matriz(), None, eps=5, max_por_familia=2, tamanho=3, familias=FAMILIAS_TESTE)
    assert res.pool == ["a", "d", "e"]
    assert res.curva["cobertura"].iloc[2] == 1.0
    assert res.curva["regret_medio"].iloc[2] == 0.0
    assert (res.curva["regret_medio"].diff().dropna() <= 0).all()


def test_teto_por_familia_e_respeitado():
    res = selecionar_pool(_matriz(), None, eps=5, max_por_familia=1, tamanho=3, familias=FAMILIAS_TESTE,
                          tamanho_curva=5)
    familias = [FAMILIAS_TESTE[m] for m in res.curva["metodo"]]
    assert max(familias.count(f) for f in set(familias)) == 1
    assert len(res.curva) == 3  # f1, f2, f3 -- nada mais elegivel


def test_series_subset_e_candidatos():
    m = _matriz()
    # so s4 e s5: "a" nao cobre nada; oraculo continua sendo o das 5 colunas
    res = selecionar_pool(m, ["s4", "s5"], eps=5, max_por_familia=2, tamanho=2, familias=FAMILIAS_TESTE)
    assert set(res.pool) == {"d", "e"}
    assert res.parametros["n_series"] == 2
    # candidatos restritos: regret continua medido contra o oraculo de todos
    res2 = selecionar_pool(m, None, eps=5, max_por_familia=2, tamanho=1, candidatos=["b"],
                           familias=FAMILIAS_TESTE)
    assert res2.curva["regret_medio"].iloc[0] == pytest.approx(np.mean([1, 40, 30, 70, 60]))


def test_eps_amplia_cobertura():
    m = _matriz()
    estreito = selecionar_pool(m, None, eps=0, max_por_familia=3, tamanho=1, candidatos=["b"], familias=FAMILIAS_TESTE)
    largo = selecionar_pool(m, None, eps=1, max_por_familia=3, tamanho=1, candidatos=["b"], familias=FAMILIAS_TESTE)
    assert estreito.curva["cobertura"].iloc[0] == 0.0
    assert largo.curva["cobertura"].iloc[0] == pytest.approx(0.2)


def test_cotovelo_para_quando_ganho_e_pequeno():
    curva = pd.DataFrame({
        "k": [1, 2, 3, 4],
        "cobertura": [0.5, 1.0, 1.0, 1.0],
        "regret_medio": [20.0, 5.0, 4.9, 4.8],
        "regret_mediano": [10.0, 0.0, 0.0, 0.0],
    })
    k, _ = escolher_cotovelo(curva, faixa=(2, 3), alvo=3)
    assert k == 2


def test_redundancia_elimina_o_de_pior_rank():
    m = _matriz()
    m["b2"] = m["b"] * 0.5  # monotona em b -> rho = 1
    ranks = pd.Series({"a": 1.0, "b": 2.0, "b2": 3.0, "c": 5.0, "d": 3.5, "e": 3.5})
    pares, eliminados = filtrar_redundantes(m[["b", "b2", "e"]], ranks, rho_max=0.95)
    assert eliminados == ["b2"]
    assert pares.iloc[0]["mantido"] == "b"


def test_iman_davenport_bate_com_formula():
    rng = np.random.default_rng(0)
    m = pd.DataFrame(rng.normal(size=(12, 4)) + np.array([0, 0.5, 1, 1.5]), columns=list("wxyz"))
    r = friedman_iman_davenport(m)
    n, k, chi2 = 12, 4, r["chi2_friedman"]
    assert r["f_iman_davenport"] == pytest.approx((n - 1) * chi2 / (n * (k - 1) - chi2))
    # CD de Nemenyi tabelado em Demsar (2006): q_0.05(k=4) = 2.569
    assert r["cd_nemenyi"] == pytest.approx(2.569 * np.sqrt(k * (k + 1) / (6 * n)), rel=1e-3)
    assert r["ranks_medios"].index[0] == "z"


def test_fixar_forma_escolhe_menor_rank_mediano():
    linhas = []
    for s in range(4):
        for forma, score in [("rigido", 10), ("adaptativo", 5), ("fuzzy", 0)]:
            linhas.append({"serie": f"s{s}", "metodo": "m", "forma_limiar": forma, "score_normalizado": score})
    tabela = fixar_forma_por_metodo(pd.DataFrame(linhas))
    assert tabela.loc[tabela["escolhida"], "forma_limiar"].item() == "rigido"


def test_baselines_e_empates():
    m = _matriz()
    b = regret_baselines(m).set_index("baseline")
    assert b.loc["oraculo_do_conjunto", "regret_medio"] == 0
    assert b.loc["single_best_media", "metodo"] == "a"
    assert b.loc["aleatorio_esperanca", "regret_medio"] == pytest.approx((m.max(axis=1) - m.mean(axis=1)).mean())
    assert taxa_empates(m, eps=5)["frac_empate"] == pytest.approx(0.2)  # so s1 (100 vs 99)


def test_redundancia_por_ranks_ignora_dificuldade_da_serie():
    # x e y sobem e descem juntos com a "dificuldade" da serie, mas trocam de
    # posicao relativa: sobre scores rho=1, sobre ranks dentro da serie nao.
    m = pd.DataFrame({"x": [10, 20, 30, 40, 50], "y": [11, 19, 31, 39, 51], "z": [0, 0, 0, 0, 0.0]})
    assert correlacao_metodos(m, "scores").loc["x", "y"] == pytest.approx(1.0)
    assert correlacao_metodos(m, "ranks").loc["x", "y"] < 0


def test_resgate_traz_especialista_que_cobre_serie_descoberta():
    m = _matriz()
    # sobreviventes so cobrem s1-s3 (via "a"); "d" e "e" cobrem s4 e s5
    r = resgatar_por_contribuicao(m, ["a"], ["c", "d", "e"], eps=5)
    assert set(r["metodo"]) == {"d", "e"}
    assert "c" not in set(r["metodo"])  # nao cobre nada novo
    assert resgatar_por_contribuicao(m, ["a", "d", "e"], ["c"], eps=5).empty


def test_candidatos_pos_filtros_respeita_series_subset():
    m = _matriz()
    out = candidatos_pos_filtros(m, ["s4", "s5"], inviaveis=["c"])
    assert "c" not in out["candidatos"]
    assert out["friedman"]["n_blocos"] == 2
