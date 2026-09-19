"""Testes de `comparar_metodos.py` (Fase C) com matrizes sintéticas
série x método -- sem depender da rodada real da Etapa 1."""

import json

import numpy as np
import pandas as pd
import pytest

from comparar_metodos import (
    calcular_ranks_medios,
    comparar_forma_limiar,
    main,
    montar_matriz_serie_metodo,
)

METODOS = ["m1", "m2", "m3", "m4", "m5"]


def _nab_scores_sintetico(matriz: pd.DataFrame, forma_limiar: str, com_erro: bool = False) -> pd.DataFrame:
    linhas = []
    for serie, valores in matriz.iterrows():
        for metodo, score in valores.items():
            linhas.append(
                {
                    "serie": serie,
                    "categoria": "sintetica",
                    "metodo": metodo,
                    "forma_limiar": forma_limiar,
                    "score_normalizado": score,
                    "erro": None,
                }
            )
    df = pd.DataFrame(linhas)
    df["erro"] = df["erro"].astype(object)
    if com_erro:
        df.loc[0, "erro"] = "falha simulada"
    return df


def _matriz_significativa(n_series: int = 15, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    offsets = np.array([40, 30, 20, 10, 0])
    valores = offsets + rng.uniform(0, 2, size=(n_series, len(METODOS)))
    return pd.DataFrame(valores, columns=METODOS, index=[f"serie_{i}" for i in range(n_series)])


def _matriz_nao_significativa(n_series: int = 15, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    valores = rng.standard_normal(size=(n_series, len(METODOS)))
    return pd.DataFrame(valores, columns=METODOS, index=[f"serie_{i}" for i in range(n_series)])


def test_montar_matriz_serie_metodo_ok():
    matriz = _matriz_significativa()
    nab_scores = _nab_scores_sintetico(matriz, "rigido")
    resultado = montar_matriz_serie_metodo(nab_scores, "rigido")
    assert resultado.shape == matriz.shape
    assert set(resultado.columns) == set(METODOS)


def test_montar_matriz_serie_metodo_com_erro_levanta():
    matriz = _matriz_significativa()
    nab_scores = _nab_scores_sintetico(matriz, "rigido", com_erro=True)
    with pytest.raises(ValueError, match="erro registrado"):
        montar_matriz_serie_metodo(nab_scores, "rigido")


def test_montar_matriz_serie_metodo_com_faltante_levanta():
    matriz = _matriz_significativa()
    nab_scores = _nab_scores_sintetico(matriz, "rigido")
    nab_scores = nab_scores.drop(index=0)  # remove uma linha (serie_0, m1)
    with pytest.raises(ValueError, match="faltante"):
        montar_matriz_serie_metodo(nab_scores, "rigido")


def test_calcular_ranks_medios_ordena_pelo_melhor():
    matriz = _matriz_significativa()
    ranks = calcular_ranks_medios(matriz)
    # offsets = m1:40 > m2:30 > m3:20 > m4:10 > m5:0 -> m1 deve ter o menor rank medio
    assert list(ranks.index) == ["m1", "m2", "m3", "m4", "m5"]
    assert ranks.iloc[0] < ranks.iloc[-1]


def test_comparar_forma_limiar_significativo_gera_nemenyi_e_figura(tmp_path):
    matriz = _matriz_significativa()
    nab_scores = _nab_scores_sintetico(matriz, "rigido")
    resumo = comparar_forma_limiar(nab_scores, "rigido", tmp_path)

    assert resumo["significativo"] is True
    assert resumo["nemenyi_executado"] is True
    assert resumo["n_series"] == 15
    assert resumo["n_metodos"] == 5

    assert (tmp_path / "tabelas" / "ranks_medios_rigido.csv").exists()
    assert (tmp_path / "tabelas" / "nemenyi_rigido.csv").exists()
    assert (tmp_path / "figuras" / "diagrama_diferenca_critica_rigido.png").exists()

    nemenyi = pd.read_csv(tmp_path / "tabelas" / "nemenyi_rigido.csv", index_col=0)
    assert nemenyi.shape == (5, 5)
    assert set(nemenyi.columns) == set(METODOS)
    # matriz de p-values deve ser simetrica e ter diagonal 1
    assert np.allclose(nemenyi.to_numpy(), nemenyi.to_numpy().T, atol=1e-8)
    assert np.allclose(np.diag(nemenyi.reindex(index=METODOS, columns=METODOS).to_numpy()), 1.0)


def test_comparar_forma_limiar_nao_significativo_nao_gera_nemenyi(tmp_path):
    matriz = _matriz_nao_significativa()
    nab_scores = _nab_scores_sintetico(matriz, "adaptativo")
    resumo = comparar_forma_limiar(nab_scores, "adaptativo", tmp_path)

    assert resumo["significativo"] is False
    assert resumo["nemenyi_executado"] is False
    assert not (tmp_path / "tabelas" / "nemenyi_adaptativo.csv").exists()
    assert not (tmp_path / "figuras" / "diagrama_diferenca_critica_adaptativo.png").exists()
    assert (tmp_path / "tabelas" / "ranks_medios_adaptativo.csv").exists()


def test_main_ponta_a_ponta(tmp_path, monkeypatch):
    partes = []
    for forma, matriz_fn in [
        ("rigido", _matriz_significativa),
        ("adaptativo", _matriz_nao_significativa),
        ("fuzzy", _matriz_significativa),
    ]:
        partes.append(_nab_scores_sintetico(matriz_fn(), forma))
    nab_scores = pd.concat(partes, ignore_index=True)

    entrada = tmp_path / "nab_scores.csv"
    nab_scores.to_csv(entrada, index=False)
    saida_dir = tmp_path / "comparacao_estatistica"

    monkeypatch.setattr(
        "sys.argv",
        ["comparar_metodos.py", "--nab-scores", str(entrada), "--saida", str(saida_dir)],
    )
    main()

    resumo = json.loads((saida_dir / "friedman_resumo.json").read_text(encoding="utf-8"))
    assert resumo["nivel_significancia"] == 0.05
    formas_no_resumo = {item["forma_limiar"] for item in resumo["formas"]}
    assert formas_no_resumo == {"rigido", "adaptativo", "fuzzy"}

    significancia_por_forma = {item["forma_limiar"]: item["significativo"] for item in resumo["formas"]}
    assert significancia_por_forma["rigido"] is True
    assert significancia_por_forma["fuzzy"] is True
    assert significancia_por_forma["adaptativo"] is False

    assert (saida_dir / "tabelas" / "nemenyi_rigido.csv").exists()
    assert (saida_dir / "tabelas" / "nemenyi_fuzzy.csv").exists()
    assert not (saida_dir / "tabelas" / "nemenyi_adaptativo.csv").exists()
