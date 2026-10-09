"""Testes de `treinar_meta_aprendiz.py` com tabelas sintéticas pequenas —
sem depender dos arquivos reais (`data/processed/meta_features.csv` etc.)."""

import numpy as np
import pandas as pd

from treinar_meta_aprendiz import (
    COLUNAS_FEATURES,
    carregar_meta_features,
    carregar_vencedores,
    montar_dataset,
    grupos_do_dataset,
    treinar_e_avaliar,
    validar_por_grupo,
)


def _escrever_meta_features(pasta, nome_arquivo, coluna_origem, slugs, seed=0):
    rng = np.random.default_rng(seed)
    n = len(slugs)
    tabela = pd.DataFrame(
        {
            "slug": slugs,
            coluna_origem: [f"origem_{i}" for i in range(n)],
            "n_observacoes": rng.integers(100, 1000, n),
            "periodo_sazonal_inferido": rng.integers(2, 50, n),
            "forca_tendencia": rng.uniform(0, 1, n),
            "forca_sazonalidade": rng.uniform(0, 1, n),
            "ruido_desvio_padrao": rng.uniform(0, 5, n),
            "acf1": rng.uniform(-1, 1, n),
            "adf_estatistica": rng.uniform(-5, 0, n),
            "adf_pvalor": rng.uniform(0, 1, n),
            "estacionaria": rng.integers(0, 2, n).astype(bool),
            "taxa_anomalia_rotulada": rng.uniform(0, 0.2, n),
            "aviso": None,
        }
    )
    caminho = pasta / nome_arquivo
    tabela.to_csv(caminho, index=False)
    return caminho


def _escrever_vencedores(pasta, nome_arquivo, slugs, metodos, seed=0):
    rng = np.random.default_rng(seed)
    linhas = []
    for slug in slugs:
        for forma in ["rigido", "adaptativo", "fuzzy"]:
            linhas.append(
                {
                    "serie": slug,
                    "categoria": "teste",
                    "forma_limiar": forma,
                    "metodo_vencedor": rng.choice(metodos),
                    "score_vencedor": rng.uniform(0, 100),
                    "metodo_2o": rng.choice(metodos),
                    "margem_2o": rng.uniform(0, 10),
                }
            )
    caminho = pasta / nome_arquivo
    pd.DataFrame(linhas).to_csv(caminho, index=False)
    return caminho


METODOS_SINTETICOS = ["zscore", "iqr", "grubbs", "svm"]


def test_carregar_meta_features_combina_nab_e_ucr_com_origem(tmp_path):
    nab_path = _escrever_meta_features(tmp_path, "nab.csv", "categoria", ["a", "b"], seed=0)
    ucr_path = _escrever_meta_features(tmp_path, "ucr.csv", "nome_serie", ["c", "d", "e"], seed=1)

    combinado = carregar_meta_features(nab_path, ucr_path)

    assert len(combinado) == 5
    assert list(combinado[combinado["slug"].isin(["a", "b"])]["origem_ucr"]) == [0, 0]
    assert list(combinado[combinado["slug"].isin(["c", "d", "e"])]["origem_ucr"]) == [1, 1, 1]
    assert set(COLUNAS_FEATURES).issubset(set(combinado.columns) | {"origem_ucr"})


def test_montar_dataset_so_inclui_series_com_vencedor(tmp_path):
    nab_path = _escrever_meta_features(tmp_path, "nab.csv", "categoria", ["a", "b", "c"], seed=0)
    ucr_path = _escrever_meta_features(tmp_path, "ucr.csv", "nome_serie", [], seed=1)
    meta_features = carregar_meta_features(nab_path, ucr_path)

    # "c" nao tem vencedor (ex.: janela degenerada) -- nao deve aparecer no dataset.
    vencedores = pd.DataFrame(
        {"serie": ["a", "b"], "metodo_vencedor": ["zscore", "iqr"], "score_vencedor": [10.0, 5.0]}
    )

    X, y, slugs = montar_dataset(meta_features, vencedores)

    assert len(X) == 2
    assert set(slugs) == {"a", "b"}
    assert list(X.columns) == COLUNAS_FEATURES
    assert "taxa_anomalia_rotulada" not in X.columns


def test_montar_dataset_descarta_series_nao_informativas(tmp_path):
    nab_path = _escrever_meta_features(tmp_path, "nab.csv", "categoria", ["a", "b"], seed=0)
    ucr_path = _escrever_meta_features(tmp_path, "ucr.csv", "nome_serie", [], seed=1)
    meta_features = carregar_meta_features(nab_path, ucr_path)
    vencedores = pd.DataFrame(
        {"serie": ["a", "b"], "metodo_vencedor": ["zscore", "iqr"], "score_vencedor": [10.0, -3.0]}
    )

    _, _, slugs = montar_dataset(meta_features, vencedores)
    assert list(slugs) == ["a"]
    _, _, slugs_todas = montar_dataset(meta_features, vencedores, so_informativas=False)
    assert set(slugs_todas) == {"a", "b"}


def test_validar_por_grupo_devolve_uma_previsao_por_serie(tmp_path):
    nab_path = _escrever_meta_features(
        tmp_path, "nab.csv", "categoria", [f"s{i}" for i in range(20)], seed=0
    )
    ucr_path = _escrever_meta_features(tmp_path, "ucr.csv", "nome_serie", [], seed=1)
    meta_features = carregar_meta_features(nab_path, ucr_path)

    rng = np.random.default_rng(0)
    vencedores = pd.DataFrame(
        {
            "serie": [f"s{i}" for i in range(20)],
            "metodo_vencedor": rng.choice(METODOS_SINTETICOS, 20),
            "score_vencedor": 1.0,
        }
    )
    X, y, slugs = montar_dataset(meta_features, vencedores)

    y_pred, y_maioria = validar_por_grupo(X, y, grupos_do_dataset(X, slugs))

    assert len(y_pred) == len(y) == len(y_maioria)
    assert all(p in METODOS_SINTETICOS for p in y_pred)


def test_validar_por_grupo_nunca_treina_com_a_gemea():
    # Duas séries UCR gêmeas com rótulo raro: se a gêmea ficasse no treino,
    # a classe majoritária do fold não seria sempre "comum".
    # 3 variantes "raro" (DISTORTED/NOISE/original) e 2 séries "comum".
    # LOSO: o treino de cada "raro" tem 2 "raro" e 2 "comum".
    # LOGO: as 3 saem juntas, o treino só tem "comum".
    X = pd.DataFrame({c: np.zeros(5) for c in COLUNAS_FEATURES})
    X["origem_ucr"] = 1
    slugs = pd.Series(["001_DISTORTEDx", "002_NOISEx", "101_x", "003_y", "004_z"])
    y = pd.Series(["raro", "raro", "raro", "comum", "comum"])
    g = grupos_do_dataset(X, slugs)
    assert len(set(g[:3])) == 1
    _, y_maioria = validar_por_grupo(X, y, g)
    assert list(y_maioria[:3]) == ["comum"] * 3


def test_treinar_e_avaliar_gera_arquivos_de_saida(tmp_path):
    slugs = [f"s{i}" for i in range(15)]
    nab_path = _escrever_meta_features(tmp_path, "nab.csv", "categoria", slugs, seed=0)
    ucr_path = _escrever_meta_features(tmp_path, "ucr.csv", "nome_serie", [], seed=1)
    meta_features = carregar_meta_features(nab_path, ucr_path)

    rng = np.random.default_rng(0)
    vencedores_path = _escrever_vencedores(tmp_path, "vencedores.csv", slugs, METODOS_SINTETICOS)
    vencedores = carregar_vencedores(vencedores_path, vencedores_path, "rigido")
    # carregar_vencedores concatena nab+ucr; passar o mesmo arquivo duas vezes
    # duplica linhas -- pega só a metade (equivalente a só a fonte NAB aqui).
    vencedores = vencedores.drop_duplicates(subset=["serie"])

    saida_dir = tmp_path / "saida"
    resumo = treinar_e_avaliar("rigido", meta_features, vencedores, saida_dir)

    assert resumo["n_series"] == 15
    assert (saida_dir / "rigido" / "relatorio_classificacao.json").exists()
    assert (saida_dir / "rigido" / "matriz_confusao.csv").exists()
    assert (saida_dir / "rigido" / "importancia_features.csv").exists()
    assert (saida_dir / "rigido" / "resumo.json").exists()
    assert 0.0 <= resumo["acuracia"] <= 1.0
    assert 0.0 <= resumo["acuracia_maioria"] <= 1.0
    assert (saida_dir / "rigido" / "previsoes.csv").exists()
