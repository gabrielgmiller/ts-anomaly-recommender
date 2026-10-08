import pandas as pd

from piloto_alarmes import _alocacao_proporcional, amostrar_ucr, tabela_comparacao, tipo_ucr


def test_tipo_ucr_pelo_prefixo_do_nome():
    assert tipo_ucr("DISTORTED1sddb40") == "DISTORTED"
    assert tipo_ucr("NOISE1sddb40") == "NOISE"
    assert tipo_ucr("ECG3") == "original"


def test_alocacao_proporcional_soma_o_total_e_cobre_todo_estrato():
    tamanhos = pd.Series({"original": 142, "DISTORTED": 92, "NOISE": 16})
    alocacao = _alocacao_proporcional(tamanhos, 20)
    assert sum(alocacao.values()) == 20
    assert alocacao == {"original": 12, "DISTORTED": 7, "NOISE": 1}


def test_amostrar_ucr_e_deterministica_com_seed():
    manifesto = pd.DataFrame(
        {"slug": [f"{i:03d}_x" for i in range(30)],
         "nome_serie": ["DISTORTEDa"] * 10 + ["NOISEb"] * 5 + ["c"] * 15}
    )
    a = amostrar_ucr(manifesto, 6, seed=1)
    b = amostrar_ucr(manifesto, 6, seed=1)
    assert a["slug"].tolist() == b["slug"].tolist()
    assert set(a["estrato"]) == {"DISTORTED", "NOISE", "original"}


def test_tabela_comparacao_conta_informativas_e_troca_de_vencedor():
    linhas = []
    for config, scores in [("atual", {"a": -50.0, "b": -10.0}), ("frac=0", {"a": 40.0, "b": 5.0})]:
        for metodo, score in scores.items():
            linhas.append({
                "fonte": "UCR", "forma_limiar": "rigido", "config": config, "serie": "s1",
                "metodo": metodo, "score_normalizado": score, "n_alarmes": 3,
            })
    tabela = tabela_comparacao(pd.DataFrame(linhas), ["atual", "frac=0"]).set_index("config")

    assert tabela.loc["atual", "n_series_melhor_gt0"] == 0
    assert tabela.loc["frac=0", "n_series_melhor_gt0"] == 1
    # vencedor efetivo: "nulo" -> "a"
    assert tabela.loc["frac=0", "n_vencedor_mudou"] == 1
    assert tabela.loc["frac=0", "mediana_score_vencedor"] == 40.0
