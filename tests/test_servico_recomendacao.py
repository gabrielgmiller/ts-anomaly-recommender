"""Testes do serviço da interface (`src/servico_recomendacao.py`) e do
servidor local (`app_recomendador.py`), com uma base sintética pequena."""

import json
import threading
import urllib.request
from http.server import ThreadingHTTPServer

import numpy as np
import pandas as pd
import pytest

from src.feature_extraction import COLUNAS_PERFIL, extrair_perfil
from src.recomendador import FORMAS, BaseConhecimento, RecomendadorSimilaridade
from src.servico_recomendacao import ServicoRecomendacao, reduzir_para_grafico, validar_valores

METODOS = ["zscore", "iqr", "cusum", "lof", "knn", "pca", "gmm", "kmeans"]


def _serie(seed, n=600):
    rng = np.random.default_rng(seed)
    v = np.sin(np.arange(n) / (5 + seed)) + rng.normal(0, 0.2 + 0.05 * seed, n)
    v[400:405] += 6
    return v


@pytest.fixture(scope="module")
def series():
    # 4 séries-base do UCR, cada uma com a variante original e a DISTORTED.
    out = {}
    for b in range(4):
        v = _serie(b)
        out[f"{100 + b:03d}_base{chr(65 + b)}"] = v
        out[f"{b + 1:03d}_DISTORTEDbase{chr(65 + b)}"] = v * 1.5 + 2  # mesmo perfil (invariante a escala)
    return out


@pytest.fixture(scope="module")
def servico(series):
    perfis = pd.DataFrame({s: extrair_perfil(v) for s, v in series.items()}).T[COLUNAS_PERFIL]
    rng = np.random.default_rng(0)
    linhas = [
        {"serie": s, "origem": "UCR", "metodo": m, "forma_limiar": f,
         "score_normalizado": float(rng.normal(0, 30)), "tempo_deteccao_s": 0.01}
        for s in series for m in METODOS for f in FORMAS
    ]
    base = BaseConhecimento(perfis, pd.DataFrame(linhas))
    return ServicoRecomendacao(RecomendadorSimilaridade(k_vizinhos=3, peso="distancia").ajustar(base))


def test_validar_valores_descarta_nao_numericos_e_exige_minimo():
    assert len(validar_valores(list(range(60)) + ["x", None, float("nan")])) == 60
    with pytest.raises(ValueError, match="pelo menos"):
        validar_valores([1, 2, 3])
    with pytest.raises(ValueError, match="constante"):
        validar_valores([5.0] * 100)


def test_reduzir_para_grafico_preserva_picos_e_limita_tamanho():
    v = np.zeros(100_000)
    v[54_321] = 99.0
    red = reduzir_para_grafico(v, maximo=1000)
    assert len(red["x"]) <= 1000
    assert 99.0 in red["y"] and 54_321 in red["x"]
    assert reduzir_para_grafico(np.arange(10.0))["x"] == list(range(10))


def test_recomendar_serie_nova_lista_os_metodos(servico):
    r = servico.recomendar(_serie(7))
    assert r["ja_na_base"] is None
    assert len(r["recomendacoes"]) == len(METODOS)
    assert [x["posicao"] for x in r["recomendacoes"]] == list(range(1, len(METODOS) + 1))
    assert len(r["vizinhos"]) == 3


def test_recurso_global_so_quando_a_serie_esta_longe_da_base(servico):
    perto = ServicoRecomendacao(servico.rec, {"q": 0.5, "tau": 1e9})
    longe = ServicoRecomendacao(servico.rec, {"q": 0.5, "tau": 0.0})
    v = _serie(7)
    r_perto, r_longe = perto.recomendar(v), longe.recomendar(v)
    assert r_perto["recurso_global"]["usou"] is False
    assert r_longe["recurso_global"]["usou"] is True
    assert r_perto["recomendacoes"] == servico.recomendar(v)["recomendacoes"]
    # ranking global = ordem pelo rank médio (peso igual) de todas as séries da base
    medio = servico.rec.base.ranks.mean(axis=0).groupby(level="metodo").min().sort_values(kind="stable")
    assert [x["metodo"] for x in r_longe["recomendacoes"]] == list(medio.index)
    assert servico.recomendar(v)["recurso_global"]["usou"] is False  # sem recurso configurado
    forcado = longe.recomendar(v, forcar_vizinhos=True)
    assert forcado["recurso_global"] == {**r_longe["recurso_global"], "usou": False}
    assert forcado["recomendacoes"] == servico.recomendar(v)["recomendacoes"]


def test_mapa_usa_as_mesmas_distancias_do_recomendador(servico):
    r = servico.recomendar(_serie(7))
    pontos = {p["serie"]: p for p in r["mapa"]["pontos"]}
    assert len(pontos) == len(servico.rec.base)
    for v in r["vizinhos"]:
        assert pontos[v["serie"]]["vizinho"]
        assert pontos[v["serie"]]["distancia"] == pytest.approx(v["distancia"])
    assert sum(p["vizinho"] for p in pontos.values()) == len(r["vizinhos"])
    assert all(a in pontos and b in pontos for a, b in r["mapa"]["arestas"])


def test_recomendar_serie_da_base_avisa_e_exclui_o_grupo(servico, series):
    v = series["100_baseA"]
    r = servico.recomendar(v)
    assert r["ja_na_base"]["grupo"] == "UCR:baseA"
    assert set(r["ja_na_base"]["series_do_grupo"]) == {"100_baseA", "001_DISTORTEDbaseA"}

    r2 = servico.recomendar(v, excluir_mesma_serie=True)
    assert r2["excluiu_mesma_serie"]
    assert not {"100_baseA", "001_DISTORTEDbaseA"} & {x["serie"] for x in r2["vizinhos"]}


@pytest.mark.parametrize("forma", FORMAS)
def test_detectar_devolve_alarmes_esparsos(servico, forma):
    v = _serie(1)
    d = servico.detectar(v, "zscore", forma)
    assert d["n_pontos"] == len(v)
    assert len(d["alarmes"]) <= d["n_pontos_marcados"]
    assert all(0 <= i < len(v) for i in d["alarmes"])
    assert len(d["valores_alarmes"]) == len(d["alarmes"])


def test_detectar_rejeita_metodo_ou_forma_desconhecidos(servico):
    with pytest.raises(ValueError, match="Método"):
        servico.detectar(_serie(1), "xyz", "rigido")
    with pytest.raises(ValueError, match="Forma"):
        servico.detectar(_serie(1), "zscore", "xyz")


def test_servidor_responde_api_e_bloqueia_saida_da_pasta(servico):
    from app_recomendador import criar_handler

    class AppFalso:
        def __init__(self):
            self.servico = servico

        def info(self):
            return {"base": servico.resumo_base(), "exemplos": []}

        def exemplo(self, nome):
            raise ValueError("Exemplo desconhecido")

    srv = ThreadingHTTPServer(("127.0.0.1", 0), criar_handler(AppFalso()))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{srv.server_address[1]}"
    try:
        info = json.load(urllib.request.urlopen(f"{url}/api/info"))
        assert info["base"]["n_series"] == 8

        corpo = json.dumps({"valores": _serie(3).tolist()}).encode()
        req = urllib.request.Request(f"{url}/api/recomendar", corpo, {"Content-Type": "application/json"})
        assert len(json.load(urllib.request.urlopen(req))["recomendacoes"]) == len(METODOS)

        assert urllib.request.urlopen(f"{url}/").status == 200
        for rota in ["/../README.md", "/%2e%2e/README.md", "/api/exemplo?nome=x"]:
            with pytest.raises(urllib.error.HTTPError) as erro:
                urllib.request.urlopen(url + rota)
            assert erro.value.code in (400, 404)
    finally:
        srv.shutdown()
        srv.server_close()
