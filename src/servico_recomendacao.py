"""Serviço por trás da interface gráfica do recomendador (`app_recomendador.py`).

Junta, sem HTTP (para poder ser testado diretamente), as duas operações que
a interface oferece sobre UMA série nova:

1. `recomendar`: extrai o perfil (sem rótulo) e consulta as séries parecidas
   da base de conhecimento (`src/recomendador.py`, mesma configuração usada
   pelo `recomendar.py`: `results/recomendador/base_todas/config_final.json`).
   Se a série já estiver na base (distância ≈ 0 até alguma série), avisa e
   permite excluir a série e o grupo dela (`src/grupos_series.py`), como na
   validação; senão o recomendador "recomenda a si mesmo".
   Com `recurso_global` (`results/recomendador/base_todas/recurso_global.json`,
   gerado por `calibrar_recurso_global.py`), a série cuja distância ao
   vizinho mais próximo excede tau recebe o ranking global da base em vez da
   recomendação por vizinhos, e a resposta informa isso.
2. `detectar`: roda UM método numa forma de limiarização, com as mesmas
   regras de parâmetro da Etapa 1 (`src/detection_pipeline._especificacoes`)
   e o mesmo pós-processamento em alarmes (`src/alarmes.py`). Uma série nova
   não tem corte treino/teste conhecido, então o segmento de ajuste segue o
   protocolo do NAB: `comprimento_ajuste(n, 0.15)`.

Nada aqui usa rótulo de anomalia.
"""

from __future__ import annotations

from time import perf_counter

import numpy as np
import pandas as pd

from src.alarmes import FRAC_REFRATARIO_PADRAO, pontos_para_alarmes
from src.detection_pipeline import METODOS, _especificacoes
from src.feature_extraction import COLUNAS_PERFIL, extrair_perfil
from src.grupos_series import grupo_da_serie
from src.particao_ajuste import comprimento_ajuste
from src.recomendador import FORMAS, RecomendadorSimilaridade
from src.thresholding import limiar_adaptativo, limiar_fuzzy

NOMES_METODOS = {
    "zscore": "Z-Score",
    "mahalanobis": "Mahalanobis",
    "gmm": "GMM",
    "regressao": "Regressão",
    "iqr": "IQR",
    "histogram": "Histograma",
    "kde": "KDE",
    "media_movel": "Média móvel",
    "cusum": "CUSUM",
    "grubbs": "Grubbs",
    "arima": "ARIMA",
    "knn": "k-NN",
    "lof": "LOF",
    "kmeans": "k-Means",
    "cblof": "CBLOF",
    "svm": "One-Class SVM",
    "isolation_forest": "Isolation Forest",
    "pca": "PCA",
    "autoencoder": "Autoencoder",
}
NOMES_FORMAS = {"rigido": "Rígido", "adaptativo": "Adaptativo", "fuzzy": "Fuzzy"}

# Mesmas regras de run_etapa1_ucr.py / pontuar_limiarizacao.py.
METODOS_JANELA = {"mahalanobis", "pca", "autoencoder"}
CONTAMINATION = 0.01
TRAIN_FRACTION = 0.15
SVM_MAX_TREINO = 5000

DISTANCIA_MESMA_SERIE = 1e-6  # no espaço z do recomendador
MIN_PONTOS = 50
MAX_PONTOS_GRAFICO = 4000


def validar_valores(valores) -> np.ndarray:
    """Converte para float, descarta NaN/inf e exige um mínimo de pontos."""
    v = pd.to_numeric(pd.Series(list(valores)), errors="coerce").to_numpy(dtype=float)
    v = v[np.isfinite(v)]
    if len(v) < MIN_PONTOS:
        raise ValueError(f"A série precisa de pelo menos {MIN_PONTOS} valores numéricos (tem {len(v)}).")
    if np.ptp(v) == 0:
        raise ValueError("A série é constante; não há o que detectar.")
    return v


def reduzir_para_grafico(valores: np.ndarray, maximo: int = MAX_PONTOS_GRAFICO) -> dict:
    """Min/max por bloco: mantém picos visíveis com no máximo `maximo` pontos.
    @return {"x": índices originais, "y": valores}."""
    n = len(valores)
    if n <= maximo:
        return {"x": list(range(n)), "y": valores.tolist()}
    blocos = np.array_split(np.arange(n), maximo // 2)
    xs, ys = [], []
    for b in blocos:
        seg = valores[b]
        i_min, i_max = int(np.argmin(seg)), int(np.argmax(seg))
        for i in sorted({i_min, i_max}):
            xs.append(int(b[i]))
            ys.append(float(seg[i]))
    return {"x": xs, "y": ys}


class ServicoRecomendacao:
    def __init__(self, recomendador, recurso_global: dict | None = None):
        """`recomendador`: `RecomendadorSimilaridade` já ajustado (ver
        `recomendar.carregar_recomendador`). `recurso_global`: dict com `tau`
        (e `q`), ou None para nunca recorrer ao ranking global."""
        self.rec = recomendador
        base = recomendador.base
        self._origem = base.origem if base.origem is not None else pd.Series("NAB", index=base.series)
        self.recurso = recurso_global if recurso_global and recurso_global.get("tau") is not None else None
        # ranking global = rank médio de todas as séries da base, com peso igual
        self._global = RecomendadorSimilaridade(len(base), "uniforme").ajustar(base)
        # 2 componentes principais do perfil padronizado: só dão a DIREÇÃO no mapa
        z = recomendador._z
        self._pca = np.linalg.svd(z - z.mean(axis=0), full_matrices=False)[2][:2].T

    # -- informações gerais ---------------------------------------------------

    def resumo_base(self) -> dict:
        origem = self._origem.value_counts().to_dict()
        return {
            "n_series": int(len(self.rec.base)),
            "por_origem": {str(k): int(v) for k, v in origem.items()},
            "k_vizinhos": int(self.rec.k_vizinhos),
            "peso": self.rec.peso,
            "recurso_global": self.recurso,
        }

    def _grupo(self, serie: str) -> str:
        return grupo_da_serie(serie, str(self._origem.get(serie, "NAB")), "base")

    # -- recomendação ---------------------------------------------------------

    def recomendar(self, valores, excluir_mesma_serie: bool = False, forcar_vizinhos: bool = False) -> dict:
        """`forcar_vizinhos`: mostra a recomendação por vizinhos mesmo quando a
        regra de recurso mandaria usar o ranking global (só para inspeção na
        interface; a resposta continua informando que a série está longe)."""
        v = validar_valores(valores)
        inicio = perf_counter()
        perfil = extrair_perfil(v)

        nomes_todos, dist_todos = self.rec.vizinhos(perfil)
        ja_na_base = None
        if len(dist_todos) and dist_todos[0] < DISTANCIA_MESMA_SERIE:
            serie = nomes_todos[0]
            grupo = self._grupo(serie)
            mesmo_grupo = [s for s in self.rec.base.series if self._grupo(s) == grupo]
            ja_na_base = {"serie": serie, "grupo": grupo, "series_do_grupo": mesmo_grupo}

        excluir = ja_na_base["series_do_grupo"] if (ja_na_base and excluir_mesma_serie) else []
        nomes, dist = self.rec.vizinhos(perfil, excluir)
        distancia = float(dist[0]) if len(dist) else float("inf")
        longe = self.recurso is not None and distancia > self.recurso["tau"]
        usou_global = longe and not forcar_vizinhos
        fonte = self._global if usou_global else self.rec
        tabela = fonte.recomendar(perfil, None, excluir=excluir)

        recomendacoes = [
            {
                "posicao": int(r.posicao),
                "metodo": r.metodo,
                "nome": NOMES_METODOS.get(r.metodo, r.metodo),
                "forma": r.forma_limiar,
                "nome_forma": NOMES_FORMAS.get(r.forma_limiar, r.forma_limiar),
                "rank_esperado": float(r.rank_esperado),
                "confianca": float(r.frac_vizinhos_quase_otimo),
                "score_mediano_vizinhos": float(r.score_mediano_vizinhos),
                "tempo_mediano_s": None if pd.isna(r.tempo_mediano_s) else float(r.tempo_mediano_s),
                "vizinhos_favoraveis": r.vizinhos_mais_favoraveis.split("; "),
            }
            for r in tabela.itertuples(index=False)
        ]
        return {
            "n_pontos": int(len(v)),
            "serie": reduzir_para_grafico(v),
            "perfil": {k: (None if not np.isfinite(x) else float(x)) for k, x in perfil.items()},
            "recomendacoes": recomendacoes,
            "vizinhos": [
                {"serie": s, "origem": str(self._origem.get(s, "")), "distancia": float(d)}
                for s, d in zip(nomes, dist)
            ],
            "mapa": self._mapa(perfil, excluir, set(nomes)),
            "ja_na_base": ja_na_base,
            "excluiu_mesma_serie": bool(excluir),
            "recurso_global": {
                "usou": bool(usou_global),
                "longe_da_base": bool(longe),
                "distancia_vizinho_mais_proximo": distancia,
                "tau": None if self.recurso is None else float(self.recurso["tau"]),
                "q": None if self.recurso is None else self.recurso.get("q"),
            },
            "tempo_s": round(perf_counter() - inicio, 3),
        }

    def _mapa(self, perfil: dict, excluir, vizinhos: set) -> dict:
        """Mapa radial da série nova em relação à base (aba "mapa" da
        interface). Distância = a mesma do recomendador (euclidiana no perfil
        padronizado), exata; ângulo = direção da diferença projetada nas 2
        componentes principais da base, só para agrupar séries parecidas.
        Arestas: cada vizinho ligado ao vizinho mais próximo dele entre os k."""
        z = self.rec.escalonador.transformar(np.array([[perfil[c] for c in COLUNAS_PERFIL]], dtype=float))[0]
        manter = np.flatnonzero(~np.isin(self.rec.base.series, list(excluir)))
        zb = self.rec._z[manter]
        dist = np.sqrt(((zb - z) ** 2).sum(axis=1))
        proj = (zb - z) @ self._pca
        angulo = np.arctan2(proj[:, 1], proj[:, 0])
        nomes = [self.rec.base.series[i] for i in manter]
        idx_viz = [j for j, s in enumerate(nomes) if s in vizinhos]
        arestas = []
        if len(idx_viz) > 1:
            zv = zb[idx_viz]
            dv = np.sqrt(((zv[:, None, :] - zv[None, :, :]) ** 2).sum(axis=-1))
            np.fill_diagonal(dv, np.inf)
            pares = {tuple(sorted((nomes[idx_viz[a]], nomes[idx_viz[b]]))) for a, b in enumerate(dv.argmin(axis=1))}
            arestas = [list(p) for p in sorted(pares)]
        return {
            "pontos": [
                {"serie": s, "origem": str(self._origem.get(s, "")), "distancia": float(d),
                 "angulo": float(a), "vizinho": s in vizinhos}
                for s, d, a in zip(nomes, dist, angulo)
            ],
            "arestas": arestas,
        }

    # -- detecção -------------------------------------------------------------

    def detectar(self, valores, metodo: str, forma: str,
                 frac_refratario: float = FRAC_REFRATARIO_PADRAO) -> dict:
        if metodo not in METODOS:
            raise ValueError(f"Método desconhecido: {metodo!r}.")
        if forma not in FORMAS:
            raise ValueError(f"Forma de limiarização desconhecida: {forma!r}.")
        v = validar_valores(valores)
        n = len(v)
        n_ajuste = comprimento_ajuste(n, TRAIN_FRACTION)

        funcao = dict(_especificacoes(n, CONTAMINATION, TRAIN_FRACTION, None, SVM_MAX_TREINO))[metodo]
        inicio = perf_counter()
        resultado = funcao(pd.DataFrame({"value": v}))
        score = resultado[f"score_{metodo}"].to_numpy(dtype=float)

        if forma == "rigido":
            pontos = resultado[f"anomalia_{metodo}"].to_numpy(dtype=bool)
        elif forma == "adaptativo":
            pontos = np.asarray(limiar_adaptativo(score), dtype=bool)
        else:
            valido = None
            if metodo in METODOS_JANELA:
                janela = min(24, max(2, n // 10))  # mesma regra de detection_pipeline
                valido = np.arange(n) >= janela - 1
            elif metodo == "arima":
                nao_zero = np.flatnonzero(score != 0.0)
                valido = np.arange(n) >= (int(nao_zero[0]) if nao_zero.size else n)
            pontos = np.asarray(
                limiar_fuzzy(score, n_ajuste=n_ajuste, valido=valido), dtype=bool
            )
        alarmes = pontos_para_alarmes(pontos, frac_refratario)
        tempo = perf_counter() - inicio

        return {
            "metodo": metodo,
            "nome": NOMES_METODOS.get(metodo, metodo),
            "forma": forma,
            "nome_forma": NOMES_FORMAS.get(forma, forma),
            "n_pontos": n,
            "n_ajuste": int(n_ajuste),
            "n_pontos_marcados": int(pontos.sum()),
            "alarmes": [int(i) for i in np.flatnonzero(alarmes)],
            "valores_alarmes": [float(v[i]) for i in np.flatnonzero(alarmes)],
            "frac_refratario": frac_refratario,
            "tempo_s": round(tempo, 3),
        }
