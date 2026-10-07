"""Recomendador de metodo de deteccao por similaridade (meta-aprendizado
baseado em instancias; Brazdil, Soares & Costa, 2003).

Ideia: nao executar os 19 detectores numa serie nova. Extrai-se so o
*perfil* da serie (`src.feature_extraction.extrair_perfil`, sem rotulo e
invariante a escala), procuram-se as series mais parecidas numa *base de
conhecimento* de series ja executadas, e combinam-se os rankings delas
(rank medio ponderado pela proximidade) numa lista ordenada de opcoes
(metodo + forma de limiarizacao). A lista cobre os 19 metodos -- o usuario
pede as `n` primeiras (6 por padrao) e pode expandir ate 19.

A base cresce sem retreino: `adicionar` acrescenta uma serie executada e
ela passa a servir de vizinha nas proximas consultas.

Opcao = par (metodo, forma_limiar) -> 19 x 3 = 57 opcoes por serie. O rank
de cada opcao e calculado dentro da serie (1 = maior score_normalizado,
empates com rank medio), entao series de bases com escalas de score muito
diferentes (NAB, UCR) sao comparaveis. Na lista final cada metodo aparece
uma vez, na forma de menor rank esperado.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.feature_extraction import COLUNAS_PERFIL, extrair_perfil

FORMAS = ["rigido", "adaptativo", "fuzzy"]
EPS_QUASE_OTIMO = 5.0


class BaseConhecimento:
    """Matrizes alinhadas serie x opcao, construidas a partir de:

    perfis: DataFrame indexado por serie, colunas = COLUNAS_PERFIL.
    desempenho: formato longo com colunas serie, metodo, forma_limiar,
      score_normalizado e (opcional) tempo_deteccao_s, origem.
    """

    def __init__(self, perfis: pd.DataFrame, desempenho: pd.DataFrame):
        series = [s for s in perfis.index if s in set(desempenho["serie"])]
        if not series:
            raise ValueError("nenhuma serie em comum entre perfis e desempenho")
        self.metodos = sorted(desempenho["metodo"].unique())
        self.opcoes = pd.MultiIndex.from_product([self.metodos, FORMAS], names=["metodo", "forma_limiar"])
        scores = desempenho.pivot_table(
            index="serie", columns=["metodo", "forma_limiar"], values="score_normalizado"
        ).reindex(index=series, columns=self.opcoes)
        if scores.isna().any().any():
            faltando = scores.columns[scores.isna().any()].tolist()
            raise ValueError(f"desempenho incompleto (serie x opcao) nas opcoes {faltando[:5]}...")
        self.series = series
        self.perfis = perfis.loc[series, COLUNAS_PERFIL].astype(float)
        self.scores = scores
        self.ranks = scores.rank(axis=1, ascending=False, method="average")
        tempo = desempenho.pivot_table(index="serie", columns=["metodo", "forma_limiar"], values="tempo_deteccao_s") \
            if "tempo_deteccao_s" in desempenho else None
        self.tempo = tempo.reindex(index=series, columns=self.opcoes) if tempo is not None else None
        self.origem = (
            desempenho.drop_duplicates("serie").set_index("serie")["origem"].reindex(series)
            if "origem" in desempenho
            else pd.Series("?", index=series)
        )
        self.desempenho = desempenho[desempenho["serie"].isin(series)].copy()

    def __len__(self) -> int:
        return len(self.series)

    @property
    def informativas(self) -> pd.Index:
        """Series em que alguma opcao supera o detector nulo (score > 0).
        Nas demais nenhum metodo e util -- nao ha resposta certa a recomendar."""
        return self.scores.index[self.scores.max(axis=1) > 0]

    def subconjunto(self, series) -> "BaseConhecimento":
        series = list(series)
        return BaseConhecimento(self.perfis.loc[series], self.desempenho[self.desempenho["serie"].isin(series)])


def ordem_por_rank_esperado(rank_esperado: np.ndarray, n_metodos: int) -> tuple[np.ndarray, np.ndarray]:
    """rank_esperado: (..., 3*n_metodos) na ordem metodo-major das opcoes.
    Devolve (indices de opcao ordenados, um por metodo; rank esperado de cada)."""
    e = rank_esperado.reshape(*rank_esperado.shape[:-1], n_metodos, len(FORMAS))
    melhor_forma = e.argmin(axis=-1)
    melhor_rank = e.min(axis=-1)
    ordem_metodos = np.argsort(melhor_rank, axis=-1, kind="stable")
    forma_ord = np.take_along_axis(melhor_forma, ordem_metodos, axis=-1)
    return ordem_metodos * len(FORMAS) + forma_ord, np.take_along_axis(melhor_rank, ordem_metodos, axis=-1)


class EscalonadorRobusto:
    """(x - mediana) / IQR por coluna, ajustado so na base (sem vazamento)."""

    def ajustar(self, x: np.ndarray) -> "EscalonadorRobusto":
        self.centro = np.median(x, axis=0)
        iqr = np.subtract(*np.percentile(x, [75, 25], axis=0))
        desvio = x.std(axis=0)
        self.escala = np.where(iqr > 0, iqr, np.where(desvio > 0, desvio, 1.0))
        return self

    def transformar(self, x: np.ndarray) -> np.ndarray:
        return (x - self.centro) / self.escala


def pesos_vizinhos(distancias: np.ndarray, peso: str) -> np.ndarray:
    if peso == "uniforme":
        return np.ones_like(distancias)
    if peso == "distancia":
        return 1.0 / (distancias + 1e-6)
    raise ValueError(f"peso desconhecido: {peso!r}")


class RecomendadorSimilaridade:
    def __init__(self, k_vizinhos: int = 10, peso: str = "distancia"):
        self.k_vizinhos = k_vizinhos
        self.peso = peso

    def ajustar(self, base: BaseConhecimento) -> "RecomendadorSimilaridade":
        self.base = base
        self.escalonador = EscalonadorRobusto().ajustar(base.perfis.to_numpy())
        self._z = self.escalonador.transformar(base.perfis.to_numpy())
        return self

    def adicionar(self, serie: str, perfil: dict, desempenho_serie: pd.DataFrame) -> "RecomendadorSimilaridade":
        """Acrescenta uma serie ja executada a base (sem retreino: so reajusta
        a escala robusta e passa a usa-la como vizinha)."""
        perfis = pd.concat([self.base.perfis, pd.DataFrame([perfil], index=[serie])[COLUNAS_PERFIL]])
        d = desempenho_serie.assign(serie=serie)
        desempenho = pd.concat([self.base.desempenho[self.base.desempenho["serie"] != serie], d], ignore_index=True)
        return self.ajustar(BaseConhecimento(perfis, desempenho))

    def vizinhos(self, perfil: dict, excluir=()) -> tuple[list[str], np.ndarray]:
        z = self.escalonador.transformar(np.array([[perfil[c] for c in COLUNAS_PERFIL]], dtype=float))[0]
        dist = np.sqrt(((self._z - z) ** 2).sum(axis=1))
        mascara = ~np.isin(self.base.series, list(excluir))
        idx = np.flatnonzero(mascara)[np.argsort(dist[mascara], kind="stable")][: self.k_vizinhos]
        return [self.base.series[i] for i in idx], dist[idx]

    def recomendar(self, perfil: dict, n: int | None = 6, excluir=()) -> pd.DataFrame:
        """Lista ordenada de opcoes (um metodo por linha). `n=None` devolve os
        19; `excluir` tira series da base nesta consulta (validacao LOSO)."""
        nomes, dist = self.vizinhos(perfil, excluir)
        w = pesos_vizinhos(dist, self.peso)
        r = self.base.ranks.loc[nomes].to_numpy()
        esperado = (w[:, None] * r).sum(axis=0) / w.sum()
        ordem, rank_esp = ordem_por_rank_esperado(esperado, len(self.base.metodos))

        s = self.base.scores.loc[nomes].to_numpy()
        quase_otimo = s >= s.max(axis=1, keepdims=True) - EPS_QUASE_OTIMO
        linhas = []
        for pos, (o, re_) in enumerate(zip(ordem, rank_esp), start=1):
            metodo, forma = self.base.opcoes[o]
            sustentam = [nomes[j] for j in np.argsort(r[:, o], kind="stable")[:3]]
            linhas.append(
                {
                    "posicao": pos,
                    "metodo": metodo,
                    "forma_limiar": forma,
                    "rank_esperado": float(re_),
                    "frac_vizinhos_quase_otimo": float((w * quase_otimo[:, o]).sum() / w.sum()),
                    "score_mediano_vizinhos": float(np.median(s[:, o])),
                    "tempo_mediano_s": self._tempo(nomes, o),
                    "vizinhos_mais_favoraveis": "; ".join(sustentam),
                }
            )
        tabela = pd.DataFrame(linhas)
        return tabela if n is None else tabela.head(n)

    def _tempo(self, nomes: list[str], o: int) -> float:
        """Tempo mediano da opcao nos vizinhos; sem registro neles (o UCR quase
        nao tem `tempo_deteccao_s`), cai para a mediana da base inteira."""
        if self.base.tempo is None:
            return float("nan")
        for linhas in (nomes, self.base.series):
            t = self.base.tempo.loc[linhas].iloc[:, o].dropna()
            if len(t):
                return float(t.median())
        return float("nan")

    def recomendar_serie(self, valores, n: int | None = 6) -> pd.DataFrame:
        """Atalho para uma serie nova: extrai o perfil e recomenda."""
        return self.recomendar(extrair_perfil(valores), n)
