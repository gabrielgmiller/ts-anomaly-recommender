"""Fase C (TCC-II): selecao do pool de finalistas a partir de nab_scores.csv.

Nao re-executa detector nenhum -- so le results/etapa1/nab_scores.csv
(19 metodos x 24 series x 3 formas de limiarizacao) e:

1. Fixa, para cada metodo, a forma de limiarizacao com melhor rank mediano
   entre as series (rank 1-3 das 3 formas dentro do metodo, serie a serie).
   Separadamente, compara as 3 formas (Friedman + Iman-Davenport + Nemenyi,
   blocos = pares serie x metodo).
2. Filtros de eliminacao sobre os 19 metodos (forma fixada):
   a) inviaveis (erro, NaN, custo desproporcional);
   b) redundancia (Spearman entre metodos ao longo das series > rho_max ->
      mantem o de melhor rank medio);
   c) inferioridade (Friedman + Iman-Davenport + Nemenyi, alfa=0.05 --
      elimina so quem e significativamente pior que o lider).
3. Selecao por cobertura (`selecionar_pool`): greedy set cover sobre os
   sobreviventes, no maximo `max_por_familia` metodos por familia (Tabela 1
   da proposta do TCC-I), curva de regret vs. tamanho do pool e cotovelo.
4. Preparacao da Fase D: regret de baselines (single-best, vencedor mais
   frequente, aleatorio) contra o oraculo dos 19 e taxa de empates.

Escala: `score_normalizado` (NAB Score normalizado por serie; 0 = detector
nulo, 100 = perfeito, sem limite inferior -- a maioria das linhas e
negativa). Ranks e cobertura (max - eps) sao insensiveis a isso; medias
nao, por isso toda estatistica agregada sai com media E mediana.

`selecionar_pool` e reutilizavel por fold (Fase D refaz a selecao dentro
do leave-one-series-out passando so as series de treino em `series_subset`).
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scikit_posthocs as sp
from matplotlib.colors import LinearSegmentedColormap
from scipy import stats

FORMAS_LIMIAR = ["rigido", "adaptativo", "fuzzy"]
ALFA = 0.05

# Tabela 1 da proposta do TCC-I (Projeto_TCC_Gabriel.pdf, Secao 5.1):
# "Metodos candidatos por principio de funcionamento".
FAMILIAS = {
    "zscore": "estatisticos",
    "iqr": "estatisticos",
    "grubbs": "estatisticos",
    "histogram": "estatisticos",
    "kde": "estatisticos",
    "gmm": "estatisticos",
    "mahalanobis": "estatisticos",
    "knn": "proximidade_densidade",
    "lof": "proximidade_densidade",
    "cblof": "proximidade_densidade",
    "kmeans": "agrupamento",
    "svm": "fronteira_isolamento",
    "isolation_forest": "fronteira_isolamento",
    "media_movel": "previsao_residuos",
    "cusum": "previsao_residuos",
    "arima": "previsao_residuos",
    "regressao": "previsao_residuos",
    "pca": "reconstrucao",
    "autoencoder": "reconstrucao",
}

# Criterios de inviabilidade (passo 2a).
LIMITE_TEMPO_ABSOLUTO_S = 1.0  # tempo mediano por serie
LIMITE_TEMPO_RELATIVO = 100.0  # x a mediana dos tempos medianos dos 19
# Custo desproporcional = passa dos DOIS limites (absoluto e relativo).

# Paleta (skill de dataviz): acento azul unico + cinza neutro; divergente
# azul <-> vermelho com ponto medio cinza.
COR_ACENTO = "#2a78d6"
COR_SECUNDARIA = "#eb6834"
COR_NEUTRA = "#8a8984"
COR_TEXTO = "#0b0b0b"
COR_TEXTO_2 = "#52514e"
CMAP_DIVERGENTE = LinearSegmentedColormap.from_list("azul_vermelho", ["#2a78d6", "#f0efec", "#e34948"])


# ---------------------------------------------------------------------------
# Estatistica: Friedman + Iman-Davenport + Nemenyi
# ---------------------------------------------------------------------------


def ranks_por_bloco(matriz: pd.DataFrame) -> pd.DataFrame:
    """Rank de cada coluna dentro de cada linha (bloco); 1 = maior score."""
    return matriz.rank(axis=1, ascending=False, method="average")


def diferenca_critica_nemenyi(k: int, n: int, alfa: float = ALFA) -> float:
    """CD de Nemenyi (Demsar 2006): q_alfa * sqrt(k(k+1) / (6N)),
    q_alfa = amplitude studentizada (k, gl=inf) / sqrt(2)."""
    q = stats.studentized_range.ppf(1 - alfa, k, np.inf) / np.sqrt(2)
    return float(q * np.sqrt(k * (k + 1) / (6.0 * n)))


def friedman_iman_davenport(matriz: pd.DataFrame, alfa: float = ALFA) -> dict:
    """Friedman (scipy, com correcao de empates) + correcao de Iman-Davenport
    F_F = (N-1)chi2 / (N(k-1) - chi2), F com (k-1, (k-1)(N-1)) g.l."""
    n, k = matriz.shape
    chi2, p_chi2 = stats.friedmanchisquare(*[matriz[c].to_numpy() for c in matriz.columns])
    denominador = n * (k - 1) - chi2
    f_id = (n - 1) * chi2 / denominador if denominador > 0 else np.inf
    gl1, gl2 = k - 1, (k - 1) * (n - 1)
    p_id = float(stats.f.sf(f_id, gl1, gl2)) if np.isfinite(f_id) else 0.0
    ranks_medios = ranks_por_bloco(matriz).mean(axis=0).sort_values()
    return {
        "n_blocos": int(n),
        "k_tratamentos": int(k),
        "chi2_friedman": float(chi2),
        "p_friedman": float(p_chi2),
        "f_iman_davenport": float(f_id),
        "gl": [int(gl1), int(gl2)],
        "p_iman_davenport": p_id,
        "significativo": bool(p_id < alfa),
        "cd_nemenyi": diferenca_critica_nemenyi(k, n, alfa),
        "ranks_medios": ranks_medios,
    }


def nemenyi_pvalores(matriz: pd.DataFrame) -> pd.DataFrame:
    p = sp.posthoc_nemenyi_friedman(matriz.to_numpy())
    p.index = matriz.columns
    p.columns = matriz.columns
    return p


# ---------------------------------------------------------------------------
# Passo 1: forma de limiarizacao
# ---------------------------------------------------------------------------


def fixar_forma_por_metodo(nab_scores: pd.DataFrame) -> pd.DataFrame:
    """Para cada metodo, rankeia as 3 formas dentro de cada serie (1 = melhor)
    e escolhe a de menor rank mediano; desempate por rank medio e depois por
    score mediano. Retorna uma linha por (metodo, forma) com `escolhida`."""
    linhas = []
    for metodo, sub in nab_scores.groupby("metodo"):
        m = sub.pivot(index="serie", columns="forma_limiar", values="score_normalizado")
        r = ranks_por_bloco(m)
        for forma in m.columns:
            linhas.append(
                {
                    "metodo": metodo,
                    "forma_limiar": forma,
                    "rank_mediano": float(r[forma].median()),
                    "rank_medio": float(r[forma].mean()),
                    "score_mediano": float(m[forma].median()),
                    "score_medio": float(m[forma].mean()),
                    "n_series_melhor_forma": int((r[forma] == r.min(axis=1)).sum()),
                }
            )
    tabela = pd.DataFrame(linhas).sort_values(
        ["metodo", "rank_mediano", "rank_medio", "score_mediano"], ascending=[True, True, True, False]
    )
    tabela["escolhida"] = ~tabela.duplicated("metodo")
    return tabela.reset_index(drop=True)


def matriz_forma_fixada(nab_scores: pd.DataFrame, forma_por_metodo: dict[str, str]) -> pd.DataFrame:
    """Matriz serie x metodo de score_normalizado, cada metodo na sua forma."""
    chave = pd.Series(forma_por_metodo, name="forma_limiar").rename_axis("metodo").reset_index()
    sub = nab_scores.merge(chave, on=["metodo", "forma_limiar"])
    return sub.pivot(index="serie", columns="metodo", values="score_normalizado")


def comparar_formas(nab_scores: pd.DataFrame) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    """Friedman + Iman-Davenport + Nemenyi entre as 3 formas; bloco = (serie, metodo)."""
    m = nab_scores.pivot_table(
        index=["serie", "metodo"], columns="forma_limiar", values="score_normalizado"
    )[FORMAS_LIMIAR]
    resultado = friedman_iman_davenport(m)
    r = ranks_por_bloco(m)
    por_forma = pd.DataFrame(
        {
            "rank_medio": r.mean(),
            "rank_mediano": r.median(),
            "score_mediano": m.median(),
            "frac_blocos_vence": (r == r.min(axis=1).to_numpy()[:, None]).mean(),
        }
    ).sort_values("rank_medio")
    return resultado, por_forma, nemenyi_pvalores(m)


# ---------------------------------------------------------------------------
# Passo 2: filtros de eliminacao
# ---------------------------------------------------------------------------


def filtrar_inviaveis(linhas_fixadas: pd.DataFrame) -> pd.DataFrame:
    """Uma linha por metodo com os criterios de inviabilidade e o veredito.
    `linhas_fixadas` = linhas de nab_scores ja restritas a forma de cada metodo."""
    g = linhas_fixadas.groupby("metodo")
    t = pd.DataFrame(
        {
            "n_series": g.size(),
            "n_erros": g["erro"].apply(lambda s: int(s.notna().sum())),
            "n_score_nan": g["score_normalizado"].apply(lambda s: int(s.isna().sum())),
            "tempo_mediano_s": g["tempo_deteccao_s"].median(),
            "tempo_max_s": g["tempo_deteccao_s"].max(),
        }
    )
    mediana_global = t["tempo_mediano_s"].median()
    t["tempo_relativo"] = t["tempo_mediano_s"] / mediana_global
    t["custo_desproporcional"] = (t["tempo_mediano_s"] > LIMITE_TEMPO_ABSOLUTO_S) & (
        t["tempo_relativo"] > LIMITE_TEMPO_RELATIVO
    )
    t["inviavel"] = (t["n_erros"] > 0) | (t["n_score_nan"] > 0) | t["custo_desproporcional"]
    return t.sort_values("tempo_mediano_s")


def correlacao_metodos(matriz: pd.DataFrame, base: str = "ranks") -> pd.DataFrame:
    """Spearman entre metodos ao longo das series.

    base="ranks" (padrao): sobre o rank de cada metodo DENTRO de cada serie.
      Remove o efeito comum da dificuldade da serie (serie dificil -> todos
      os scores baixos), que sozinho deixa quase todo par com rho alto; o que
      sobra e "acertam/erram nas mesmas series, relativamente aos demais" --
      a nocao de redundancia que importa para um recomendador.
    base="scores": sobre o score_normalizado bruto (mantido como comparacao).
    """
    if base == "ranks":
        return ranks_por_bloco(matriz).corr(method="spearman")
    if base == "scores":
        return matriz.corr(method="spearman")
    raise ValueError(f"base desconhecida: {base!r}")


def filtrar_redundantes(
    matriz: pd.DataFrame, ranks_medios: pd.Series, rho_max: float = 0.9, base: str = "ranks"
) -> tuple[pd.DataFrame, list[str]]:
    """Spearman entre colunas (metodos) ao longo das series (`correlacao_metodos`).
    Pares com rho > rho_max, do maior rho pro menor: se ambos ainda vivos,
    elimina o de pior rank medio. Retorna (tabela de pares acima do limiar,
    eliminados)."""
    rho = correlacao_metodos(matriz, base)
    pares = []
    cols = list(matriz.columns)
    for i, a in enumerate(cols):
        for b in cols[i + 1 :]:
            if rho.loc[a, b] > rho_max:
                pares.append((a, b, float(rho.loc[a, b])))
    pares.sort(key=lambda x: -x[2])
    eliminados: list[str] = []
    registro = []
    for a, b, r in pares:
        if a in eliminados or b in eliminados:
            registro.append({"metodo_a": a, "metodo_b": b, "rho": r, "mantido": None, "eliminado": None})
            continue
        pior, melhor = (a, b) if ranks_medios[a] > ranks_medios[b] else (b, a)
        eliminados.append(pior)
        registro.append({"metodo_a": a, "metodo_b": b, "rho": r, "mantido": melhor, "eliminado": pior})
    return pd.DataFrame(registro, columns=["metodo_a", "metodo_b", "rho", "mantido", "eliminado"]), eliminados


def filtrar_inferiores(resultado_friedman: dict) -> pd.DataFrame:
    """Metodos cujo rank medio excede o do lider em mais que a CD de Nemenyi."""
    rm = resultado_friedman["ranks_medios"]
    lider = rm.index[0]
    cd = resultado_friedman["cd_nemenyi"]
    t = pd.DataFrame({"rank_medio": rm, "diferenca_para_lider": rm - rm[lider]})
    t["pior_que_lider"] = resultado_friedman["significativo"] & (t["diferenca_para_lider"] > cd)
    return t


def resgatar_por_contribuicao(
    matriz: pd.DataFrame, sobreviventes: list[str], eliminados: list[str], eps: float = 5.0, min_unicas: int = 1
) -> pd.DataFrame:
    """Resgate por contribuicao marginal (portfolio de algoritmos, cf. Xu et
    al. 2012; Kerschke et al. 2019): o rank medio (Friedman/Nemenyi) mede
    desempenho GERAL e elimina especialistas; um metodo eliminado volta se
    cobrir (score >= max - eps) >= `min_unicas` series que NENHUM metodo ja
    aceito cobre. Iterativo: resgata primeiro o que cobre mais series
    descobertas (desempate: melhor rank medio), atualiza e repete.
    Retorna uma linha por resgatado, na ordem do resgate."""
    oraculo = matriz.max(axis=1)
    cobre = matriz.ge(oraculo - eps, axis=0)
    rm = ranks_por_bloco(matriz).mean()
    aceitos = list(sobreviventes)
    restantes = list(eliminados)
    linhas = []
    while restantes:
        descobertas = ~cobre[aceitos].any(axis=1) if aceitos else pd.Series(True, index=matriz.index)
        ganho = {m: int((cobre[m] & descobertas).sum()) for m in restantes}
        melhor = min(restantes, key=lambda m: (-ganho[m], rm[m], m))
        if ganho[melhor] < min_unicas:
            break
        linhas.append(
            {
                "metodo": melhor,
                "series_unicas": ganho[melhor],
                "series": ";".join(matriz.index[cobre[melhor] & descobertas]),
                "rank_medio": float(rm[melhor]),
            }
        )
        aceitos.append(melhor)
        restantes.remove(melhor)
    return pd.DataFrame(linhas, columns=["metodo", "series_unicas", "series", "rank_medio"])


def candidatos_pos_filtros(
    matriz: pd.DataFrame,
    series_subset=None,
    inviaveis=(),
    rho_max: float = 0.9,
    base_redundancia: str = "ranks",
    eps: float = 5.0,
    min_unicas: int = 1,
    alfa: float = ALFA,
) -> dict:
    """Filtros b (redundancia) e c (inferioridade) + resgate, sobre as series
    de `series_subset` -- tudo recalculado so com essas series, para a Fase D
    refazer a selecao dentro de cada fold LOSO sem vazar a serie de teste.
    `inviaveis` (filtro a) vem de fora: depende de falhas/custo, nao de score."""
    m = matriz if series_subset is None else matriz.loc[list(series_subset)]
    m = m.drop(columns=[c for c in inviaveis if c in m.columns])
    fr = friedman_iman_davenport(m, alfa)
    pares, redundantes = filtrar_redundantes(m, fr["ranks_medios"], rho_max, base_redundancia)
    inferiores_t = filtrar_inferiores(fr)
    inferiores = inferiores_t.index[inferiores_t["pior_que_lider"]].tolist()
    eliminados = [c for c in m.columns if c in redundantes or c in inferiores]
    sobreviventes = [c for c in fr["ranks_medios"].index if c not in eliminados]
    resgatados = resgatar_por_contribuicao(m, sobreviventes, eliminados, eps, min_unicas)
    return {
        "friedman": fr,
        "pares_redundantes": pares,
        "redundantes": redundantes,
        "inferioridade": inferiores_t,
        "inferiores": inferiores,
        "sobreviventes": sobreviventes,
        "resgatados": resgatados,
        "candidatos": sobreviventes + resgatados["metodo"].tolist(),
    }


# ---------------------------------------------------------------------------
# Passo 3: selecao por cobertura
# ---------------------------------------------------------------------------


@dataclass
class ResultadoPool:
    pool: list[str]
    curva: pd.DataFrame  # uma linha por tamanho k (metodo acrescentado no passo k)
    parametros: dict = field(default_factory=dict)


def _regret(matriz: pd.DataFrame, oraculo: pd.Series, pool: list[str]) -> pd.Series:
    return oraculo - matriz[pool].max(axis=1)


def selecionar_pool(
    scores_df: pd.DataFrame,
    series_subset=None,
    eps: float = 5.0,
    max_por_familia: int = 2,
    tamanho: int = 6,
    candidatos=None,
    familias: dict[str, str] | None = None,
    tamanho_curva: int = 10,
) -> ResultadoPool:
    """Greedy set cover sobre `candidatos` com teto por familia.

    scores_df: matriz serie x metodo (score_normalizado, forma ja fixada).
      O oraculo (regret = 0) e o maximo sobre TODAS as colunas de scores_df
      -- passe os 19 metodos, mesmo que `candidatos` seja um subconjunto.
    series_subset: series usadas na selecao (ex.: treino de um fold LOSO);
      None = todas.
    Cobertura: serie s e coberta por m se score(m,s) >= max_score(s) - eps.

    Ordem gulosa: enquanto houver serie descoberta que algum candidato
    elegivel cubra, escolhe o que cobre mais series novas (desempate: menor
    regret medio do pool resultante, depois nome). Depois disso, escolhe o
    que mais reduz o regret medio (desempate: regret mediano, nome). A curva
    vai ate `max(tamanho, tamanho_curva)` ou ate acabarem os elegiveis; o
    pool devolvido sao os `tamanho` primeiros.
    """
    familias = familias or FAMILIAS
    m = scores_df if series_subset is None else scores_df.loc[list(series_subset)]
    candidatos = list(m.columns if candidatos is None else candidatos)
    oraculo = m.max(axis=1)
    cobre = m.ge(oraculo - eps, axis=0)

    ordem: list[str] = []
    cobertas = pd.Series(False, index=m.index)
    linhas = []
    limite = max(tamanho, tamanho_curva)
    while len(ordem) < limite:
        contagem_fam = pd.Series([familias[x] for x in ordem]).value_counts()
        elegiveis = [
            c for c in candidatos if c not in ordem and contagem_fam.get(familias[c], 0) < max_por_familia
        ]
        if not elegiveis:
            break
        chaves = []
        for c in elegiveis:
            novas = int((cobre[c] & ~cobertas).sum())
            reg = _regret(m, oraculo, ordem + [c])
            chaves.append((c, novas, float(reg.mean()), float(reg.median())))
        if any(novas > 0 for _, novas, _, _ in chaves):
            escolhido = min(chaves, key=lambda x: (-x[1], x[2], x[0]))
            criterio = "cobertura"
        else:
            escolhido = min(chaves, key=lambda x: (x[2], x[3], x[0]))
            criterio = "regret"
        c = escolhido[0]
        ordem.append(c)
        cobertas |= cobre[c]
        reg = _regret(m, oraculo, ordem)
        linhas.append(
            {
                "k": len(ordem),
                "metodo": c,
                "familia": familias[c],
                "criterio": criterio,
                "novas_cobertas": escolhido[1],
                "cobertura": float(cobertas.mean()),
                "regret_medio": float(reg.mean()),
                "regret_mediano": float(reg.median()),
                "regret_p75": float(reg.quantile(0.75)),
                "regret_max": float(reg.max()),
            }
        )
    curva = pd.DataFrame(linhas)
    return ResultadoPool(
        pool=ordem[:tamanho],
        curva=curva,
        parametros={
            "eps": eps,
            "max_por_familia": max_por_familia,
            "tamanho": tamanho,
            "n_series": int(len(m)),
            "n_candidatos": len(candidatos),
        },
    )


def escolher_cotovelo(
    curva: pd.DataFrame, faixa: tuple[int, int] = (5, 8), alvo: int = 6, tol_mediano: float = 1.0,
    tol_medio_frac: float = 0.05,
) -> tuple[int, str]:
    """Menor k na faixa em que o PROXIMO metodo acrescenta pouco: ganho no
    regret mediano < tol_mediano pontos E ganho no regret medio < tol_medio_frac
    do regret medio com k=1, com a cobertura ja no maximo alcancavel pela
    curva (100% quando os candidatos permitem). Sem k assim, `alvo`."""
    c = curva.set_index("k")
    base = c["regret_medio"].iloc[0]
    cobertura_max = c["cobertura"].max()
    for k in range(faixa[0], faixa[1] + 1):
        if k not in c.index:
            break
        if k + 1 not in c.index:
            return k, f"k={k}: ultimo tamanho possivel dentro da faixa (candidatos/teto por familia esgotados)"
        ganho_med = c.loc[k, "regret_mediano"] - c.loc[k + 1, "regret_mediano"]
        ganho_mean = c.loc[k, "regret_medio"] - c.loc[k + 1, "regret_medio"]
        if c.loc[k, "cobertura"] >= cobertura_max and ganho_med < tol_mediano and ganho_mean < tol_medio_frac * base:
            return k, (
                f"k={k}: cobertura ja no maximo alcancavel ({cobertura_max:.0%}); o {k + 1}o metodo reduz o regret mediano em "
                f"{ganho_med:.2f} (< {tol_mediano}) e o medio em {ganho_mean:.2f} "
                f"(< {tol_medio_frac:.0%} do regret medio com k=1 = {tol_medio_frac * base:.2f})"
            )
    return alvo, f"nenhum k em {faixa} satisfez o criterio; usado o alvo k={alvo}"


# ---------------------------------------------------------------------------
# Passo 4: baselines e empates
# ---------------------------------------------------------------------------


def _resumo(reg: pd.Series) -> dict:
    return {"regret_medio": float(reg.mean()), "regret_mediano": float(reg.median()), "regret_max": float(reg.max())}


def regret_baselines(matriz: pd.DataFrame, metodos=None) -> pd.DataFrame:
    """Regret contra o oraculo de TODAS as colunas de `matriz`, escolhendo so
    dentro de `metodos` (default: todas)."""
    metodos = list(matriz.columns if metodos is None else metodos)
    oraculo = matriz.max(axis=1)
    sub = matriz[metodos]
    ranks = ranks_por_bloco(sub).mean()

    single_best = sub.mean().idxmax()
    vitorias = sub.eq(sub.max(axis=1), axis=0).sum()
    max_v = vitorias.max()
    mais_frequente = ranks[vitorias[vitorias == max_v].index].idxmin()

    linhas = [
        {"baseline": "oraculo_do_conjunto", "metodo": "-", **_resumo(oraculo - sub.max(axis=1))},
        {"baseline": "single_best_media", "metodo": single_best, **_resumo(oraculo - sub[single_best])},
        {
            "baseline": "vencedor_mais_frequente",
            "metodo": f"{mais_frequente} ({int(max_v)} series)",
            **_resumo(oraculo - sub[mais_frequente]),
        },
        # esperanca analitica: escolha uniforme entre os metodos do conjunto
        {"baseline": "aleatorio_esperanca", "metodo": "-", **_resumo(oraculo - sub.mean(axis=1))},
    ]
    return pd.DataFrame(linhas)


def taxa_empates(matriz: pd.DataFrame, eps: float = 5.0) -> dict:
    ordenado = np.sort(matriz.to_numpy(), axis=1)
    gap = ordenado[:, -1] - ordenado[:, -2]
    return {"eps": eps, "n_series": int(len(gap)), "frac_empate": float((gap <= eps).mean()),
            "gap_mediano": float(np.median(gap))}


# ---------------------------------------------------------------------------
# Figuras
# ---------------------------------------------------------------------------


def plotar_diagrama_cd(ranks_medios: pd.Series, cd: float, caminho: Path, titulo: str) -> None:
    """Diagrama de diferenca critica no estilo de Demsar (2006): eixo de rank,
    metodos pendurados a esquerda (melhores) e a direita, barras grossas ligando
    grupos maximais cuja amplitude de rank <= CD."""
    rm = ranks_medios.sort_values()
    nomes, valores = rm.index.tolist(), rm.to_numpy()
    k = len(rm)
    metade = (k + 1) // 2

    grupos = []
    for i in range(k):
        j = i
        while j + 1 < k and valores[j + 1] - valores[i] <= cd:
            j += 1
        if j > i and not any(a <= i and b >= j for a, b in grupos):
            grupos.append((i, j))

    altura = 1.2 + 0.28 * metade + 0.18 * len(grupos)
    fig, ax = plt.subplots(figsize=(9, altura))
    lo, hi = 1, k
    y_eixo = 0.0
    ax.plot([lo, hi], [y_eixo, y_eixo], color=COR_TEXTO, linewidth=1)
    for t in range(lo, hi + 1):
        ax.plot([t, t], [y_eixo, y_eixo + 0.08], color=COR_TEXTO, linewidth=1)
        ax.text(t, y_eixo + 0.14, str(t), ha="center", va="bottom", fontsize=8, color=COR_TEXTO_2)

    # barra de CD
    ax.plot([lo, lo + cd], [y_eixo + 0.55, y_eixo + 0.55], color=COR_TEXTO, linewidth=1.5)
    ax.text(lo + cd / 2, y_eixo + 0.62, f"CD = {cd:.2f}", ha="center", va="bottom", fontsize=8)

    passo = 0.28
    y_grupos = -0.12
    for n_g, (i, j) in enumerate(grupos):
        y = y_grupos - 0.14 * n_g
        ax.plot([valores[i] - 0.05, valores[j] + 0.05], [y, y], color=COR_ACENTO, linewidth=3,
                solid_capstyle="round")
    y0 = y_grupos - 0.14 * len(grupos) - 0.15
    for idx, (nome, v) in enumerate(zip(nomes, valores)):
        if idx < metade:
            y = y0 - passo * idx
            x_txt, ha = lo - 0.4, "right"
        else:
            y = y0 - passo * (k - 1 - idx)
            x_txt, ha = hi + 0.4, "left"
        ax.plot([v, v, x_txt], [y_eixo, y, y], color=COR_NEUTRA, linewidth=0.8)
        ax.text(x_txt + (-0.1 if ha == "right" else 0.1), y, f"{nome} ({v:.2f})", ha=ha, va="center",
                fontsize=8, color=COR_TEXTO)

    ax.set_xlim(lo - 5.5, hi + 5.5)
    ax.set_ylim(y0 - passo * metade - 0.1, y_eixo + 0.9)
    ax.axis("off")
    ax.set_title(titulo, fontsize=10, color=COR_TEXTO)
    fig.tight_layout()
    fig.savefig(caminho, dpi=200)
    plt.close(fig)


def plotar_spearman(rho: pd.DataFrame, ordem: list[str], rho_max: float, caminho: Path, titulo: str) -> None:
    r = rho.loc[ordem, ordem]
    fig, ax = plt.subplots(figsize=(8.5, 7.5))
    im = ax.imshow(r.to_numpy(), cmap=CMAP_DIVERGENTE, vmin=-1, vmax=1)
    ax.set_xticks(range(len(ordem)))
    ax.set_yticks(range(len(ordem)))
    ax.set_xticklabels(ordem, rotation=90, fontsize=8)
    ax.set_yticklabels(ordem, fontsize=8)
    for i in range(len(ordem)):
        for j in range(len(ordem)):
            v = r.iloc[i, j]
            if i != j and v > rho_max:
                ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, edgecolor=COR_TEXTO, linewidth=1.5))
            if i != j and abs(v) >= 0.7:
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=5.5, color=COR_TEXTO)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cb.set_label("rho de Spearman (ao longo das series)")
    ax.set_title(
        f"{titulo}\nordem = rank medio; contorno = rho > {rho_max}; valores so para |rho| >= 0.7",
        fontsize=10,
    )
    fig.tight_layout()
    fig.savefig(caminho, dpi=200)
    plt.close(fig)


def plotar_curva_regret(curvas: dict[str, pd.DataFrame], k_escolhido: int, caminho: Path) -> None:
    """Pequenos multiplos (regret medio, regret mediano, cobertura) x tamanho
    do pool. `curvas`: rotulo -> curva; a primeira e a principal (acento azul),
    a segunda (se houver) e a sensibilidade (cinza tracejado)."""
    fig, eixos = plt.subplots(1, 3, figsize=(13, 4.2))
    paineis = [
        ("regret_medio", "Regret medio vs. oraculo dos 19", "pontos NAB normalizados", 1),
        ("regret_mediano", "Regret mediano vs. oraculo dos 19", "pontos NAB normalizados", 1),
        ("cobertura", "Series cobertas (score >= max - eps)", "%", 100),
    ]
    estilos = [dict(color=COR_ACENTO, linestyle="-"), dict(color=COR_SECUNDARIA, linestyle="-."),
               dict(color=COR_NEUTRA, linestyle="--")]
    k_max = max(int(c["k"].max()) for c in curvas.values())
    for ax, (col, titulo, ylab, fator) in zip(eixos, paineis):
        for i, ((rotulo, curva), estilo) in enumerate(zip(curvas.items(), estilos)):
            ax.plot(curva["k"], fator * curva[col], linewidth=2.5 if i == 0 else 1.5, marker="o",
                    markersize=6 if i == 0 else 4, label=rotulo, zorder=10 - i, **estilo)
        ax.set_title(titulo, fontsize=10)
        ax.set_xlabel("Tamanho do pool (k)")
        ax.set_ylabel(ylab)
        ax.set_xticks(range(1, k_max + 1))
        ax.axvline(k_escolhido, color=COR_TEXTO_2, linestyle=":", linewidth=1)
        ax.grid(axis="y", color="#e5e4e0", linewidth=0.6)
        ax.set_ylim(bottom=0)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    eixos[2].set_ylim(0, 105)
    eixos[0].text(k_escolhido + 0.1, eixos[0].get_ylim()[1] * 0.92, f"pool final k={k_escolhido}", fontsize=8,
                  color=COR_TEXTO_2)
    principal = next(iter(curvas.values()))
    for _, lin in principal.iterrows():
        eixos[0].annotate(lin["metodo"], (lin["k"], lin["regret_medio"]), xytext=(4, 6), textcoords="offset points",
                          fontsize=6.5, rotation=30, color=COR_TEXTO_2)
    eixos[2].legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(caminho, dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Orquestracao
# ---------------------------------------------------------------------------


def _json(obj):
    if isinstance(obj, pd.Series):
        return {k: float(v) for k, v in obj.items()}
    raise TypeError(type(obj))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--nab-scores", default="results/etapa1/nab_scores.csv")
    parser.add_argument("--saida", default="results/etapa1/selecao_finalistas")
    parser.add_argument("--rho-max", type=float, default=0.9)
    parser.add_argument("--base-redundancia", choices=["ranks", "scores"], default="ranks")
    parser.add_argument("--eps", type=float, default=5.0)
    parser.add_argument("--min-unicas", type=int, default=1,
                        help="series descobertas que um metodo eliminado precisa cobrir para ser resgatado")
    parser.add_argument("--max-por-familia", type=int, default=2)
    parser.add_argument("--k", type=int, default=6,
                        help="tamanho do pool final (decisao registrada: 6); 0 = usar o cotovelo da curva")
    parser.add_argument("--alvo", type=int, default=6)
    parser.add_argument("--faixa", type=int, nargs=2, default=[5, 8])
    parser.add_argument("--tamanho-curva", type=int, default=10)
    args = parser.parse_args()

    saida = Path(args.saida)
    tab, fig = saida / "tabelas", saida / "figuras"
    tab.mkdir(parents=True, exist_ok=True)
    fig.mkdir(parents=True, exist_ok=True)

    nab = pd.read_csv(args.nab_scores)
    faltando = set(nab["metodo"]) - set(FAMILIAS)
    if faltando:
        raise ValueError(f"metodos sem familia definida: {sorted(faltando)}")

    # --- Passo 1 ---
    formas = fixar_forma_por_metodo(nab)
    formas.to_csv(tab / "forma_por_metodo.csv", index=False)
    forma_por_metodo = formas[formas["escolhida"]].set_index("metodo")["forma_limiar"].to_dict()

    fr_formas, formas_resumo, nem_formas = comparar_formas(nab)
    formas_resumo.rename_axis("forma_limiar").to_csv(tab / "comparacao_formas_ranks.csv")
    nem_formas.to_csv(tab / "comparacao_formas_nemenyi.csv")
    plotar_diagrama_cd(fr_formas["ranks_medios"], fr_formas["cd_nemenyi"], fig / "diagrama_cd_formas.png",
                       f"Formas de limiarizacao -- Nemenyi (alfa={ALFA}, {fr_formas['n_blocos']} blocos serie x metodo)")

    matriz = matriz_forma_fixada(nab, forma_por_metodo)
    matriz.to_csv(tab / "matriz_forma_fixada.csv")
    chave = pd.Series(forma_por_metodo, name="forma_limiar").rename_axis("metodo").reset_index()
    linhas_fixadas = nab.merge(chave, on=["metodo", "forma_limiar"])

    # --- Passo 2 ---
    inviaveis = filtrar_inviaveis(linhas_fixadas)
    inviaveis.to_csv(tab / "filtro_a_inviaveis.csv")
    elim_a = inviaveis.index[inviaveis["inviavel"]].tolist()

    filtros = candidatos_pos_filtros(matriz, None, elim_a, args.rho_max, args.base_redundancia, args.eps,
                                     args.min_unicas)
    fr_metodos = filtros["friedman"]
    ranks_medios = fr_metodos["ranks_medios"]
    nemenyi_pvalores(matriz).to_csv(tab / "nemenyi_metodos.csv")
    plotar_diagrama_cd(ranks_medios, fr_metodos["cd_nemenyi"], fig / "diagrama_cd_metodos.png",
                       f"19 metodos (forma fixada) -- Nemenyi (alfa={ALFA}, N={fr_metodos['n_blocos']} series)")

    rho_ranks = correlacao_metodos(matriz, "ranks")
    rho_scores = correlacao_metodos(matriz, "scores")
    rho_ranks.to_csv(tab / "spearman_metodos_ranks.csv")
    rho_scores.to_csv(tab / "spearman_metodos_scores.csv")
    filtros["pares_redundantes"].to_csv(tab / "filtro_b_redundancia.csv", index=False)
    # comparacao: o que o filtro b eliminaria se fosse sobre os scores brutos
    pares_scores, red_scores = filtrar_redundantes(matriz, ranks_medios, args.rho_max, "scores")
    pares_scores.to_csv(tab / "filtro_b_redundancia_sobre_scores.csv", index=False)
    ordem = ranks_medios.index.tolist()
    plotar_spearman(rho_ranks, ordem, args.rho_max, fig / "matriz_spearman.png",
                    "Spearman sobre o rank dentro de cada serie (base do filtro b)")
    plotar_spearman(rho_scores, ordem, args.rho_max, fig / "matriz_spearman_scores.png",
                    "Spearman sobre o score bruto (comparacao; inflado pela dificuldade da serie)")

    filtros["inferioridade"].rename_axis("metodo").to_csv(tab / "filtro_c_inferioridade.csv")
    resgatados = filtros["resgatados"]
    resgatados.to_csv(tab / "resgate_contribuicao_marginal.csv", index=False)
    candidatos = filtros["candidatos"]
    sobreviventes = filtros["sobreviventes"]

    status = pd.DataFrame(index=ranks_medios.index)
    status["forma_limiar"] = [forma_por_metodo[m] for m in status.index]
    status["familia"] = [FAMILIAS[m] for m in status.index]
    status["rank_medio"] = ranks_medios
    status["score_mediano"] = matriz.median()[status.index]
    status["n_vitorias"] = matriz.eq(matriz.max(axis=1), axis=0).sum()[status.index]
    status["n_series_cobertas"] = matriz.ge(matriz.max(axis=1) - args.eps, axis=0).sum()[status.index]
    status["elim_a_inviavel"] = status.index.isin(elim_a)
    status["elim_b_redundante"] = status.index.isin(filtros["redundantes"])
    status["elim_c_inferior"] = status.index.isin(filtros["inferiores"])
    status["resgatado"] = status.index.isin(resgatados["metodo"])
    status["candidato"] = status.index.isin(candidatos)
    status.rename_axis("metodo").to_csv(tab / "status_filtros.csv")

    # --- Passo 3 ---
    res = selecionar_pool(matriz, None, args.eps, args.max_por_familia, max(args.k, args.alvo), candidatos,
                          tamanho_curva=args.tamanho_curva)
    k_cotovelo, justificativa = escolher_cotovelo(res.curva, tuple(args.faixa), args.alvo)
    k_final = args.k if args.k > 0 else k_cotovelo
    pool = res.curva["metodo"].tolist()[:k_final]
    res.curva.to_csv(tab / "curva_regret_pool.csv", index=False)
    # Sensibilidade: (i) so sobreviventes, sem resgate; (ii) os 19 sem filtro nenhum.
    sem_resgate = selecionar_pool(matriz, None, args.eps, args.max_por_familia, args.alvo, sobreviventes,
                                  tamanho_curva=args.tamanho_curva)
    sem_resgate.curva.to_csv(tab / "curva_regret_pool_sem_resgate.csv", index=False)
    sens = selecionar_pool(matriz, None, args.eps, args.max_por_familia, args.alvo, None,
                           tamanho_curva=args.tamanho_curva)
    sens.curva.to_csv(tab / "curva_regret_pool_sem_filtros.csv", index=False)
    k_sens, just_sens = escolher_cotovelo(sens.curva, tuple(args.faixa), args.alvo)
    plotar_curva_regret(
        {
            f"filtros + resgate ({len(candidatos)} candidatos)": res.curva,
            f"so sobreviventes, sem resgate ({len(sobreviventes)})": sem_resgate.curva,
            "19 sem filtros": sens.curva,
        },
        k_final, fig / "curva_regret_pool.png",
    )
    pool_df = status.loc[pool, ["forma_limiar", "familia", "rank_medio", "score_mediano", "resgatado"]]
    pool_df.rename_axis("metodo").to_csv(tab / "pool_final.csv")

    # --- Passo 4 ---
    base19 = regret_baselines(matriz)
    base19.insert(0, "conjunto", "19_metodos")
    basepool = regret_baselines(matriz, pool)
    basepool.insert(0, "conjunto", "pool_final")
    baselines = pd.concat([base19, basepool], ignore_index=True)
    baselines.to_csv(tab / "baselines_regret.csv", index=False)
    empates = {
        "19_metodos_forma_fixada": taxa_empates(matriz, args.eps),
        "pool_final": taxa_empates(matriz[pool], args.eps),
        **{f"19_metodos_{f}": taxa_empates(nab[nab.forma_limiar == f].pivot(
            index="serie", columns="metodo", values="score_normalizado"), args.eps) for f in FORMAS_LIMIAR},
    }

    resumo = {
        "entrada": args.nab_scores,
        "parametros": {
            "rho_max": args.rho_max, "base_redundancia": args.base_redundancia, "eps": args.eps,
            "min_unicas_resgate": args.min_unicas, "max_por_familia": args.max_por_familia, "k": args.k,
            "alvo": args.alvo, "faixa": args.faixa, "alfa": ALFA,
            "limite_tempo_absoluto_s": LIMITE_TEMPO_ABSOLUTO_S, "limite_tempo_relativo": LIMITE_TEMPO_RELATIVO,
            "escala": "score_normalizado (NAB por serie; 0=nulo, 100=perfeito, sem limite inferior)",
        },
        "passo1_forma_por_metodo": forma_por_metodo,
        "passo1_comparacao_formas": {k: v for k, v in fr_formas.items()},
        "passo2_friedman_metodos": fr_metodos,
        "passo2_eliminados": {"a_inviaveis": elim_a, "b_redundantes": filtros["redundantes"],
                              "b_redundantes_se_fosse_sobre_scores": red_scores,
                              "c_inferiores": filtros["inferiores"]},
        "passo2_sobreviventes": sobreviventes,
        "passo2_resgatados": resgatados.to_dict(orient="records"),
        "passo2_candidatos": candidatos,
        "passo3_pool_final": {m: {"forma": forma_por_metodo[m], "familia": FAMILIAS[m]} for m in pool},
        "passo3_k": k_final,
        "passo3_cotovelo_pela_regra": {"k": k_cotovelo, "justificativa": justificativa},
        "passo3_sensibilidade": {
            "sem_resgate": sem_resgate.curva["metodo"].tolist(),
            "sem_filtros": sens.curva["metodo"].tolist(), "sem_filtros_k_cotovelo": k_sens,
            "sem_filtros_justificativa": just_sens,
        },
        "passo4_empates": empates,
    }
    with open(saida / "resumo_selecao.json", "w", encoding="utf-8") as f:
        json.dump(resumo, f, indent=2, ensure_ascii=False, default=_json)

    pd.set_option("display.width", 160)
    print("Forma fixada:", forma_por_metodo)
    print(f"Formas: chi2={fr_formas['chi2_friedman']:.2f} F_ID={fr_formas['f_iman_davenport']:.2f} "
          f"p={fr_formas['p_iman_davenport']:.2e} CD={fr_formas['cd_nemenyi']:.3f}")
    print(formas_resumo.round(3))
    print(f"Metodos: chi2={fr_metodos['chi2_friedman']:.2f} F_ID={fr_metodos['f_iman_davenport']:.2f} "
          f"p={fr_metodos['p_iman_davenport']:.2e} CD={fr_metodos['cd_nemenyi']:.3f}")
    pd.set_option("display.max_columns", 20)
    print(status.round(2).to_string())
    print("Redundantes (ranks):", filtros["redundantes"], "| se fosse sobre scores:", red_scores)
    print(resgatados.to_string())
    print(res.curva.round(2).to_string())
    print("Pool final:", pool, "| k =", k_final, "| cotovelo pela regra:", k_cotovelo, "-", justificativa)
    print(sens.curva.round(2).to_string())
    print("Sensibilidade (sem filtros):", k_sens, just_sens)
    print(baselines.round(2))
    print(json.dumps(empates, indent=1))


if __name__ == "__main__":
    main()
