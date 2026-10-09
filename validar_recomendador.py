"""Fase D: valida o recomendador por similaridade (src/recomendador.py) por
leave-one-GROUP-out ANINHADO sobre a base de conhecimento
(data/base_conhecimento/, gerada por construir_base_conhecimento.py).

Grupos (`src/grupos_series.py`, `--agrupamento`, default "base"): series
que nao podem ficar separadas entre treino e teste -- no UCR, as variantes
DISTORTED/NOISE/original da mesma serie-base; no NAB, series da mesma
entidade (ex.: exchange-2 cpc/cpm). Com `--agrupamento serie` volta a ser o
leave-one-series-out antigo (usado so como diagnostico: ele infla o
resultado, porque a "gemea" da serie de teste fica no treino).

Para cada serie t (laco externo):
  - a base passa a ser as demais series FORA DO GRUPO de t (todas, ou so as
    informativas -- `--base`); a escala robusta do perfil e ajustada so nela;
  - laco interno (LOGO dentro da base de treino) escolhe os hiperparametros
    (numero de vizinhos k e peso uniforme/por distancia) pelo menor regret
    medio do top-6 (desempate: top-1);
  - o recomendador e os baselines produzem, cada um, uma lista ordenada dos
    19 metodos (cada um com uma forma de limiarizacao) para t, e mede-se a
    lista contra o desempenho real de t.

Baselines (todos ajustados so com as series de treino do fold):
  ranking_global       rank medio de cada opcao na base (= "single-best" em ordem)
  vencedor_frequente   opcoes ordenadas por numero de vitorias na base
  pool_estatico_faseC  os 6 da selecao da Fase C (selecionar_finalistas.py),
                       refeita no fold; depois dos 6, ordem global
  classificador_hgb    HistGradientBoosting prevendo o metodo vencedor a
                       partir do mesmo perfil; ordem por probabilidade
  aleatorio            ordem aleatoria (media de 300 sorteios)

Metricas por serie e por k = 1..19 (k primeiras opcoes da lista):
  regret@k  = U_max - max(U das k primeiras), com U = score_normalizado
              truncado em [-100, 100] (abaixo de -100 todo metodo e "inutil";
              sem truncar, o UCR chega a -4.9 milhoes e domina qualquer media)
  acerto@k  = alguma das k primeiras fica a ate 5 pontos do melhor real
  spearman  = ordem prevista dos 19 vs ordem real (melhor forma de cada metodo)
Recortes: todas as series, informativas (alguma opcao com score > 0), NAB, UCR.
Teste pareado de Wilcoxon (recomendador vs cada baseline) em regret@1, regret@6 e spearman:
  testes_wilcoxon.csv            1 par por serie (como antes)
  testes_wilcoxon_por_grupo.csv  1 par por grupo (media das series do grupo) -- o teste
                                 correto, ja que variantes da mesma serie nao sao independentes

Uso:
    python validar_recomendador.py --base informativas
    python validar_recomendador.py --base todas
    python validar_recomendador.py --base todas --agrupamento familia   # sensibilidade
    python validar_recomendador.py --base todas --agrupamento serie     # LOSO antigo
"""

from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial.distance import cdist
from sklearn.ensemble import HistGradientBoostingClassifier

from selecionar_finalistas import (
    candidatos_pos_filtros,
    fixar_forma_por_metodo,
    selecionar_pool,
)
from src.grupos_series import grupos
from src.recomendador import (
    FORMAS,
    BaseConhecimento,
    EscalonadorRobusto,
    ordem_por_rank_esperado,
    pesos_vizinhos,
)

K_GRADE = [1, 3, 5, 7, 10, 15, 20, 30]
PESOS = ["uniforme", "distancia"]
PISO, TETO = -100.0, 100.0
EPS = 5.0
K_ALVO = 6
N_SORTEIOS = 300

ABORDAGENS = ["recomendador_knn", "ranking_global", "vencedor_frequente", "pool_estatico_faseC",
              "classificador_hgb", "aleatorio"]
CORES = {
    "recomendador_knn": "#2a78d6",
    "ranking_global": "#eb6834",
    "vencedor_frequente": "#eda100",
    "pool_estatico_faseC": "#1baf7a",
    "classificador_hgb": "#4a3aa7",
    "aleatorio": "#8a8984",
}


def carregar_base(pasta: str = "data/base_conhecimento") -> BaseConhecimento:
    perfis = pd.read_csv(Path(pasta) / "perfis.csv", index_col=0)
    desempenho = pd.read_csv(Path(pasta) / "desempenho.csv")
    return BaseConhecimento(perfis.drop(columns=["origem"], errors="ignore"), desempenho)


# ---------------------------------------------------------------------------
# Metricas de uma lista ordenada de opcoes
# ---------------------------------------------------------------------------


def metricas_ordens(i: int, ordens: np.ndarray, S: np.ndarray, U: np.ndarray, n_met: int,
                    com_spearman: bool = True) -> dict:
    """ordens: (C, n_met) indices de opcao. Devolve regret/acerto (C, n_met) e spearman (C,)."""
    u = U[i, ordens]
    regret = U[i].max() - np.maximum.accumulate(u, axis=-1)
    acerto = np.logical_or.accumulate(S[i, ordens] >= S[i].max() - EPS, axis=-1)
    if not com_spearman:
        return {"regret": regret, "acerto": acerto}
    real = S[i].reshape(n_met, len(FORMAS)).max(axis=1)
    rank_real = stats.rankdata(-real)
    metodos = ordens // len(FORMAS)
    pos = np.empty_like(metodos)
    np.put_along_axis(pos, metodos, np.arange(n_met)[None, :].repeat(len(ordens), 0) + 1, axis=1)
    rho = np.array([stats.spearmanr(p, rank_real)[0] if np.ptp(rank_real) > 0 else np.nan for p in pos])
    return {"regret": regret, "acerto": acerto, "spearman": rho}


def ordens_knn(dist: np.ndarray, vizinhos: np.ndarray, R: np.ndarray, peso: str, n_met: int) -> np.ndarray:
    """Ordens para todos os k de K_GRADE de uma vez (prefixos cumulativos)."""
    kmax = min(max(K_GRADE), len(vizinhos))
    idx, d = vizinhos[:kmax], dist[:kmax]
    w = pesos_vizinhos(d, peso)
    acum_wr = np.cumsum(w[:, None] * R[idx], axis=0)
    acum_w = np.cumsum(w)
    ks = np.minimum(K_GRADE, kmax) - 1
    esperado = acum_wr[ks] / acum_w[ks, None]
    return ordem_por_rank_esperado(esperado, n_met)[0]


# ---------------------------------------------------------------------------
# Baselines
# ---------------------------------------------------------------------------


def ordem_por_chave(chave_opcao: np.ndarray, n_met: int) -> np.ndarray:
    """Menor chave = melhor; um metodo por posicao, na forma de menor chave."""
    return ordem_por_rank_esperado(chave_opcao[None, :], n_met)[0][0]


def chave_vitorias(S_tr: np.ndarray, rank_global: np.ndarray) -> np.ndarray:
    vitorias = (S_tr >= S_tr.max(axis=1, keepdims=True) - 1e-9).sum(axis=0)
    return -vitorias + rank_global / 1000.0


def ordem_pool_faseC(base: BaseConhecimento, treino: list[str], chave_global: np.ndarray, n_met: int) -> np.ndarray:
    longo = base.desempenho[base.desempenho["serie"].isin(treino)]
    formas = fixar_forma_por_metodo(longo)
    forma_por_metodo = formas[formas["escolhida"]].set_index("metodo")["forma_limiar"].to_dict()
    matriz = pd.DataFrame(
        {m: base.scores.loc[treino, (m, forma_por_metodo[m])].to_numpy() for m in base.metodos}, index=treino
    )
    filtros = candidatos_pos_filtros(matriz, None, (), 0.9, "ranks", EPS, 1)
    pool = selecionar_pool(matriz, None, EPS, 2, K_ALVO, filtros["candidatos"], tamanho_curva=K_ALVO).pool
    opcoes = [base.metodos.index(m) * len(FORMAS) + FORMAS.index(forma_por_metodo[m]) for m in pool]
    resto = [o for o in ordem_por_chave(chave_global, n_met) if o // len(FORMAS) not in {x // len(FORMAS) for x in opcoes}]
    return np.array(opcoes + resto)


def ordem_classificador(X_tr, S_tr, R_tr, x_t, chave_freq, n_met) -> np.ndarray:
    rank_global = R_tr.mean(axis=0)
    # rotulo = metodo da melhor opcao (empate: melhor rank global)
    chave = np.where(S_tr >= S_tr.max(axis=1, keepdims=True) - 1e-9, rank_global[None, :], np.inf)
    y = chave.argmin(axis=1) // len(FORMAS)
    prob = np.zeros(n_met)
    if len(np.unique(y)) == 1:
        prob[y[0]] = 1.0
    else:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            clf = HistGradientBoostingClassifier(random_state=0).fit(X_tr, y)
        prob[clf.classes_] = clf.predict_proba(x_t[None, :])[0]
    # forma de cada metodo: a de mais vitorias (chave_freq); ordem dos metodos: probabilidade
    e = chave_freq.reshape(n_met, len(FORMAS))
    forma = e.argmin(axis=1)
    melhor_global = rank_global.reshape(n_met, len(FORMAS)).min(axis=1)
    ordem_m = np.lexsort((melhor_global, -prob))
    return ordem_m * len(FORMAS) + forma[ordem_m]


# ---------------------------------------------------------------------------
# Validacao aninhada leave-one-group-out
# ---------------------------------------------------------------------------


def grupos_da_base(base: BaseConhecimento, agrupamento: str) -> np.ndarray:
    return np.array(grupos(base.series, base.origem.tolist(), agrupamento))


def vizinhos_fora_do_grupo(ordem: np.ndarray, indices: np.ndarray, g: np.ndarray, grupo: str) -> np.ndarray:
    """Filtra `ordem` (posicoes em `indices`) tirando as series do `grupo`."""
    return ordem[g[indices[ordem]] != grupo]


def avaliar(
    base: BaseConhecimento, usar_base: str, rng: np.random.Generator, agrupamento: str = "base"
) -> tuple[pd.DataFrame, pd.DataFrame]:
    series = base.series
    n, n_met = len(series), len(base.metodos)
    g = grupos_da_base(base, agrupamento)
    P = base.perfis.to_numpy()
    S = base.scores.to_numpy()
    R = base.ranks.to_numpy()
    U = np.clip(S, PISO, TETO)
    informativa = S.max(axis=1) > 0
    elegivel_base = informativa if usar_base == "informativas" else np.ones(n, bool)

    linhas, configs = [], []
    t0 = time.time()
    for t in range(n):
        treino = np.flatnonzero(elegivel_base & (g != g[t]))
        esc = EscalonadorRobusto().ajustar(P[treino])
        Z = esc.transformar(P)

        # --- laco interno: escolhe (k, peso) ---
        D = cdist(Z[treino], Z[treino])
        soma = {(k, p): np.zeros(2) for k in K_GRADE for p in PESOS}
        for a in range(len(treino)):
            ordem_viz = vizinhos_fora_do_grupo(np.argsort(D[a], kind="stable"), treino, g, g[treino[a]])
            for p in PESOS:
                ords = ordens_knn(D[a, ordem_viz], treino[ordem_viz], R, p, n_met)
                reg = metricas_ordens(treino[a], ords, S, U, n_met, False)["regret"]
                for j, k in enumerate(K_GRADE):
                    soma[(k, p)] += [reg[j, K_ALVO - 1], reg[j, 0]]
        (k_esc, p_esc) = min(soma, key=lambda c: (soma[c][0], soma[c][1], c[0]))
        configs.append({"serie": series[t], "grupo": g[t], "n_treino": len(treino), "k": k_esc, "peso": p_esc})

        # --- recomendador na serie t ---
        d_t = cdist(Z[t : t + 1], Z[treino])[0]
        ov = np.argsort(d_t, kind="stable")
        ords = ordens_knn(d_t[ov], treino[ov], R, p_esc, n_met)
        ordens = {"recomendador_knn": ords[K_GRADE.index(k_esc)]}

        # --- baselines ---
        rank_global = R[treino].mean(axis=0)
        chave_freq = chave_vitorias(S[treino], rank_global)
        ordens["ranking_global"] = ordem_por_chave(rank_global, n_met)
        ordens["vencedor_frequente"] = ordem_por_chave(chave_freq, n_met)
        ordens["pool_estatico_faseC"] = ordem_pool_faseC(base, [series[i] for i in treino], rank_global, n_met)
        ordens["classificador_hgb"] = ordem_classificador(P[treino], S[treino], R[treino], P[t], chave_freq, n_met)

        for nome, ordem in ordens.items():
            m = metricas_ordens(t, ordem[None, :], S, U, n_met)
            linhas.append(_linha(series[t], base.origem.iloc[t], informativa[t], nome, m, 0))
        sorteios = np.stack([
            rng.permutation(n_met) * len(FORMAS) + rng.integers(0, len(FORMAS), n_met) for _ in range(N_SORTEIOS)
        ])
        m = metricas_ordens(t, sorteios, S, U, n_met)
        linhas.append(_linha(series[t], base.origem.iloc[t], informativa[t], "aleatorio",
                             {"regret": m["regret"].mean(0, keepdims=True),
                              "acerto": m["acerto"].mean(0, keepdims=True),
                              "spearman": np.array([np.nanmean(m["spearman"])])}, 0))
        if (t + 1) % 25 == 0:
            print(f"  {t + 1}/{n} series ({time.time() - t0:.0f}s)")
    return pd.DataFrame(linhas), pd.DataFrame(configs)


def _linha(serie, origem, informativa, nome, m, c) -> dict:
    lin = {"serie": serie, "origem": origem, "informativa": bool(informativa), "abordagem": nome,
           "spearman": float(m["spearman"][c])}
    for k in range(m["regret"].shape[1]):
        lin[f"regret@{k + 1}"] = float(m["regret"][c, k])
        lin[f"acerto@{k + 1}"] = float(m["acerto"][c, k])
    return lin


def config_final(base: BaseConhecimento, usar_base: str, agrupamento: str = "base") -> dict:
    """(k, peso) escolhidos por LOGO sobre a base inteira -- o que o
    recomendador usa em producao (recomendar.py / interface)."""
    n, n_met = len(base), len(base.metodos)
    g = grupos_da_base(base, agrupamento)
    S, R = base.scores.to_numpy(), base.ranks.to_numpy()
    U = np.clip(S, PISO, TETO)
    elegivel = np.flatnonzero(S.max(axis=1) > 0) if usar_base == "informativas" else np.arange(n)
    Z = EscalonadorRobusto().ajustar(base.perfis.to_numpy()[elegivel]).transformar(base.perfis.to_numpy()[elegivel])
    D = cdist(Z, Z)
    soma = {(k, p): np.zeros(2) for k in K_GRADE for p in PESOS}
    for a in range(len(elegivel)):
        ov = vizinhos_fora_do_grupo(np.argsort(D[a], kind="stable"), elegivel, g, g[elegivel[a]])
        for p in PESOS:
            reg = metricas_ordens(elegivel[a], ordens_knn(D[a, ov], elegivel[ov], R, p, n_met), S, U, n_met,
                                  False)["regret"]
            for j, k in enumerate(K_GRADE):
                soma[(k, p)] += [reg[j, K_ALVO - 1], reg[j, 0]]
    k, p = min(soma, key=lambda c: (soma[c][0], soma[c][1], c[0]))
    return {"base": usar_base, "agrupamento": agrupamento, "n_grupos_base": int(len(set(g[elegivel]))),
            "k_vizinhos": int(k), "peso": p, "n_series_base": int(len(elegivel)),
            "regret_medio_top6_loso": float(soma[(k, p)][0] / len(elegivel)),
            "regret_medio_top1_loso": float(soma[(k, p)][1] / len(elegivel))}


# ---------------------------------------------------------------------------
# Resumo, testes e figuras
# ---------------------------------------------------------------------------

RECORTES = {
    "todas": lambda d: d,
    "informativas": lambda d: d[d["informativa"]],
    "NAB": lambda d: d[d["origem"] == "NAB"],
    "UCR": lambda d: d[d["origem"] == "UCR"],
}


def resumir(por_serie: pd.DataFrame) -> pd.DataFrame:
    linhas = []
    for recorte, f in RECORTES.items():
        sub = f(por_serie)
        for nome in ABORDAGENS:
            s = sub[sub["abordagem"] == nome]
            linhas.append({
                "recorte": recorte, "abordagem": nome, "n_series": len(s),
                "regret@1_medio": s["regret@1"].mean(), "regret@1_mediano": s["regret@1"].median(),
                "regret@6_medio": s["regret@6"].mean(), "regret@6_mediano": s["regret@6"].median(),
                "acerto@1": s["acerto@1"].mean(), "acerto@3": s["acerto@3"].mean(),
                "acerto@6": s["acerto@6"].mean(), "spearman_medio": s["spearman"].mean(),
            })
    return pd.DataFrame(linhas)


def unidade_independente(agrupamento: str) -> str:
    """Nivel de grupo usado como unidade dos testes pareados: variantes da
    mesma serie-base nao sao pares independentes, mesmo quando a validacao
    foi por serie (diagnostico); com 'familia', a propria familia."""
    return "familia" if agrupamento == "familia" else "base"


def grupo_por_serie(por_serie: pd.DataFrame, nivel: str) -> dict:
    series = por_serie.drop_duplicates("serie")
    return dict(zip(series["serie"], grupos(series["serie"], series["origem"], nivel)))


def testes_pareados(por_serie: pd.DataFrame, grupo_de: dict | None = None) -> pd.DataFrame:
    """Wilcoxon pareado recomendador vs cada baseline. Com `grupo_de`
    (serie -> grupo), cada grupo vira UM par (media das diferencas das suas
    series), para nao inflar n com variantes da mesma serie."""
    linhas = []
    for recorte in ["todas", "informativas"]:
        sub = RECORTES[recorte](por_serie)
        # (metrica, sinal): sinal=-1 -> menor e melhor (regret); +1 -> maior e melhor (spearman)
        metricas = [("regret@1", -1), (f"regret@{K_ALVO}", -1), ("spearman", 1)]
        for nome in ABORDAGENS[1:]:
            for metrica, sinal in metricas:
                p = sub.pivot(index="serie", columns="abordagem", values=metrica)[["recomendador_knn", nome]].dropna()
                dif = p["recomendador_knn"] - p[nome]
                if grupo_de is not None:
                    dif = dif.groupby(dif.index.map(grupo_de)).mean()
                if (dif != 0).sum() == 0:
                    est, pv = np.nan, 1.0
                else:
                    est, pv = stats.wilcoxon(dif, zero_method="zsplit")
                linhas.append({
                    "recorte": recorte, "metrica": metrica, "contra": nome, "n": len(dif),
                    "dif_media": dif.mean(), "dif_mediana": dif.median(),
                    "frac_recomendador_melhor": (sinal * dif > 0).mean(), "frac_empate": (dif == 0).mean(),
                    "frac_recomendador_pior": (sinal * dif < 0).mean(), "estatistica_W": est, "p_valor": pv,
                })
    return pd.DataFrame(linhas)


def plotar_curvas(por_serie: pd.DataFrame, caminho: Path, titulo_base: str) -> None:
    ks = np.arange(1, 20)
    fig, eixos = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
    for col, recorte in enumerate(["informativas", "todas"]):
        sub = RECORTES[recorte](por_serie)
        n = sub["serie"].nunique()
        for nome in ABORDAGENS:
            s = sub[sub["abordagem"] == nome]
            destaque = nome == "recomendador_knn"
            kw = dict(color=CORES[nome], linewidth=2.5 if destaque else 1.5, zorder=10 if destaque else 2,
                      marker="o" if destaque else None, markersize=4, label=nome)
            eixos[0, col].plot(ks, [s[f"regret@{k}"].mean() for k in ks], **kw)
            eixos[1, col].plot(ks, [100 * s[f"acerto@{k}"].mean() for k in ks], **kw)
        eixos[0, col].set_title(f"Regret medio @k -- series {recorte} (n={n})", fontsize=10)
        eixos[1, col].set_title(f"Acerto @k (melhor real a ate {EPS:g} pts) -- {recorte}", fontsize=10)
        eixos[0, col].set_ylabel("pontos NAB (utilidade em [-100, 100])")
        eixos[1, col].set_ylabel("% de series")
        eixos[1, col].set_ylim(0, 102)
        eixos[1, col].set_xlabel("k = numero de opcoes mostradas")
        for ax in eixos[:, col]:
            ax.axvline(K_ALVO, color="#52514e", linestyle=":", linewidth=1)
            ax.set_xticks(ks)
            ax.grid(axis="y", color="#e5e4e0", linewidth=0.6)
            ax.set_ylim(bottom=0)
            for s_ in ("top", "right"):
                ax.spines[s_].set_visible(False)
    eixos[1, 0].legend(frameon=False, fontsize=8, loc="lower right")
    fig.suptitle(f"Recomendador por similaridade vs. baselines (validacao aninhada; {titulo_base})", fontsize=11)
    fig.tight_layout()
    fig.savefig(caminho, dpi=200)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base-conhecimento", default="data/base_conhecimento")
    parser.add_argument("--base", choices=["informativas", "todas"], default="informativas",
                        help="series usadas como vizinhas/treino (a avaliacao e sempre sobre todas)")
    parser.add_argument("--agrupamento", choices=["base", "familia", "serie"], default="base",
                        help="grupos retirados juntos do treino (src/grupos_series.py); 'serie' = LOSO antigo")
    parser.add_argument("--saida", default="results/recomendador")
    parser.add_argument("--semente", type=int, default=0)
    parser.add_argument("--so-resumo", action="store_true",
                        help="recalcula resumo/testes/figura a partir do por_serie.csv ja salvo (sem rodar o LOSO)")
    args = parser.parse_args()

    nome = f"base_{args.base}" if args.agrupamento == "base" else f"base_{args.base}_grupo_{args.agrupamento}"
    saida = Path(args.saida) / nome
    titulo = f"base = {args.base}, grupos = {args.agrupamento}"
    (saida / "figuras").mkdir(parents=True, exist_ok=True)
    if args.so_resumo:
        por_serie = pd.read_csv(saida / "por_serie.csv")
        resumir(por_serie).to_csv(saida / "resumo.csv", index=False)
        testes_pareados(por_serie).to_csv(saida / "testes_wilcoxon.csv", index=False)
        testes_pareados(por_serie, grupo_por_serie(por_serie, unidade_independente(args.agrupamento))).to_csv(
            saida / "testes_wilcoxon_por_grupo.csv", index=False)
        plotar_curvas(por_serie, saida / "figuras" / "curvas_regret_acerto.png", titulo)
        print(f"resumo, testes e figura recalculados em {saida}")
        return
    base = carregar_base(args.base_conhecimento)
    print(f"base: {len(base)} series ({len(base.informativas)} informativas); usando '{args.base}' como vizinhas")

    print(f"agrupamento '{args.agrupamento}': {len(set(grupos_da_base(base, args.agrupamento)))} grupos")
    por_serie, configs = avaliar(base, args.base, np.random.default_rng(args.semente), args.agrupamento)
    por_serie.to_csv(saida / "por_serie.csv", index=False)
    configs.to_csv(saida / "config_por_fold.csv", index=False)
    resumo = resumir(por_serie)
    resumo.to_csv(saida / "resumo.csv", index=False)
    testes = testes_pareados(por_serie)
    testes.to_csv(saida / "testes_wilcoxon.csv", index=False)
    testes_grupo = testes_pareados(por_serie, grupo_por_serie(por_serie, unidade_independente(args.agrupamento)))
    testes_grupo.to_csv(saida / "testes_wilcoxon_por_grupo.csv", index=False)
    plotar_curvas(por_serie, saida / "figuras" / "curvas_regret_acerto.png", titulo)
    final = config_final(base, args.base, args.agrupamento)
    final["frequencia_config_nos_folds"] = configs.groupby(["k", "peso"]).size().sort_values(ascending=False) \
        .rename("n").reset_index().to_dict(orient="records")
    with open(saida / "config_final.json", "w", encoding="utf-8") as f:
        json.dump(final, f, indent=2, ensure_ascii=False)

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 20)
    print(resumo.round(3).to_string())
    print(testes.round(4).to_string())
    print(json.dumps(final, indent=1))


if __name__ == "__main__":
    main()
