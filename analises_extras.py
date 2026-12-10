"""Análises complementares da revisão da monografia (24/11/2026).

Não altera o pipeline (src/ e os scripts das fases ficam intactos): só lê a
base de conhecimento (data/base_conhecimento/) e reaproveita as funções de
validar_recomendador.py. Saídas em results/analises_extras/.

1. fallback   Recomendador com recurso ao ranking global quando a série nova
              está longe da base. O limiar de distância tau é escolhido no
              LAÇO INTERNO, como k e o peso: para cada quantil q da grade, tau
              = quantil q da distância ao vizinho mais próximo (fora do
              próprio grupo) entre as séries de treino; escolhe-se o q de
              menor regret@1 médio no treino (desempate: regret@6). q = "nunca"
              (sem recurso) faz parte da grade. Avaliado nos níveis base,
              familia e familia_nab_categoria (familia do UCR + categoria do NAB).
2. rq1        Desempenho relativo dos métodos por faixa de característica:
              tercis de medidas do perfil (calculados sobre os grupos base),
              rank médio dos 19 métodos (melhor forma de cada método) em cada
              tercil, Friedman por tercil e correlação de Spearman entre a
              medida e o rank de cada método (um ponto por grupo), com Holm.
3. ablacao    Recomendador sem cada grupo de medidas do perfil (LOGO aninhado,
              nível base), comparado ao perfil completo por Wilcoxon pareado
              por grupo, com Holm.
4. holm       Correção de Holm nos testes de Wilcoxon por grupo já salvos
              (results/recomendador/*/testes_wilcoxon_por_grupo.csv).

Uso:
    python analises_extras.py fallback rq1 ablacao holm
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial.distance import cdist

import validar_recomendador as vr
from src.grupos_series import familia_ucr, grupos
from src.recomendador import FORMAS, EscalonadorRobusto

SAIDA = Path("results/analises_extras")
QUANTIS = [None, 0.50, 0.75, 0.90, 0.95]  # None = nunca recorre ao ranking global

GRUPOS_PERFIL = {
    "tamanho": ["log10_n"],
    "memoria": ["acf1", "acf10", "acf1_diferencas", "aspereza"],
    "distribuicao": ["assimetria", "curtose", "frac_atipicos_robustos", "razao_valores_unicos", "frac_moda"],
    "tendencia_nivel": ["r2_tendencia_linear", "mudanca_nivel", "variabilidade_desvio_local"],
    "espectro_estacionariedade": ["entropia_espectral", "pico_espectral", "adf_estatistica"],
}


# ---------------------------------------------------------------------------
# utilidades
# ---------------------------------------------------------------------------


def holm(p: np.ndarray) -> np.ndarray:
    """p-valores ajustados por Holm (step-down), monotônicos."""
    p = np.asarray(p, float)
    m = len(p)
    ordem = np.argsort(p)
    ajust = np.empty(m)
    acum = 0.0
    for i, j in enumerate(ordem):
        acum = max(acum, min(1.0, (m - i) * p[j]))
        ajust[j] = acum
    return ajust


def grupos_nivel(base, nivel: str) -> np.ndarray:
    if nivel == "familia_nab_categoria":
        out = []
        for s, o in zip(base.series, base.origem.tolist()):
            out.append(f"UCR:{familia_ucr(s)}" if o == "UCR" else f"NAB:{s.split('__')[0]}")
        return np.array(out)
    return np.array(grupos(base.series, base.origem.tolist(), nivel))


def wilcoxon_por_grupo(a: pd.Series, b: pd.Series, grupo_de: dict) -> tuple[float, float, int]:
    dif = (a - b)
    dif = dif.groupby(dif.index.map(grupo_de)).mean()
    if (dif != 0).sum() == 0:
        return float(dif.mean()), 1.0, len(dif)
    return float(dif.mean()), float(stats.wilcoxon(dif, zero_method="zsplit").pvalue), len(dif)


# ---------------------------------------------------------------------------
# 1 + 3: LOGO aninhado do recomendador, com recurso por distância e/ou
#         subconjunto de colunas do perfil
# ---------------------------------------------------------------------------


def logo(base, g: np.ndarray, colunas: list[int] | None = None, com_fallback: bool = True,
         limite: int | None = None) -> pd.DataFrame:
    n, n_met = len(base.series), len(base.metodos)
    P = base.perfis.to_numpy()
    if colunas is not None:
        P = P[:, colunas]
    S = base.scores.to_numpy()
    R = base.ranks.to_numpy()
    U = np.clip(S, vr.PISO, vr.TETO)
    ki6, ki1 = vr.K_ALVO - 1, 0
    linhas = []
    t0 = time.time()
    for t in range(n if limite is None else limite):
        treino = np.flatnonzero(g != g[t])
        Z = EscalonadorRobusto().ajustar(P[treino]).transformar(P)
        D = cdist(Z[treino], Z[treino])
        gt = g[treino]
        soma_R_treino = R[treino].sum(axis=0)

        # laço interno: (k, peso) exatamente como validar_recomendador.avaliar
        soma = {(k, p): np.zeros(2) for k in vr.K_GRADE for p in vr.PESOS}
        reg_rec_inner = {}  # (k,p) -> (len(treino), 2) regrets @6, @1
        dnn = np.empty(len(treino))
        for a in range(len(treino)):
            ov = vr.vizinhos_fora_do_grupo(np.argsort(D[a], kind="stable"), treino, g, gt[a])
            dnn[a] = D[a, ov[0]]
            for p in vr.PESOS:
                reg = vr.metricas_ordens(treino[a], vr.ordens_knn(D[a, ov], treino[ov], R, p, n_met),
                                         S, U, n_met, False)["regret"]
                for j, k in enumerate(vr.K_GRADE):
                    soma[(k, p)] += [reg[j, ki6], reg[j, ki1]]
                    reg_rec_inner.setdefault((k, p), np.empty((len(treino), 2)))[a] = [reg[j, ki6], reg[j, ki1]]
        k_esc, p_esc = min(soma, key=lambda c: (soma[c][0], soma[c][1], c[0]))

        q_esc = None
        if com_fallback:
            # ranking global sem o grupo da série interna a (sem vazamento no laço interno)
            reg_glob_inner = np.empty((len(treino), 2))
            for grp in np.unique(gt):
                idx = np.flatnonzero(gt == grp)
                rg = (soma_R_treino - R[treino[idx]].sum(axis=0)) / (len(treino) - len(idx))
                ordem = vr.ordem_por_chave(rg, n_met)
                for a in idx:
                    reg = vr.metricas_ordens(treino[a], ordem[None, :], S, U, n_met, False)["regret"][0]
                    reg_glob_inner[a] = [reg[ki6], reg[ki1]]
            rr = reg_rec_inner[(k_esc, p_esc)]
            melhor = None
            for q in QUANTIS:
                usa_glob = np.zeros(len(treino), bool) if q is None else dnn > np.quantile(dnn, q)
                r = np.where(usa_glob[:, None], reg_glob_inner, rr)
                chave = (r[:, 1].mean(), r[:, 0].mean())  # regret@1, depois regret@6
                if melhor is None or chave < melhor[0]:
                    melhor = (chave, q)
            q_esc = melhor[1]

        # série de teste
        d_t = cdist(Z[t:t + 1], Z[treino])[0]
        ov = np.argsort(d_t, kind="stable")
        ord_rec = vr.ordens_knn(d_t[ov], treino[ov], R, p_esc, n_met)[vr.K_GRADE.index(k_esc)]
        ord_glob = vr.ordem_por_chave(R[treino].mean(axis=0), n_met)
        dnn_t = d_t[ov[0]]
        tau = np.inf if q_esc is None else float(np.quantile(dnn, q_esc))
        usa = bool(dnn_t > tau)
        ordens = {"recomendador": ord_rec, "ranking_global": ord_glob}
        if com_fallback:
            ordens["recomendador_fallback"] = ord_glob if usa else ord_rec
        for nome, ordem in ordens.items():
            m = vr.metricas_ordens(t, ordem[None, :], S, U, n_met)
            linhas.append({
                "serie": base.series[t], "origem": base.origem.iloc[t], "grupo": g[t], "abordagem": nome,
                "regret@1": m["regret"][0, 0], "regret@6": m["regret"][0, 5],
                "acerto@1": bool(m["acerto"][0, 0]), "acerto@6": bool(m["acerto"][0, 5]),
                "spearman": m["spearman"][0], "k": k_esc, "peso": p_esc,
                "q": "nunca" if q_esc is None else q_esc, "dnn": dnn_t, "tau": tau,
                "usou_global": usa if nome == "recomendador_fallback" else None,
            })
        if (t + 1) % 50 == 0:
            print(f"    {t + 1}/{n} ({time.time() - t0:.0f}s)", flush=True)
    return pd.DataFrame(linhas)


def resumo(df: pd.DataFrame) -> pd.DataFrame:
    return df.groupby("abordagem")[["regret@1", "regret@6", "acerto@1", "acerto@6", "spearman"]].mean()


def rodar_fallback(base) -> None:
    out = SAIDA / "fallback"
    out.mkdir(parents=True, exist_ok=True)
    tabela = []
    for nivel in ["base", "familia", "familia_nab_categoria"]:
        g = grupos_nivel(base, nivel)
        print(f"  fallback, nível {nivel}: {len(set(g))} grupos", flush=True)
        df = logo(base, g)
        df.to_csv(out / f"por_serie_{nivel}.csv", index=False)
        grupo_de = dict(zip(df["serie"], df["grupo"]))
        rs = resumo(df)
        piv = {m: df.pivot(index="serie", columns="abordagem", values=m) for m in ["regret@1", "regret@6", "spearman"]}
        fb = df[df["abordagem"] == "recomendador_fallback"]
        lin = {"nivel": nivel, "n_grupos": len(set(g)),
               "frac_usou_global": float(fb["usou_global"].mean()),
               "q_mais_frequente": str(fb["q"].mode().iloc[0]),
               "dist_q": json.dumps(fb["q"].astype(str).value_counts().to_dict())}
        for ab in ["recomendador", "recomendador_fallback", "ranking_global"]:
            for m in ["regret@1", "regret@6", "acerto@1", "spearman"]:
                lin[f"{ab}|{m}"] = float(rs.loc[ab, m])
        for contra in ["recomendador", "ranking_global"]:
            for m in ["regret@1", "regret@6", "spearman"]:
                d, p, ng = wilcoxon_por_grupo(piv[m]["recomendador_fallback"], piv[m][contra], grupo_de)
                lin[f"fallback_vs_{contra}|{m}|dif"] = d
                lin[f"fallback_vs_{contra}|{m}|p"] = p
        # a distância prevê quando o recomendador perde para o ranking global?
        rec = df[df["abordagem"] == "recomendador"].set_index("serie")
        ganho = piv["regret@1"]["ranking_global"] - piv["regret@1"]["recomendador"]  # >0: recomendador melhor
        rho, prho = stats.spearmanr(rec.loc[ganho.index, "dnn"], ganho)
        lin["spearman_dnn_vs_ganho_rec"] = float(rho)
        lin["p_spearman_dnn_vs_ganho_rec"] = float(prho)
        tabela.append(lin)
        print(f"    rec r@1={lin['recomendador|regret@1']:.2f} fb r@1={lin['recomendador_fallback|regret@1']:.2f} "
              f"glob r@1={lin['ranking_global|regret@1']:.2f} usou_global={lin['frac_usou_global']:.2f}", flush=True)
    pd.DataFrame(tabela).to_csv(out / "resumo.csv", index=False)


# ---------------------------------------------------------------------------
# 2: RQ1 por faixa de característica
# ---------------------------------------------------------------------------

MEDIDAS_RQ1 = ["acf1", "entropia_espectral", "r2_tendencia_linear", "frac_atipicos_robustos", "log10_n"]


def rodar_rq1(base) -> None:
    out = SAIDA / "rq1"
    out.mkdir(parents=True, exist_ok=True)
    S = base.scores
    n_met = len(base.metodos)
    # melhor forma de cada método, rank entre os 19 métodos dentro da série
    Sm = pd.DataFrame(S.to_numpy().reshape(len(S), n_met, len(FORMAS)).max(axis=2), index=S.index,
                      columns=base.metodos)
    inf = Sm.max(axis=1) > 0
    Rm = Sm.rank(axis=1, ascending=False, method="average")[inf]
    g = pd.Series(grupos_nivel(base, "base"), index=base.series)[inf]
    Rg = Rm.groupby(g).mean()                          # um ponto por grupo base
    Pg = base.perfis[inf].groupby(g).mean()
    linhas_t, linhas_c, linhas_f = [], [], []
    for med in MEDIDAS_RQ1:
        terc = pd.qcut(Pg[med], 3, labels=["baixo", "medio", "alto"])
        for faixa in ["baixo", "medio", "alto"]:
            sub = Rg[terc == faixa]
            fr = stats.friedmanchisquare(*[sub[c] for c in sub.columns])
            rm = sub.mean().sort_values()
            linhas_f.append({"medida": med, "faixa": faixa, "n_grupos": len(sub),
                             "limites": f"{Pg[med][terc == faixa].min():.3g}..{Pg[med][terc == faixa].max():.3g}",
                             "chi2": fr.statistic, "p": fr.pvalue,
                             "top3": "; ".join(f"{m} {v:.2f}" for m, v in rm.head(3).items())})
            for metodo, v in sub.mean().items():
                linhas_t.append({"medida": med, "faixa": faixa, "metodo": metodo, "rank_medio": v})
        for metodo in Rg.columns:
            rho, p = stats.spearmanr(Pg[med], Rg[metodo])
            linhas_c.append({"medida": med, "metodo": metodo, "rho": rho, "p": p})
    corr = pd.DataFrame(linhas_c)
    corr["p_holm"] = holm(corr["p"].to_numpy())  # família: todas as medidas x métodos
    pd.DataFrame(linhas_t).to_csv(out / "rank_por_tercil.csv", index=False)
    pd.DataFrame(linhas_f).to_csv(out / "friedman_por_tercil.csv", index=False)
    corr.sort_values("p").to_csv(out / "correlacoes.csv", index=False)
    print(f"  rq1: {int(inf.sum())} séries informativas, {len(Rg)} grupos; "
          f"{int((corr['p_holm'] < 0.05).sum())} correlações significativas após Holm", flush=True)


# ---------------------------------------------------------------------------
# 3: ablação de grupos de medidas do perfil
# ---------------------------------------------------------------------------


def rodar_ablacao(base) -> None:
    out = SAIDA / "ablacao"
    out.mkdir(parents=True, exist_ok=True)
    cols = list(base.perfis.columns)
    g = grupos_nivel(base, "base")
    completo = logo(base, g, None, com_fallback=False)
    completo = completo[completo["abordagem"] == "recomendador"].set_index("serie")
    grupo_de = dict(zip(completo.index, completo["grupo"]))
    linhas = [{"variante": "completo", "n_medidas": len(cols), **completo[["regret@1", "regret@6", "acerto@1", "spearman"]].mean().to_dict()}]
    for nome, med in GRUPOS_PERFIL.items():
        idx = [i for i, c in enumerate(cols) if c not in med]
        print(f"  ablação sem {nome} ({len(idx)} medidas)", flush=True)
        df = logo(base, g, idx, com_fallback=False)
        df = df[df["abordagem"] == "recomendador"].set_index("serie")
        lin = {"variante": f"sem_{nome}", "n_medidas": len(idx),
               **df[["regret@1", "regret@6", "acerto@1", "spearman"]].mean().to_dict()}
        for m in ["regret@1", "spearman"]:
            d, p, _ = wilcoxon_por_grupo(df[m], completo.loc[df.index, m], grupo_de)
            lin[f"dif_{m}"], lin[f"p_{m}"] = d, p
        linhas.append(lin)
    for nome, med in GRUPOS_PERFIL.items():
        if len(med) < 2:
            continue
        idx = [i for i, c in enumerate(cols) if c in med]
        print(f"  ablação só {nome} ({len(idx)} medidas)", flush=True)
        df = logo(base, g, idx, com_fallback=False)
        df = df[df["abordagem"] == "recomendador"].set_index("serie")
        lin = {"variante": f"so_{nome}", "n_medidas": len(idx),
               **df[["regret@1", "regret@6", "acerto@1", "spearman"]].mean().to_dict()}
        for m in ["regret@1", "spearman"]:
            d, p, _ = wilcoxon_por_grupo(df[m], completo.loc[df.index, m], grupo_de)
            lin[f"dif_{m}"], lin[f"p_{m}"] = d, p
        linhas.append(lin)
    tab = pd.DataFrame(linhas)
    for m in ["regret@1", "spearman"]:
        for pref in ("sem_", "so_"):
            msk = tab["variante"].str.startswith(pref)
            tab.loc[msk, f"p_holm_{m}"] = holm(tab.loc[msk, f"p_{m}"].to_numpy())
        continue
        msk = tab[f"p_{m}"].notna()
        tab.loc[msk, f"p_holm_{m}"] = holm(tab.loc[msk, f"p_{m}"].to_numpy())
    tab.to_csv(out / "resumo.csv", index=False)


# ---------------------------------------------------------------------------
# 4: Holm nos Wilcoxon por grupo já salvos
# ---------------------------------------------------------------------------


def rodar_holm() -> None:
    out = SAIDA / "holm"
    out.mkdir(parents=True, exist_ok=True)
    for pasta in sorted(Path("results/recomendador").glob("base_*")):
        arq = pasta / "testes_wilcoxon_por_grupo.csv"
        if not arq.exists():
            continue
        t = pd.read_csv(arq)
        t = t[t["contra"] != "aleatorio"].copy()
        t["p_holm"] = np.nan
        for (rec, met), idx in t.groupby(["recorte", "metrica"]).groups.items():
            t.loc[idx, "p_holm"] = holm(t.loc[idx, "p_valor"].to_numpy())
        t.to_csv(out / f"{pasta.name}.csv", index=False)


def main() -> None:
    tarefas = sys.argv[1:] or ["fallback", "rq1", "ablacao", "holm"]
    SAIDA.mkdir(parents=True, exist_ok=True)
    base = vr.carregar_base("data/base_conhecimento")
    for tarefa in tarefas:
        t0 = time.time()
        print(f"== {tarefa}", flush=True)
        {"fallback": lambda: rodar_fallback(base), "rq1": lambda: rodar_rq1(base),
         "ablacao": lambda: rodar_ablacao(base), "holm": rodar_holm}[tarefa]()
        print(f"   ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
