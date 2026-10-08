"""Piloto do pós-processamento em alarmes (`src/alarmes.py`) — Etapa B.

Repontua uma amostra de séries (20 do UCR, estratificadas pelo tipo no nome
do arquivo — original/DISTORTED/NOISE — e 5 das 24 do NAB, uma por
categoria sorteada) com várias configurações do período refratário, e
compara com os scores atuais (`results/etapa1*/nab_scores.csv`) das mesmas
séries.

**Não re-roda nenhum detector**: lê `results/etapa1*/deteccoes/*.csv.gz`
(escores e decisões por ponto já gravados). As mudanças da Etapa A
(alarmes, janela UCR padrão NAB, probation UCR = `fim_treino`) só afetam a
pontuação, então isso isola o efeito delas. Nada em `results/etapa1*/` é
escrito.

Configurações (`config`):
  - `atual`     scores já gravados (pontuação antiga: decisão por ponto; no
                UCR, janela = região rotulada estrita e probation com o
                teto f·5000 do Sweeper).
  - `sem_pos`   pontuação nova SEM alarmes (decisão por ponto) — controle
                que separa o efeito da janela/probation (A2/A3) do efeito
                dos alarmes (A1). No NAB tem de reproduzir `atual`.
  - `frac=<f>`  pontuação nova com alarmes, refratário round(f·n).

Saída em `results/piloto_alarmes/`:
  - amostra.csv           séries sorteadas (fonte, slug, estrato)
  - nab_scores_piloto.csv 1 linha por (config, série, método, forma)
  - comparacao.csv / .md  tabela-resumo por (fonte, forma, config)
  - resumo.json           parâmetros, tempos, falhas, checagem NAB

Uso:
    python piloto_alarmes.py            # seed 42, fracs 0 0.005 0.01 0.02
"""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

import run_etapa1_ucr
from pontuar_limiarizacao import pontuar_serie as pontuar_fuzzy_nab
from run_etapa1 import _linha_nab, versoes_bibliotecas
from src.data_loader import load_nab_windows
from src.detection_pipeline import METODOS

PROJECT_ROOT = Path(__file__).resolve().parent
FRACS_PADRAO = [0.0, 0.005, 0.01, 0.02]
FORMAS = ["rigido", "adaptativo", "fuzzy"]


def tipo_ucr(nome_serie: str) -> str:
    """Estrato do UCR pelo prefixo do nome do arquivo."""
    for prefixo in ("DISTORTED", "NOISE"):
        if nome_serie.startswith(prefixo):
            return prefixo
    return "original"


def _alocacao_proporcional(tamanhos: pd.Series, total: int) -> dict[str, int]:
    """Maiores restos, mínimo 1 por estrato; desempate pelo estrato maior."""
    cota = tamanhos / tamanhos.sum() * total
    alocado = np.maximum(np.floor(cota), 1).astype(int)
    restos = (cota - np.floor(cota)).to_frame("resto").assign(tamanho=tamanhos)
    ordem = restos.sort_values(["resto", "tamanho"], ascending=False).index
    for estrato in ordem:
        if alocado.sum() >= total:
            break
        alocado[estrato] += 1
    return alocado.to_dict()


def amostrar_ucr(manifesto: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    manifesto = manifesto.assign(estrato=manifesto["nome_serie"].map(tipo_ucr))
    alocacao = _alocacao_proporcional(manifesto["estrato"].value_counts(), n)
    partes = [
        manifesto[manifesto["estrato"] == estrato].sample(k, random_state=seed)
        for estrato, k in sorted(alocacao.items())
    ]
    return pd.concat(partes).sort_values("slug").reset_index(drop=True)


def amostrar_nab(manifesto: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    categorias = sorted(manifesto["categoria"].unique())
    escolhidas = rng.choice(categorias, size=n, replace=False)
    partes = [
        manifesto[manifesto["categoria"] == cat].sample(1, random_state=seed)
        for cat in sorted(escolhidas)
    ]
    return pd.concat(partes).assign(estrato=lambda d: d["categoria"]).reset_index(drop=True)


def _nome_config(frac: float | None) -> str:
    return "sem_pos" if frac is None else f"frac={frac:g}"


def pontuar_ucr(linha_manifesto: pd.Series, deteccoes_dir: Path, frac, perfil: str):
    return run_etapa1_ucr.avaliar_serie_de_deteccoes_salvas(
        linha_manifesto,
        deteccoes_path=deteccoes_dir / f"{linha_manifesto['slug']}.csv.gz",
        perfil=perfil,
        frac_refratario=frac,
    )


def pontuar_nab(
    linha_manifesto: pd.Series,
    deteccoes_dir: Path,
    labels_path: Path,
    frac,
    perfil: str,
    train_fraction: float,
):
    """Rígido e adaptativo a partir de `deteccoes/`; fuzzy recalculado como
    em `pontuar_limiarizacao.py` (no NAB ele não é gravado em `deteccoes/`)."""
    slug = linha_manifesto["slug"]
    det = pd.read_csv(deteccoes_dir / f"{slug}.csv.gz", parse_dates=["timestamp"])
    windows = load_nab_windows(labels_path, linha_manifesto["chave_rotulo"])
    linhas = []
    for metodo in METODOS:
        for forma, coluna in [
            ("rigido", f"anomalia_{metodo}"),
            ("adaptativo", f"anomalia_{metodo}_adaptativo"),
        ]:
            linhas.append(
                _linha_nab(
                    slug=slug,
                    categoria=linha_manifesto["categoria"],
                    chave_rotulo=linha_manifesto["chave_rotulo"],
                    n_obs=len(det),
                    metodo=metodo,
                    forma=forma,
                    perfil=perfil,
                    resultado=det,
                    coluna_decisao=coluna,
                    windows=windows,
                    train_fraction=train_fraction,
                    frac_refratario=frac,
                )
            )
    linhas_fuzzy, *_ = pontuar_fuzzy_nab(
        linha_manifesto,
        deteccoes_dir=deteccoes_dir,
        labels_path=labels_path,
        train_fraction=train_fraction,
        perfil=perfil,
        percentil_baixo=70.0,
        percentil_alto=95.0,
        corte_defuzzificacao=0.5,
        contaminacao_consistencia=0.01,
        frac_refratario=frac,
    )
    return linhas + linhas_fuzzy, []


def vencedores(scores: pd.DataFrame) -> pd.DataFrame:
    """Por (config, fonte, série, forma): método de maior score e vencedor
    efetivo (`nulo` se nenhum método supera o detector que não marca nada)."""
    validos = scores[scores["score_normalizado"].notna()]
    idx = validos.groupby(["config", "fonte", "serie", "forma_limiar"])[
        "score_normalizado"
    ].idxmax()
    topo = validos.loc[idx, ["config", "fonte", "serie", "forma_limiar", "metodo", "score_normalizado"]]
    topo = topo.rename(columns={"metodo": "metodo_top", "score_normalizado": "score_vencedor"})
    topo["vencedor"] = np.where(topo["score_vencedor"] > 0, topo["metodo_top"], "nulo")
    return topo.reset_index(drop=True)


def tabela_comparacao(scores: pd.DataFrame, ordem_configs: list[str]) -> pd.DataFrame:
    venc = vencedores(scores)
    atual = venc[venc["config"] == "atual"].set_index(["fonte", "serie", "forma_limiar"])

    registros = []
    for (fonte, forma, config), grupo in scores.groupby(["fonte", "forma_limiar", "config"]):
        v = venc[(venc["fonte"] == fonte) & (venc["forma_limiar"] == forma) & (venc["config"] == config)]
        v_idx = v.set_index(["fonte", "serie", "forma_limiar"])
        comuns = v_idx.index.intersection(atual.index)
        validos = grupo["score_normalizado"].dropna()
        registros.append(
            {
                "fonte": fonte,
                "forma_limiar": forma,
                "config": config,
                "n_series": int(grupo["serie"].nunique()),
                "n_series_com_score": int(len(v)),
                "n_series_melhor_gt0": int((v["score_vencedor"] > 0).sum()),
                "mediana_score_norm": float(validos.median()) if len(validos) else np.nan,
                "mediana_score_vencedor": float(v["score_vencedor"].median()) if len(v) else np.nan,
                "min_score_norm": float(validos.min()) if len(validos) else np.nan,
                "mediana_n_alarmes": float(grupo["n_alarmes"].median()),
                "n_vencedor_mudou": int(
                    (v_idx.loc[comuns, "vencedor"] != atual.loc[comuns, "vencedor"]).sum()
                ),
                "n_comparaveis": int(len(comuns)),
            }
        )
    tabela = pd.DataFrame(registros)
    tabela["config"] = pd.Categorical(tabela["config"], ordem_configs, ordered=True)
    return tabela.sort_values(["fonte", "forma_limiar", "config"]).reset_index(drop=True)


def _markdown(tabela: pd.DataFrame) -> str:
    cab = [
        "fonte", "forma", "config", "séries", "melhor > 0", "mediana score",
        "mediana vencedor", "mínimo", "mediana alarmes", "vencedor mudou",
    ]
    linhas = ["| " + " | ".join(cab) + " |", "|" + "---|" * len(cab)]
    for _, r in tabela.iterrows():
        linhas.append(
            f"| {r.fonte} | {r.forma_limiar} | {r.config} | {r.n_series_com_score} | "
            f"{r.n_series_melhor_gt0} | {r.mediana_score_norm:.1f} | "
            f"{r.mediana_score_vencedor:.1f} | {r.min_score_norm:.3g} | "
            f"{r.mediana_n_alarmes:g} | {r.n_vencedor_mudou}/{r.n_comparaveis} |"
        )
    return "\n".join(linhas) + "\n"


def run_piloto(
    *,
    n_ucr: int = 20,
    n_nab: int = 5,
    seed: int = 42,
    fracs: list[float] = FRACS_PADRAO,
    perfil: str = "standard",
    output_dir: str | Path = "results/piloto_alarmes",
    labels_path: str | Path = "data/raw/combined_windows.json",
) -> dict:
    output_dir = PROJECT_ROOT / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    labels_path = PROJECT_ROOT / labels_path
    ucr_det = PROJECT_ROOT / "results/etapa1_ucr/deteccoes"
    nab_det = PROJECT_ROOT / "results/etapa1/deteccoes"

    amostra_ucr = amostrar_ucr(
        pd.read_csv(PROJECT_ROOT / "data/processed_ucr/dataset_manifest_ucr.csv"), n_ucr, seed
    )
    amostra_nab = amostrar_nab(
        pd.read_csv(PROJECT_ROOT / "data/processed/dataset_manifest.csv"), n_nab, seed
    )
    pd.concat(
        [
            amostra_ucr.assign(fonte="UCR")[["fonte", "slug", "estrato", "n_observacoes"]],
            amostra_nab.assign(fonte="NAB")[["fonte", "slug", "estrato", "n_observacoes"]],
        ]
    ).to_csv(output_dir / "amostra.csv", index=False)

    # Scores atuais das mesmas séries (pontuação antiga).
    atuais = []
    for fonte, caminho, amostra in [
        ("UCR", "results/etapa1_ucr/nab_scores.csv", amostra_ucr),
        ("NAB", "results/etapa1/nab_scores.csv", amostra_nab),
    ]:
        df = pd.read_csv(PROJECT_ROOT / caminho)
        df = df[df["serie"].isin(amostra["slug"])].copy()
        df["n_alarmes"] = df["n_anomalias_detectadas"]  # sem pós-processamento
        atuais.append(df.assign(fonte=fonte, config="atual"))

    configs = [None] + list(fracs)
    novas = []
    falhas = []
    tempos = {}
    for frac in configs:
        nome = _nome_config(frac)
        t0 = perf_counter()
        for _, linha in amostra_ucr.iterrows():
            linhas, f = pontuar_ucr(linha, ucr_det, frac, perfil)
            novas.append(pd.DataFrame(linhas).assign(fonte="UCR", config=nome))
            falhas += [dict(x, config=nome) for x in f]
        for _, linha in amostra_nab.iterrows():
            linhas, f = pontuar_nab(linha, nab_det, labels_path, frac, perfil, 0.15)
            novas.append(pd.DataFrame(linhas).assign(fonte="NAB", config=nome))
            falhas += [dict(x, config=nome) for x in f]
        tempos[nome] = round(perf_counter() - t0, 1)
        print(f"  {nome:12s} {tempos[nome]:7.1f}s")

    scores = pd.concat(atuais + novas, ignore_index=True)
    scores.to_csv(output_dir / "nab_scores_piloto.csv", index=False)

    ordem = ["atual", "sem_pos"] + [_nome_config(f) for f in fracs]
    tabela = tabela_comparacao(scores, ordem)
    tabela.to_csv(output_dir / "comparacao.csv", index=False)
    (output_dir / "comparacao.md").write_text(_markdown(tabela), encoding="utf-8")
    vencedores(scores).to_csv(output_dir / "vencedores_piloto.csv", index=False)

    # Checagem: no NAB, `sem_pos` não muda nada na pontuação -> = `atual`.
    chave = ["serie", "metodo", "forma_limiar"]
    nab_atual = scores[(scores.fonte == "NAB") & (scores.config == "atual")].set_index(chave)
    nab_sem = scores[(scores.fonte == "NAB") & (scores.config == "sem_pos")].set_index(chave)
    comuns = nab_atual.index.intersection(nab_sem.index)
    dif = (
        nab_atual.loc[comuns, "score_normalizado"] - nab_sem.loc[comuns, "score_normalizado"]
    ).abs()
    erros_linha = scores[scores["config"] != "atual"]["erro"].fillna("").astype(str)

    resumo = {
        "data": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "seed": seed,
        "n_ucr": n_ucr,
        "n_nab": n_nab,
        "estratos_ucr": amostra_ucr["estrato"].value_counts().to_dict(),
        "categorias_nab": amostra_nab["categoria"].tolist(),
        "fracs": list(fracs),
        "perfil": perfil,
        "tempos_s": tempos,
        "n_linhas_com_erro_pontuacao_nova": int((erros_linha != "").sum()),
        "falhas": falhas,
        "checagem_nab_sem_pos_igual_atual": {
            "n_linhas": int(len(comuns)),
            "max_dif_abs": float(dif.max()) if len(dif) else None,
        },
        "versoes": versoes_bibliotecas(),
    }
    (output_dir / "resumo.json").write_text(
        json.dumps(resumo, indent=2, ensure_ascii=False, default=str), encoding="utf-8"
    )
    print(_markdown(tabela))
    print(f"Saída: {output_dir}")
    return resumo


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-ucr", type=int, default=20)
    parser.add_argument("--n-nab", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fracs", type=float, nargs="+", default=FRACS_PADRAO)
    parser.add_argument("--perfil", default="standard")
    parser.add_argument("--output-dir", default="results/piloto_alarmes")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_piloto(
        n_ucr=args.n_ucr,
        n_nab=args.n_nab,
        seed=args.seed,
        fracs=args.fracs,
        perfil=args.perfil,
        output_dir=args.output_dir,
    )
