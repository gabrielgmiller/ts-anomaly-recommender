"""Etapa 1 do TCC-II: roda os 19 métodos de detecção sobre as 24 séries
selecionadas do NAB (`data/processed/*.csv`) e pontua cada método com o
**NAB Score** (`src/nab_score.py`) — a métrica alvo prometida no relatório,
não F1 ponto a ponto.

Usa as versões corrigidas na Fase A (separação ajuste/teste: cada método
calibra modelo e limiar só no segmento inicial `train_fraction`, que
coincide com o período de "probation" ignorado pelo NAB Score).

Duas formas de limiarização, ambas causais, são pontuadas:
  - "rigido"     : a decisão embutida em cada `detect_*` (quantil de
                   `contamination` sobre o segmento de ajuste);
  - "adaptativo" : `src/thresholding.limiar_adaptativo` (mediana + k·MAD em
                   janela móvel causal) aplicado à coluna `score_*`.
A coluna `forma_limiar` de `nab_scores.csv` já prevê o valor "fuzzy", que
entra na Fase B.2 (depois do conserto de `thresholding.py` para o limiar
rígido recalibrado e o fuzzy respeitarem o segmento de ajuste).

Saída em `results/etapa1/`:
  - nab_scores.csv          matriz série×método×forma_limiar×NAB Score
  - deteccoes/<slug>.csv.gz escores e decisões por ponto (p/ reprocessar sem
                            re-rodar os detectores; `pd.read_csv` lê o .gz
                            direto)
  - vencedores.csv          método de maior score_normalizado por série/forma
  - resumo_execucao.json    metadados da rodada (tempos, falhas, versões)

Uso:
    python run_etapa1.py --nab-source ../../Fontes/NAB-master
"""

import argparse
import json
import platform
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from src.alarmes import FRAC_REFRATARIO_PADRAO, pontos_para_alarmes
from src.data_loader import load_nab_windows
from src.detection_pipeline import METODOS, executar_deteccoes
from src.nab_score import calcular_nab_score
from src.preprocessing import prepare_time_series
from src.thresholding import limiar_adaptativo

PROJECT_ROOT = Path(__file__).resolve().parent

FORMAS_LIMIAR = ["rigido", "adaptativo"]  # "fuzzy" entra na Fase B.2

COLUNAS_NAB = [
    "serie",
    "categoria",
    "chave_rotulo",
    "n_obs",
    "metodo",
    "forma_limiar",
    "perfil",
    "score_bruto",
    "score_nulo",
    "score_perfeito",
    "score_normalizado",
    "n_anomalias_detectadas",
    "frac_anomalias_detectadas",
    "n_alarmes",
    "frac_refratario",
    "tempo_deteccao_s",
    "erro",
]


def _resolver(caminho: str | Path) -> Path:
    caminho = Path(caminho).expanduser()
    return caminho if caminho.is_absolute() else PROJECT_ROOT / caminho


def versoes_bibliotecas() -> dict[str, str]:
    import scipy
    import sklearn
    import statsmodels

    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scipy": scipy.__version__,
        "scikit-learn": sklearn.__version__,
        "statsmodels": statsmodels.__version__,
    }


def _linha_nab(
    *,
    slug,
    categoria,
    chave_rotulo,
    n_obs,
    metodo,
    forma,
    perfil,
    resultado=None,
    coluna_decisao=None,
    windows=None,
    train_fraction=0.15,
    tempo_deteccao=None,
    erro="",
    frac_refratario=FRAC_REFRATARIO_PADRAO,
    n_probation=None,
) -> dict:
    """Uma linha de `nab_scores.csv`: pontua a coluna `coluna_decisao`.

    A decisão por ponto é convertida em alarmes esparsos
    (`src.alarmes.pontos_para_alarmes`: 1 alarme por evento + refratário de
    ``round(frac_refratario · n)`` pontos) antes do NAB Score, imitando a
    saída dos detectores do NAB original. `n_anomalias_detectadas` conta
    pontos marcados (antes do pós-processamento); `n_alarmes`, os alarmes
    efetivamente pontuados. `frac_refratario=None` desliga o
    pós-processamento (pontua a decisão por ponto, comportamento antigo).
    `n_probation` (UCR) fixa o probation em pontos — ver `src.nab_score`.
    """
    linha = {
        "serie": slug,
        "categoria": categoria,
        "chave_rotulo": chave_rotulo,
        "n_obs": n_obs,
        "metodo": metodo,
        "forma_limiar": forma,
        "perfil": perfil,
        "score_bruto": np.nan,
        "score_nulo": np.nan,
        "score_perfeito": np.nan,
        "score_normalizado": np.nan,
        "n_anomalias_detectadas": np.nan,
        "frac_anomalias_detectadas": np.nan,
        "n_alarmes": np.nan,
        "frac_refratario": np.nan if frac_refratario is None else frac_refratario,
        "tempo_deteccao_s": tempo_deteccao,
        "erro": erro,
    }
    if erro or resultado is None or coluna_decisao not in resultado.columns:
        if not erro:
            linha["erro"] = f"coluna de decisão ausente ({coluna_decisao})"
        return linha

    decisao = resultado[coluna_decisao].astype(bool)
    n_anom = int(decisao.sum())
    linha["n_anomalias_detectadas"] = n_anom
    linha["frac_anomalias_detectadas"] = n_anom / n_obs if n_obs else np.nan
    if frac_refratario is not None:
        decisao = pd.Series(
            pontos_para_alarmes(decisao, frac_refratario), index=decisao.index
        )
    linha["n_alarmes"] = int(decisao.sum())
    try:
        pontuacao = calcular_nab_score(
            resultado["timestamp"],
            decisao,
            windows,
            chave_rotulo,
            perfil=perfil,
            probation_percent=train_fraction,
            n_probation=n_probation,
        )
        linha.update(
            score_bruto=pontuacao["score_bruto"],
            score_nulo=pontuacao["score_nulo"],
            score_perfeito=pontuacao["score_perfeito"],
            score_normalizado=pontuacao["score_normalizado"],
        )
    except Exception as exc:  # noqa: BLE001
        linha["erro"] = f"nab_score: {type(exc).__name__}: {exc}"
    return linha


def avaliar_serie(
    linha_manifesto: pd.Series,
    *,
    processed_dir: Path,
    labels_path: Path,
    contamination: float,
    train_fraction: float,
    perfil: str,
    frac_refratario: float | None = FRAC_REFRATARIO_PADRAO,
) -> tuple[list[dict], pd.DataFrame, list[dict]]:
    slug = linha_manifesto["slug"]
    categoria = linha_manifesto["categoria"]
    chave_rotulo = linha_manifesto["chave_rotulo"]

    bruto = pd.read_csv(processed_dir / f"{slug}.csv")
    serie = prepare_time_series(bruto, "value", "timestamp")
    serie["anomalia_real"] = serie["anomalia_real"].astype(bool)
    n_obs = len(serie)

    windows = load_nab_windows(labels_path, chave_rotulo)
    resultado, tempos, erros = executar_deteccoes(
        serie, contamination=contamination, train_fraction=train_fraction
    )

    # Forma "adaptativo" (causal por construção) sobre cada score_*.
    for metodo in METODOS:
        coluna_score = f"score_{metodo}"
        if coluna_score in resultado.columns:
            resultado[f"anomalia_{metodo}_adaptativo"] = limiar_adaptativo(
                resultado[coluna_score].to_numpy()
            )

    linhas: list[dict] = []
    falhas: list[dict] = []
    for metodo in METODOS:
        erro_metodo = erros.get(metodo, "")
        if erro_metodo:
            falhas.append(
                {"serie": slug, "metodo": metodo, "etapa": "deteccao", "motivo": erro_metodo}
            )
        for forma in FORMAS_LIMIAR:
            coluna = (
                f"anomalia_{metodo}"
                if forma == "rigido"
                else f"anomalia_{metodo}_adaptativo"
            )
            linha = _linha_nab(
                slug=slug,
                categoria=categoria,
                chave_rotulo=chave_rotulo,
                n_obs=n_obs,
                metodo=metodo,
                forma=forma,
                perfil=perfil,
                resultado=None if erro_metodo else resultado,
                coluna_decisao=coluna,
                windows=windows,
                train_fraction=train_fraction,
                tempo_deteccao=tempos.get(metodo),
                erro=erro_metodo,
                frac_refratario=frac_refratario,
            )
            if linha["erro"] and not erro_metodo:
                falhas.append(
                    {
                        "serie": slug,
                        "metodo": metodo,
                        "etapa": f"nab_score:{forma}",
                        "motivo": linha["erro"],
                    }
                )
            linhas.append(linha)

    colunas_saida = ["timestamp", "value", "anomalia_real"] + [
        c
        for c in resultado.columns
        if c.startswith(("score_", "anomalia_")) and c != "anomalia_real"
    ]
    return linhas, resultado[colunas_saida].copy(), falhas


def carregar_tempos(caminho_nab_scores: Path) -> dict:
    """Tempos de detecção já medidos, por (serie, metodo, forma_limiar), lidos
    de um `nab_scores.csv` existente. Repontuar (mudar só a pontuação) não
    re-roda detector e, portanto, não mede tempo: estes valores são da rodada
    de DETECÇÃO e devem ser preservados. Arquivo ausente -> {}."""
    caminho_nab_scores = Path(caminho_nab_scores)
    if not caminho_nab_scores.is_file():
        return {}
    d = pd.read_csv(caminho_nab_scores, float_precision="round_trip", usecols=["serie", "metodo", "forma_limiar", "tempo_deteccao_s"])
    d = d[d["tempo_deteccao_s"].notna()]
    return {
        (s, m, f): t
        for s, m, f, t in d[["serie", "metodo", "forma_limiar", "tempo_deteccao_s"]].itertuples(index=False)
    }


def preencher_tempos(nab_scores: pd.DataFrame, tempos: dict) -> pd.DataFrame:
    """Preenche `tempo_deteccao_s` vazio com os tempos de `carregar_tempos`."""
    if not tempos:
        return nab_scores
    chaves = zip(nab_scores["serie"], nab_scores["metodo"], nab_scores["forma_limiar"])
    antigos = pd.Series([tempos.get(c, np.nan) for c in chaves], index=nab_scores.index)
    nab_scores = nab_scores.copy()
    nab_scores["tempo_deteccao_s"] = nab_scores["tempo_deteccao_s"].fillna(antigos)
    return nab_scores


def _descricao_pos_processamento(frac_refratario: float | None) -> str:
    if frac_refratario is None:
        return "nenhum (decisão por ponto pontuada diretamente)"
    return (
        "src.alarmes.pontos_para_alarmes: 1 alarme por evento (sequência de pontos "
        f"marcados) + refratário de round({frac_refratario}·n) pontos"
    )


def _vencedores(nab_scores: pd.DataFrame) -> pd.DataFrame:
    validos = nab_scores[nab_scores["score_normalizado"].notna()]
    registros = []
    for (serie, categoria, forma), grupo in validos.groupby(
        ["serie", "categoria", "forma_limiar"], sort=False
    ):
        ordenado = grupo.sort_values("score_normalizado", ascending=False)
        topo = ordenado.iloc[0]
        segundo = ordenado.iloc[1] if len(ordenado) > 1 else None
        registros.append(
            {
                "serie": serie,
                "categoria": categoria,
                "forma_limiar": forma,
                "metodo_vencedor": topo["metodo"],
                "score_vencedor": topo["score_normalizado"],
                "metodo_2o": None if segundo is None else segundo["metodo"],
                "margem_2o": None
                if segundo is None
                else topo["score_normalizado"] - segundo["score_normalizado"],
            }
        )
    return pd.DataFrame(registros)


def run_etapa1(
    *,
    nab_source: str | Path = "../../Fontes/NAB-master",
    processed_dir: str | Path = "data/processed",
    output_dir: str | Path = "results/etapa1",
    contamination: float = 0.01,
    train_fraction: float = 0.15,
    perfil: str = "standard",
    limit: int | None = None,
    frac_refratario: float | None = FRAC_REFRATARIO_PADRAO,
) -> dict:
    processed_dir = _resolver(processed_dir)
    output_dir = _resolver(output_dir)
    labels_path = _resolver(nab_source) / "labels" / "combined_windows.json"

    manifesto = pd.read_csv(processed_dir / "dataset_manifest.csv")
    if limit is not None:
        manifesto = manifesto.head(limit)

    (output_dir / "deteccoes").mkdir(parents=True, exist_ok=True)

    todas_linhas: list[dict] = []
    todas_falhas: list[dict] = []
    series_ok = 0
    inicio = perf_counter()

    for _, linha_manifesto in manifesto.iterrows():
        slug = linha_manifesto["slug"]
        t_serie = perf_counter()
        try:
            linhas, deteccoes, falhas = avaliar_serie(
                linha_manifesto,
                processed_dir=processed_dir,
                labels_path=labels_path,
                contamination=contamination,
                train_fraction=train_fraction,
                perfil=perfil,
                frac_refratario=frac_refratario,
            )
        except Exception as exc:  # noqa: BLE001 — série inteira falhou (I/O, rótulos)
            todas_falhas.append(
                {"serie": slug, "metodo": "*", "etapa": "serie", "motivo": f"{type(exc).__name__}: {exc}"}
            )
            print(f"  [FALHOU] {slug}: {exc}")
            continue

        deteccoes.to_csv(
            output_dir / "deteccoes" / f"{slug}.csv.gz", index=False, compression="gzip"
        )
        todas_linhas.extend(linhas)
        todas_falhas.extend(falhas)
        series_ok += 1
        n_falhas_metodo = len({f["metodo"] for f in falhas if f["etapa"] == "deteccao"})
        print(
            f"  {slug:52s} {perf_counter() - t_serie:6.1f}s"
            + (f"  ({n_falhas_metodo} método(s) com falha)" if n_falhas_metodo else "")
        )

    nab_scores = pd.DataFrame(todas_linhas, columns=COLUNAS_NAB)
    nab_scores.to_csv(output_dir / "nab_scores.csv", index=False)
    _vencedores(nab_scores).to_csv(output_dir / "vencedores.csv", index=False)

    tempo_total = perf_counter() - inicio
    resumo = {
        "data": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "n_series": int(len(manifesto)),
        "n_series_ok": series_ok,
        "n_metodos": len(METODOS),
        "formas_limiar": FORMAS_LIMIAR,
        "contamination": contamination,
        "train_fraction": train_fraction,
        "perfil": perfil,
        "frac_refratario": frac_refratario,
        "pos_processamento": _descricao_pos_processamento(frac_refratario),
        "tempo_total_s": round(tempo_total, 1),
        "tempo_medio_por_serie_s": round(tempo_total / max(series_ok, 1), 1),
        "n_linhas_nab_scores": int(len(nab_scores)),
        "n_falhas": len(todas_falhas),
        "falhas": todas_falhas,
        "versoes": versoes_bibliotecas(),
    }
    (output_dir / "resumo_execucao.json").write_text(
        json.dumps(resumo, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print(
        f"\n{series_ok}/{len(manifesto)} séries · {len(nab_scores)} linhas · "
        f"{len(todas_falhas)} falha(s) · {tempo_total:.1f}s"
    )
    print(f"Saída: {output_dir}")
    return resumo


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nab-source", default="../../Fontes/NAB-master")
    parser.add_argument("--processed-dir", default="data/processed")
    parser.add_argument("--output-dir", default="results/etapa1")
    parser.add_argument("--contamination", type=float, default=0.01)
    parser.add_argument("--train-fraction", type=float, default=0.15)
    parser.add_argument("--perfil", default="standard")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--frac-refratario", type=float, default=FRAC_REFRATARIO_PADRAO,
        help="Período refratário após cada alarme, como fração de n (0 = só dedup "
        "de eventos). Ver src/alarmes.py.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_etapa1(
        nab_source=args.nab_source,
        processed_dir=args.processed_dir,
        output_dir=args.output_dir,
        contamination=args.contamination,
        train_fraction=args.train_fraction,
        perfil=args.perfil,
        limit=args.limit,
        frac_refratario=args.frac_refratario,
    )
