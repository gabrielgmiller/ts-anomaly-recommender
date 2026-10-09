"""Etapa 1 (UCR): roda os 19 métodos de detecção sobre as séries do UCR Time
Series Anomaly Archive (`data/processed_ucr/*.csv`, saída de
`prepare_ucr_dataset.py`) e pontua cada método com o **NAB Score**
(`src/nab_score.py`) — validação secundária/integração da Fase C fora do NAB.

Paralelo a `run_etapa1.py`, com duas diferenças de metodologia (decisão
registrada em `results/etapa1_ucr/resumo_execucao.json`):

- O segmento de ajuste (`n_ajuste`) vem do corte treino/teste **embutido no
  nome do arquivo original do UCR** (`fim_treino`, `src/ucr_loader.py`), não
  da fórmula `min(0.15·n, 750)` do NAB — o UCR garante um prefixo livre de
  anomalia bem maior que esse teto na maioria das séries, e usá-lo integral
  é mais fiel ao desenho do arquivo (ver Wu & Keogh, PDF em
  `data/ucr_anomaly_archive/`). Suportado via o parâmetro `n_ajuste`,
  adicionado aos 15 métodos que aceitam `train_fraction`
  (`src/anomaly_methods.py`) e já usado por `src/thresholding.py`.
- Probation do NAB Score = `fim_treino` pontos (`n_probation`), sem o teto
  ``f · 5000`` do `Sweeper` do NAB — com o teto, as flags entre ~f·5000 e
  `fim_treino` (segmento de ajuste!) contavam como FP. Ver
  `src.nab_score._SweeperProbationFixo`.
- Janela de pontuação no padrão NAB: 10% de n centrada na região rotulada
  (`src.ucr_loader.janela_nab_ucr`), não a região estrita (que pode ter 1
  ponto e quebrava o Sweeper com ZeroDivisionError).
- Decisões por ponto viram alarmes esparsos antes do NAB Score
  (`src.alarmes`, `--frac-refratario`), como em `run_etapa1.py`.
- As 3 formas de limiarização (rígido, adaptativo, fuzzy) são pontuadas
  numa passada só — sem a separação em duas fases que o NAB teve
  historicamente (`run_etapa1.py` + `pontuar_limiarizacao.py`, Fase B.2):
  aqui não há necessidade de reprocessar depois, então fuzzy entra direto.

Saída em `results/etapa1_ucr/`:
  - nab_scores.csv          matriz série×método×forma_limiar×NAB Score
  - deteccoes/<slug>.csv.gz escores e decisões por ponto
  - vencedores.csv          método de maior score_normalizado por série/forma
  - resumo_execucao.json    metadados da rodada (tempos, falhas, versões)

Uso:
    python run_etapa1_ucr.py
    python run_etapa1_ucr.py --limit 10   # piloto rápido antes das 250
"""

import argparse
import json
import platform
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from run_etapa1 import (
    COLUNAS_NAB,
    _descricao_pos_processamento,
    _linha_nab,
    _vencedores,
    carregar_tempos,
    preencher_tempos,
)
from src.alarmes import FRAC_REFRATARIO_PADRAO
from src.detection_pipeline import METODOS, executar_deteccoes
from src.thresholding import limiar_adaptativo, limiar_fuzzy
from src.ucr_loader import EPOCA_SINTETICA, FREQ_SINTETICA, janela_nab_ucr

PROJECT_ROOT = Path(__file__).resolve().parent

FORMAS_LIMIAR = ["rigido", "adaptativo", "fuzzy"]

METODOS_JANELA = {"mahalanobis", "pca", "autoencoder"}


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


def _mascara_janela(n: int) -> np.ndarray:
    window_size = min(24, max(2, n // 10))  # mesma regra de detection_pipeline
    valido = np.zeros(n, dtype=bool)
    valido[window_size - 1 :] = True
    return valido


def _mascara_arima(score: np.ndarray, n: int) -> np.ndarray:
    nao_zero = np.flatnonzero(score != 0.0)
    n_missing = int(nao_zero[0]) if nao_zero.size else n
    return np.arange(n) >= n_missing


def _janela_serie(linha_manifesto: pd.Series, n_obs: int) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """Janela de PONTUAÇÃO do NAB Score (timestamps), no padrão NAB: 10% de n
    centrada na região rotulada do manifesto (`src.ucr_loader.janela_nab_ucr`)
    — mesma época/freq sintéticas de `src.ucr_loader.carregar_serie_ucr`."""
    timestamps = pd.date_range(EPOCA_SINTETICA, periods=n_obs, freq=FREQ_SINTETICA)
    inicio, fim = janela_nab_ucr(
        n_obs, int(linha_manifesto["inicio_anomalia"]), int(linha_manifesto["fim_anomalia"])
    )
    return [(timestamps[inicio - 1], timestamps[fim - 1])]


def _pontuar_resultado(
    *,
    slug: str,
    n_obs: int,
    resultado: pd.DataFrame,
    tempos: dict[str, float],
    erros: dict[str, str],
    windows: list[tuple[pd.Timestamp, pd.Timestamp]],
    n_ajuste: int,
    perfil: str,
    frac_refratario: float | None = FRAC_REFRATARIO_PADRAO,
) -> tuple[list[dict], list[dict]]:
    """Pontua as 3 formas x 19 métodos a partir de um `resultado` que já tem
    as colunas `score_*`/`anomalia_*` (rígido/adaptativo/fuzzy) calculadas —
    tanto pelo caminho normal (`avaliar_serie`) quanto pelo caminho de
    retomada (`avaliar_serie_de_deteccoes_salvas`, sem re-rodar detectores)."""
    linhas: list[dict] = []
    falhas: list[dict] = []
    for metodo in METODOS:
        erro_metodo = erros.get(metodo, "")
        if erro_metodo:
            falhas.append(
                {"serie": slug, "metodo": metodo, "etapa": "deteccao", "motivo": erro_metodo}
            )
        for forma in FORMAS_LIMIAR:
            coluna = {
                "rigido": f"anomalia_{metodo}",
                "adaptativo": f"anomalia_{metodo}_adaptativo",
                "fuzzy": f"anomalia_{metodo}_fuzzy",
            }[forma]
            linha = _linha_nab(
                slug=slug,
                categoria="ucr",
                chave_rotulo=slug,
                n_obs=n_obs,
                metodo=metodo,
                forma=forma,
                perfil=perfil,
                resultado=None if erro_metodo else resultado,
                coluna_decisao=coluna,
                windows=windows,
                train_fraction=n_ajuste / n_obs,
                tempo_deteccao=tempos.get(metodo),
                erro=erro_metodo,
                frac_refratario=frac_refratario,
                n_probation=n_ajuste,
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

    return linhas, falhas


def avaliar_serie(
    linha_manifesto: pd.Series,
    *,
    processed_dir: Path,
    contamination: float,
    perfil: str,
    percentil_baixo: float,
    percentil_alto: float,
    corte_defuzzificacao: float,
    svm_max_treino: int | None,
    frac_refratario: float | None = FRAC_REFRATARIO_PADRAO,
) -> tuple[list[dict], pd.DataFrame, list[dict]]:
    slug = linha_manifesto["slug"]
    n_ajuste = int(linha_manifesto["fim_treino"])

    serie = pd.read_csv(processed_dir / f"{slug}.csv", parse_dates=["timestamp"])
    serie["anomalia_real"] = serie["anomalia_real"].astype(bool)
    n_obs = len(serie)
    windows = _janela_serie(linha_manifesto, n_obs)

    resultado, tempos, erros = executar_deteccoes(
        serie, contamination=contamination, n_ajuste=n_ajuste, svm_max_treino=svm_max_treino
    )

    for metodo in METODOS:
        coluna_score = f"score_{metodo}"
        if coluna_score not in resultado.columns:
            continue
        score = resultado[coluna_score].to_numpy(dtype=float)

        resultado[f"anomalia_{metodo}_adaptativo"] = limiar_adaptativo(score)

        valido = _mascara_janela(n_obs) if metodo in METODOS_JANELA else None
        if metodo == "arima":
            valido = _mascara_arima(score, n_obs)
        try:
            resultado[f"anomalia_{metodo}_fuzzy"] = limiar_fuzzy(
                score,
                percentil_baixo=percentil_baixo,
                percentil_alto=percentil_alto,
                corte_defuzzificacao=corte_defuzzificacao,
                n_ajuste=n_ajuste,
                valido=valido,
            )
        except ValueError as exc:
            erros.setdefault(metodo, f"limiar_fuzzy: {type(exc).__name__}: {exc}")

    linhas, falhas = _pontuar_resultado(
        slug=slug,
        n_obs=n_obs,
        resultado=resultado,
        tempos=tempos,
        erros=erros,
        windows=windows,
        n_ajuste=n_ajuste,
        perfil=perfil,
        frac_refratario=frac_refratario,
    )

    colunas_saida = ["timestamp", "value", "anomalia_real"] + [
        c
        for c in resultado.columns
        if c.startswith(("score_", "anomalia_")) and c != "anomalia_real"
    ]
    return linhas, resultado[colunas_saida].copy(), falhas


def avaliar_serie_de_deteccoes_salvas(
    linha_manifesto: pd.Series,
    *,
    deteccoes_path: Path,
    perfil: str,
    frac_refratario: float | None = FRAC_REFRATARIO_PADRAO,
) -> tuple[list[dict], list[dict]]:
    """Retomada: pontua uma série a partir de `deteccoes/<slug>.csv.gz` já
    salvo por uma rodada anterior (interrompida), sem re-rodar detectores.
    O arquivo já tem as colunas `anomalia_<metodo>_{rigido,adaptativo,fuzzy}`
    (gravadas por `avaliar_serie` antes de salvar) — mesmo princípio de
    `pontuar_limiarizacao.py` no pipeline do NAB.

    @return (linhas, falhas) -- igual a `avaliar_serie`, pra que o chamador
    contabilize falhas de pontuação (ex.: nab_score degenerado numa série
    específica) mesmo vindo do caminho de retomada."""
    slug = linha_manifesto["slug"]
    n_ajuste = int(linha_manifesto["fim_treino"])

    resultado = pd.read_csv(deteccoes_path, parse_dates=["timestamp"])
    n_obs = len(resultado)
    windows = _janela_serie(linha_manifesto, n_obs)

    return _pontuar_resultado(
        slug=slug,
        n_obs=n_obs,
        resultado=resultado,
        tempos={},
        erros={},
        windows=windows,
        n_ajuste=n_ajuste,
        perfil=perfil,
        frac_refratario=frac_refratario,
    )


def run_etapa1_ucr(
    *,
    processed_dir: str | Path = "data/processed_ucr",
    output_dir: str | Path = "results/etapa1_ucr",
    contamination: float = 0.01,
    perfil: str = "standard",
    percentil_baixo: float = 70.0,
    percentil_alto: float = 95.0,
    corte_defuzzificacao: float = 0.5,
    svm_max_treino: int | None = 5000,
    limit: int | None = None,
    retomar: bool = True,
    frac_refratario: float | None = FRAC_REFRATARIO_PADRAO,
) -> dict:
    """`retomar=True` (default): se `deteccoes/<slug>.csv.gz` já existir de
    uma rodada anterior (ex.: interrompida), pontua a partir dele em vez de
    re-rodar os 19 detectores nessa série — só séries novas são
    (re)detectadas. `retomar=False` força re-rodar tudo do zero."""
    processed_dir = _resolver(processed_dir)
    output_dir = _resolver(output_dir)

    manifesto = pd.read_csv(processed_dir / "dataset_manifest_ucr.csv")
    if limit is not None:
        manifesto = manifesto.head(limit)
    # Séries retomadas não re-rodam detector: preserva os tempos já medidos.
    tempos_anteriores = carregar_tempos(output_dir / "nab_scores.csv")

    deteccoes_dir = output_dir / "deteccoes"
    deteccoes_dir.mkdir(parents=True, exist_ok=True)

    todas_linhas: list[dict] = []
    todas_falhas: list[dict] = []
    series_ok = 0
    series_retomadas = 0
    inicio = perf_counter()

    for _, linha_manifesto in manifesto.iterrows():
        slug = linha_manifesto["slug"]
        deteccoes_path = deteccoes_dir / f"{slug}.csv.gz"
        t_serie = perf_counter()

        if retomar and deteccoes_path.exists():
            try:
                linhas, falhas = avaliar_serie_de_deteccoes_salvas(
                    linha_manifesto,
                    deteccoes_path=deteccoes_path,
                    perfil=perfil,
                    frac_refratario=frac_refratario,
                )
            except Exception as exc:  # noqa: BLE001 — cache corrompido/incompatível
                todas_falhas.append(
                    {"serie": slug, "metodo": "*", "etapa": "retomada", "motivo": f"{type(exc).__name__}: {exc}"}
                )
                print(f"  [FALHOU retomada] {slug}: {exc}")
                continue
            todas_linhas.extend(linhas)
            todas_falhas.extend(falhas)
            series_ok += 1
            series_retomadas += 1
            print(f"  {slug:45s} retomado de {deteccoes_path.name} ({perf_counter() - t_serie:.1f}s)")
            continue

        try:
            linhas, deteccoes, falhas = avaliar_serie(
                linha_manifesto,
                processed_dir=processed_dir,
                contamination=contamination,
                perfil=perfil,
                percentil_baixo=percentil_baixo,
                percentil_alto=percentil_alto,
                corte_defuzzificacao=corte_defuzzificacao,
                svm_max_treino=svm_max_treino,
                frac_refratario=frac_refratario,
            )
        except Exception as exc:  # noqa: BLE001 — série inteira falhou
            todas_falhas.append(
                {"serie": slug, "metodo": "*", "etapa": "serie", "motivo": f"{type(exc).__name__}: {exc}"}
            )
            print(f"  [FALHOU] {slug}: {exc}")
            continue

        deteccoes.to_csv(deteccoes_path, index=False, compression="gzip")
        todas_linhas.extend(linhas)
        todas_falhas.extend(falhas)
        series_ok += 1
        n_falhas_metodo = len({f["metodo"] for f in falhas if f["etapa"] == "deteccao"})
        print(
            f"  {slug:45s} {perf_counter() - t_serie:6.1f}s"
            + (f"  ({n_falhas_metodo} método(s) com falha)" if n_falhas_metodo else "")
        )

    nab_scores = preencher_tempos(pd.DataFrame(todas_linhas, columns=COLUNAS_NAB), tempos_anteriores)
    nab_scores.to_csv(output_dir / "nab_scores.csv", index=False)
    _vencedores(nab_scores).to_csv(output_dir / "vencedores.csv", index=False)

    tempo_total = perf_counter() - inicio
    resumo = {
        "data": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "fonte": "UCR Time Series Anomaly Archive",
        "n_series": int(len(manifesto)),
        "n_series_ok": series_ok,
        "n_series_retomadas": series_retomadas,
        "n_metodos": len(METODOS),
        "formas_limiar": FORMAS_LIMIAR,
        "contamination": contamination,
        "n_ajuste": "fim_treino embutido no nome do arquivo original (por série)",
        "svm_max_treino": svm_max_treino,
        "perfil": perfil,
        "probation": "fim_treino pontos (sem o teto f*5000 do Sweeper)",
        "janela_pontuacao": "10% de n centrada na região rotulada (ucr_loader.janela_nab_ucr)",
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
    parser.add_argument("--processed-dir", default="data/processed_ucr")
    parser.add_argument("--output-dir", default="results/etapa1_ucr")
    parser.add_argument("--contamination", type=float, default=0.01)
    parser.add_argument("--perfil", default="standard")
    parser.add_argument("--percentil-baixo", type=float, default=70.0)
    parser.add_argument("--percentil-alto", type=float, default=95.0)
    parser.add_argument("--corte-defuzzificacao", type=float, default=0.5)
    parser.add_argument(
        "--svm-max-treino", type=int, default=5000,
        help="Teto de pontos pra treinar a One-Class SVM (subamostra igualmente "
        "espaçada se n_ajuste for maior); 0 desativa o teto.",
    )
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--frac-refratario", type=float, default=FRAC_REFRATARIO_PADRAO,
        help="Período refratário após cada alarme, como fração de n (0 = só dedup "
        "de eventos). Ver src/alarmes.py.",
    )
    parser.add_argument(
        "--sem-retomar", action="store_true",
        help="Ignora deteccoes/*.csv.gz já existentes e roda todas as séries do zero.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_etapa1_ucr(
        processed_dir=args.processed_dir,
        output_dir=args.output_dir,
        contamination=args.contamination,
        perfil=args.perfil,
        percentil_baixo=args.percentil_baixo,
        percentil_alto=args.percentil_alto,
        corte_defuzzificacao=args.corte_defuzzificacao,
        svm_max_treino=args.svm_max_treino or None,
        limit=args.limit,
        retomar=not args.sem_retomar,
        frac_refratario=args.frac_refratario,
    )
