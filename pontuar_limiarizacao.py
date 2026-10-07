"""Fase B.2 do TCC-II: pontua a 3ª forma de limiarização prometida no
relatório — o **limiar fuzzy** — sobre a mesma matriz série×método da
Etapa 1, **sem re-rodar nenhum detector**.

Lê `results/etapa1/deteccoes/<slug>.csv.gz` (as colunas `score_<metodo>`
completas, geradas por `run_etapa1.py`), aplica
`src.thresholding.limiar_fuzzy` — agora com os percentis de corte
calibrados só no segmento de ajuste (`train_fraction`, = probation do NAB) —
e pontua cada (série, método) com o mesmo `src.nab_score.calcular_nab_score`
e o mesmo `probation_percent` da Fase B.

Saída (anexa, não sobrescreve):
  - `results/etapa1/nab_scores.csv`   + 24×19 linhas `forma_limiar="fuzzy"`
    (912 -> 1368: 3 formas × 19 métodos × 24 séries).
  - `results/etapa1/vencedores.csv`   + o vencedor por série da forma fuzzy.
  - `results/etapa1/resumo_limiarizacao.json`  metadados desta rodada,
    incluindo a contagem de divergências da checagem de consistência do
    "rígido recalibrado" (ver abaixo) — esperado 0.

Checagem de consistência (não gera dado): para os 14 métodos que decidem
por quantil de `contamination` sobre o score, `limiar_rigido` recalibrado
no segmento de ajuste tem de reproduzir **exatamente** a coluna
`anomalia_<metodo>` já salva em `deteccoes/`. É a prova, sobre os dados
reais, de que o novo caminho de `thresholding.py` e o embutido em
`anomaly_methods.py` concordam. `tests/test_consistencia_limiarizacao.py`
faz a mesma checagem sobre série sintética.

Uso:
    python pontuar_limiarizacao.py --nab-source ../../Fontes/NAB-master
"""

import argparse
import json
import platform
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from run_etapa1 import COLUNAS_NAB, _linha_nab, _vencedores, versoes_bibliotecas
from src.alarmes import FRAC_REFRATARIO_PADRAO
from src.data_loader import load_nab_windows
from src.detection_pipeline import METODOS
from src.particao_ajuste import comprimento_ajuste, decidir_por_quantil_no_ajuste
from src.thresholding import limiar_fuzzy

PROJECT_ROOT = Path(__file__).resolve().parent
FORMA = "fuzzy"

# Métodos com máscara de warm-up (os `window_size - 1` primeiros pontos de
# `score_*` são zero de preenchimento) — mesma regra de `anomaly_methods.py`.
METODOS_JANELA = {"mahalanobis", "pca", "autoencoder"}

# Métodos cuja decisão embutida (`anomalia_<metodo>`) é `score >=
# quantil(1 - contamination)` do segmento de ajuste — os únicos que a
# checagem de consistência do rígido cobre. Fora: `iqr` (cercas de Tukey
# sobre o valor) e `zscore`/`cusum`/`grubbs`/`media_movel` (corte teórico
# fixo). O fuzzy, genérico, é pontuado para os 19.
METODOS_QUANTIL_CONSISTENCIA = [
    "knn", "kmeans", "cblof", "histogram", "kde", "gmm", "regressao",
    "lof", "svm", "isolation_forest", "mahalanobis", "pca", "autoencoder",
    "arima",
]


def _resolver(caminho: str | Path) -> Path:
    caminho = Path(caminho).expanduser()
    return caminho if caminho.is_absolute() else PROJECT_ROOT / caminho


def _mascara_janela(n: int) -> np.ndarray:
    window_size = min(24, max(2, n // 10))  # regra de detection_pipeline
    valido = np.zeros(n, dtype=bool)
    valido[window_size - 1 :] = True
    return valido


def _mascara_arima(score: np.ndarray, n: int) -> np.ndarray:
    """`detect_arima` zera os `n_missing` primeiros pontos (offset de
    diferenciação) antes de decidir. Reconstruído pelo 1º score não-nulo."""
    nao_zero = np.flatnonzero(score != 0.0)
    n_missing = int(nao_zero[0]) if nao_zero.size else n
    return np.arange(n) >= n_missing


def _checar_consistencia_rigido(
    score: np.ndarray,
    embutida: np.ndarray,
    n_ajuste: int,
    contaminacao: float,
    valido: np.ndarray | None,
) -> tuple[int, int]:
    """Compara o rígido recalibrado com a coluna `anomalia_<metodo>` salva.

    @return (n_divergencias_reais, n_empates_no_limiar). Um "empate" é um
    ponto onde `score == limite` a menos de 1 ULP relativo: a decisão ali é
    genuinamente ambígua e sensível à precisão perdida no `to_csv` de
    `deteccoes/` — não conta como discordância entre os dois caminhos de
    código (o teste em memória, `test_consistencia_limiarizacao.py`, não vê
    esses empates porque não passa por CSV).
    """
    recalibrada, limite = decidir_por_quantil_no_ajuste(
        score, n_ajuste, contaminacao, valido
    )
    difere = np.flatnonzero(recalibrada != embutida.astype(bool))
    if difere.size == 0:
        return 0, 0
    tol = 1e-9 * max(abs(limite), 1.0)
    empate = np.abs(score[difere] - limite) <= tol
    return int((~empate).sum()), int(empate.sum())


def pontuar_serie(
    linha_manifesto: pd.Series,
    *,
    deteccoes_dir: Path,
    labels_path: Path,
    train_fraction: float,
    perfil: str,
    percentil_baixo: float,
    percentil_alto: float,
    corte_defuzzificacao: float,
    contaminacao_consistencia: float,
    frac_refratario: float | None = FRAC_REFRATARIO_PADRAO,
) -> tuple[list[dict], int, int, int, dict[str, float]]:
    slug = linha_manifesto["slug"]
    categoria = linha_manifesto["categoria"]
    chave_rotulo = linha_manifesto["chave_rotulo"]

    det = pd.read_csv(deteccoes_dir / f"{slug}.csv.gz")
    det["timestamp"] = pd.to_datetime(det["timestamp"])
    n_obs = len(det)
    n_ajuste = comprimento_ajuste(n_obs, train_fraction)
    windows = load_nab_windows(labels_path, chave_rotulo)

    linhas: list[dict] = []
    tempos: dict[str, float] = {}
    divergencias = 0
    empates = 0
    checagens = 0

    for metodo in METODOS:
        coluna_score = f"score_{metodo}"
        base_linha = dict(
            slug=slug, categoria=categoria, chave_rotulo=chave_rotulo,
            n_obs=n_obs, metodo=metodo, forma=FORMA, perfil=perfil,
            train_fraction=train_fraction, frac_refratario=frac_refratario,
        )
        if coluna_score not in det.columns:
            linhas.append(_linha_nab(**base_linha, erro=f"coluna {coluna_score} ausente"))
            continue

        score = det[coluna_score].to_numpy(dtype=float)
        valido = _mascara_janela(n_obs) if metodo in METODOS_JANELA else None

        inicio = perf_counter()
        try:
            decisao = limiar_fuzzy(
                score,
                percentil_baixo=percentil_baixo,
                percentil_alto=percentil_alto,
                corte_defuzzificacao=corte_defuzzificacao,
                n_ajuste=n_ajuste,
                valido=valido,
            )
        except Exception as exc:  # noqa: BLE001 — registra e segue
            tempos[metodo] = perf_counter() - inicio
            linhas.append(
                _linha_nab(**base_linha, erro=f"limiar_fuzzy: {type(exc).__name__}: {exc}")
            )
            continue

        det_forma = det[["timestamp"]].copy()
        det_forma[f"anomalia_{metodo}_{FORMA}"] = decisao
        linhas.append(
            _linha_nab(
                **base_linha,
                resultado=det_forma,
                coluna_decisao=f"anomalia_{metodo}_{FORMA}",
                windows=windows,
                tempo_deteccao=perf_counter() - inicio,
            )
        )
        tempos[metodo] = perf_counter() - inicio

        # Consistência do "rígido recalibrado" contra a coluna já salva.
        coluna_rigido = f"anomalia_{metodo}"
        if metodo in METODOS_QUANTIL_CONSISTENCIA and coluna_rigido in det.columns:
            valido_rigido = (
                _mascara_arima(score, n_obs) if metodo == "arima" else valido
            )
            try:
                div, emp = _checar_consistencia_rigido(
                    score,
                    det[coluna_rigido].to_numpy(),
                    n_ajuste,
                    contaminacao_consistencia,
                    valido_rigido,
                )
            except ValueError:
                continue  # segmento de ajuste curto demais nesta série/método
            checagens += 1
            divergencias += div
            empates += emp

    return linhas, divergencias, empates, checagens, tempos


def pontuar_limiarizacao(
    *,
    nab_source: str | Path = "../../Fontes/NAB-master",
    processed_dir: str | Path = "data/processed",
    output_dir: str | Path = "results/etapa1",
    train_fraction: float = 0.15,
    perfil: str = "standard",
    percentil_baixo: float = 70.0,
    percentil_alto: float = 95.0,
    corte_defuzzificacao: float = 0.5,
    contaminacao_consistencia: float = 0.01,
    limit: int | None = None,
    forcar: bool = False,
    frac_refratario: float | None = FRAC_REFRATARIO_PADRAO,
) -> dict:
    processed_dir = _resolver(processed_dir)
    output_dir = _resolver(output_dir)
    deteccoes_dir = output_dir / "deteccoes"
    labels_path = _resolver(nab_source) / "labels" / "combined_windows.json"
    nab_scores_path = output_dir / "nab_scores.csv"
    vencedores_path = output_dir / "vencedores.csv"

    nab_scores = pd.read_csv(nab_scores_path)
    ja_tem_fuzzy = (nab_scores["forma_limiar"] == FORMA).any()
    if ja_tem_fuzzy and not forcar:
        raise SystemExit(
            f"{nab_scores_path} já contém linhas forma_limiar='{FORMA}'. "
            "Use --forcar para descartá-las e regravar (senão a execução duplicaria)."
        )

    manifesto = pd.read_csv(processed_dir / "dataset_manifest.csv")
    if limit is not None:
        manifesto = manifesto.head(limit)

    todas_linhas: list[dict] = []
    total_divergencias = 0
    total_empates = 0
    total_checagens = 0
    tempos_por_serie: dict[str, float] = {}
    inicio = perf_counter()

    for _, linha_manifesto in manifesto.iterrows():
        slug = linha_manifesto["slug"]
        t_serie = perf_counter()
        linhas, divergencias, empates, checagens, _ = pontuar_serie(
            linha_manifesto,
            deteccoes_dir=deteccoes_dir,
            labels_path=labels_path,
            train_fraction=train_fraction,
            perfil=perfil,
            percentil_baixo=percentil_baixo,
            percentil_alto=percentil_alto,
            corte_defuzzificacao=corte_defuzzificacao,
            contaminacao_consistencia=contaminacao_consistencia,
            frac_refratario=frac_refratario,
        )
        todas_linhas.extend(linhas)
        total_divergencias += divergencias
        total_empates += empates
        total_checagens += checagens
        tempos_por_serie[slug] = round(perf_counter() - t_serie, 2)
        marcas = []
        if divergencias:
            marcas.append(f"{divergencias} DIVERGÊNCIA(S)")
        if empates:
            marcas.append(f"{empates} empate(s) no limiar")
        marca = f"  ({', '.join(marcas)})" if marcas else ""
        print(f"  {slug:52s} {perf_counter() - t_serie:5.1f}s{marca}")

    novas = pd.DataFrame(todas_linhas, columns=COLUNAS_NAB)

    # nab_scores.csv: descarta fuzzy pré-existente (só com --forcar chega aqui)
    # e anexa as novas linhas às 912 das formas rígida/adaptativa.
    base = nab_scores[nab_scores["forma_limiar"] != FORMA]
    pd.concat([base, novas], ignore_index=True).to_csv(nab_scores_path, index=False)

    # vencedores.csv: idem, só para a forma fuzzy.
    vencedores = pd.read_csv(vencedores_path)
    vencedores_base = vencedores[vencedores["forma_limiar"] != FORMA]
    pd.concat(
        [vencedores_base, _vencedores(novas)], ignore_index=True
    ).to_csv(vencedores_path, index=False)

    tempo_total = perf_counter() - inicio
    n_erros = int(novas["erro"].astype(bool).sum())
    resumo = {
        "data": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "forma_limiar": FORMA,
        "n_series": int(len(manifesto)),
        "n_metodos": len(METODOS),
        "n_linhas_novas": int(len(novas)),
        "n_linhas_nab_scores_total": int(len(base) + len(novas)),
        "n_erros": n_erros,
        "parametros_fuzzy": {
            "percentil_baixo": percentil_baixo,
            "percentil_alto": percentil_alto,
            "corte_defuzzificacao": corte_defuzzificacao,
            "train_fraction": train_fraction,
            "perfil": perfil,
            "frac_refratario": frac_refratario,
        },
        "consistencia_rigido": {
            "contaminacao": contaminacao_consistencia,
            "n_checagens": total_checagens,
            "n_divergencias": total_divergencias,
            "n_empates_no_limiar": total_empates,
        },
        "tempo_total_s": round(tempo_total, 1),
        "tempos_por_serie_s": tempos_por_serie,
        "versoes": versoes_bibliotecas(),
    }
    (output_dir / "resumo_limiarizacao.json").write_text(
        json.dumps(resumo, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print(
        f"\n{len(manifesto)} séries · {len(novas)} linhas novas ({FORMA}) · "
        f"{n_erros} erro(s) · consistência: {total_divergencias}/{total_checagens} "
        f"divergência(s) real(is)"
        + (f" (+{total_empates} empate(s) no limiar)" if total_empates else "")
        + f" · {tempo_total:.1f}s"
    )
    print(f"Saída: {nab_scores_path} (agora {len(base) + len(novas)} linhas)")
    return resumo


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nab-source", default="../../Fontes/NAB-master")
    parser.add_argument("--processed-dir", default="data/processed")
    parser.add_argument("--output-dir", default="results/etapa1")
    parser.add_argument("--train-fraction", type=float, default=0.15)
    parser.add_argument("--perfil", default="standard")
    parser.add_argument("--percentil-baixo", type=float, default=70.0)
    parser.add_argument("--percentil-alto", type=float, default=95.0)
    parser.add_argument("--corte-defuzzificacao", type=float, default=0.5)
    parser.add_argument(
        "--contaminacao",
        type=float,
        default=0.01,
        help="usada só na checagem de consistência do rígido (deve bater com "
        "a contamination da Fase B que gerou os deteccoes/).",
    )
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--frac-refratario", type=float, default=FRAC_REFRATARIO_PADRAO,
        help="Período refratário após cada alarme, como fração de n (0 = só dedup "
        "de eventos). Ver src/alarmes.py.",
    )
    parser.add_argument(
        "--forcar",
        action="store_true",
        help="descarta linhas forma_limiar='fuzzy' pré-existentes e regrava.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    pontuar_limiarizacao(
        nab_source=args.nab_source,
        processed_dir=args.processed_dir,
        output_dir=args.output_dir,
        train_fraction=args.train_fraction,
        perfil=args.perfil,
        percentil_baixo=args.percentil_baixo,
        percentil_alto=args.percentil_alto,
        corte_defuzzificacao=args.corte_defuzzificacao,
        contaminacao_consistencia=args.contaminacao,
        limit=args.limit,
        frac_refratario=args.frac_refratario,
        forcar=args.forcar,
    )
