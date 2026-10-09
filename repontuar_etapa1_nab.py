"""Repontua a Etapa 1 do NAB a partir das detecções JÁ SALVAS
(`<output-dir>/deteccoes/<slug>.csv.gz`), sem re-rodar nenhum detector —
equivalente, no NAB, ao caminho de retomada de `run_etapa1_ucr.py`.

Por que existe: re-rodar `run_etapa1.py` noutro ambiente não reproduz as
detecções bit a bit. As do NAB-24 foram geradas noutro computador (Python
3.14 / numpy 2.4.6 / scipy 1.17.1 / scikit-learn 1.9.0); nesta máquina
(3.13 / 2.5.3 / 1.18.1 / 1.9.1) LOF, One-Class SVM e ARIMA dão escores
ligeiramente diferentes e decisões trocadas perto do limiar. Para que uma
mudança SÓ de pontuação (ex.: pós-processamento em alarmes, `src/alarmes.py`)
não se misture com uma mudança de detecção, repontua-se sobre as mesmas
detecções.

Pontua as 3 formas (rígido e adaptativo lidos de `deteccoes/`; fuzzy
recalculado como em `pontuar_limiarizacao.py`, já que no NAB ele não é
gravado em `deteccoes/`) e regrava `nab_scores.csv` e `vencedores.csv`.
`resumo_execucao.json`/`resumo_limiarizacao.json` (que descrevem a rodada
de DETECÇÃO) não são tocados; os metadados desta repontuação vão em
`resumo_repontuacao.json`.

Uso:
    python repontuar_etapa1_nab.py --frac-refratario 0.01
    python repontuar_etapa1_nab.py --processed-dir data/processed_nab_extra \\
        --output-dir results/etapa1_nab_extra --frac-refratario 0.01
"""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import pandas as pd

from pontuar_limiarizacao import pontuar_serie as pontuar_fuzzy
from run_etapa1 import (
    COLUNAS_NAB,
    _descricao_pos_processamento,
    _linha_nab,
    _vencedores,
    carregar_tempos,
    preencher_tempos,
    versoes_bibliotecas,
)
from src.alarmes import FRAC_REFRATARIO_PADRAO
from src.data_loader import load_nab_windows
from src.detection_pipeline import METODOS

PROJECT_ROOT = Path(__file__).resolve().parent
FORMAS_LIMIAR = ["rigido", "adaptativo", "fuzzy"]


def _resolver(caminho: str | Path) -> Path:
    caminho = Path(caminho).expanduser()
    return caminho if caminho.is_absolute() else PROJECT_ROOT / caminho


def pontuar_serie_de_deteccoes(
    linha_manifesto: pd.Series,
    *,
    deteccoes_dir: Path,
    labels_path: Path,
    frac_refratario: float | None = FRAC_REFRATARIO_PADRAO,
    perfil: str = "standard",
    train_fraction: float = 0.15,
    percentil_baixo: float = 70.0,
    percentil_alto: float = 95.0,
    corte_defuzzificacao: float = 0.5,
    contaminacao_consistencia: float = 0.01,
) -> tuple[list[dict], dict]:
    """3 formas × 19 métodos de UMA série do NAB a partir de `deteccoes/`.

    @return (linhas no formato `COLUNAS_NAB`, contagens da checagem de
    consistência do rígido recalibrado — ver `pontuar_limiarizacao.py`)."""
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
                    frac_refratario=frac_refratario,
                )
            )
    linhas_fuzzy, divergencias, empates, checagens, _ = pontuar_fuzzy(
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
    consistencia = {"n_checagens": checagens, "n_divergencias": divergencias, "n_empates": empates}
    return linhas + linhas_fuzzy, consistencia


def repontuar_etapa1_nab(
    *,
    processed_dir: str | Path = "data/processed",
    output_dir: str | Path = "results/etapa1",
    labels_path: str | Path = "data/raw/combined_windows.json",
    frac_refratario: float | None = FRAC_REFRATARIO_PADRAO,
    perfil: str = "standard",
    train_fraction: float = 0.15,
    tempos_de: str | Path | None = None,
) -> dict:
    """`tempos_de`: `nab_scores.csv` de onde copiar `tempo_deteccao_s` (os
    tempos são da rodada de detecção, que não é refeita aqui). Padrão: o
    `nab_scores.csv` já existente em `output_dir`, lido antes de ser
    sobrescrito."""
    processed_dir = _resolver(processed_dir)
    output_dir = _resolver(output_dir)
    labels_path = _resolver(labels_path)
    deteccoes_dir = output_dir / "deteccoes"
    tempos = carregar_tempos(_resolver(tempos_de) if tempos_de else output_dir / "nab_scores.csv")

    manifesto = pd.read_csv(processed_dir / "dataset_manifest.csv")
    todas_linhas: list[dict] = []
    consistencia = {"n_checagens": 0, "n_divergencias": 0, "n_empates": 0}
    inicio = perf_counter()
    for _, linha_manifesto in manifesto.iterrows():
        t0 = perf_counter()
        linhas, cons = pontuar_serie_de_deteccoes(
            linha_manifesto,
            deteccoes_dir=deteccoes_dir,
            labels_path=labels_path,
            frac_refratario=frac_refratario,
            perfil=perfil,
            train_fraction=train_fraction,
        )
        todas_linhas.extend(linhas)
        for chave in consistencia:
            consistencia[chave] += cons[chave]
        print(f"  {linha_manifesto['slug']:55s} {perf_counter() - t0:5.1f}s")

    nab_scores = preencher_tempos(pd.DataFrame(todas_linhas, columns=COLUNAS_NAB), tempos)
    ordem_forma = {forma: i for i, forma in enumerate(FORMAS_LIMIAR)}
    nab_scores = nab_scores.sort_values(
        "forma_limiar", key=lambda s: s.map(ordem_forma), kind="stable"
    ).reset_index(drop=True)
    nab_scores.to_csv(output_dir / "nab_scores.csv", index=False)
    _vencedores(nab_scores).to_csv(output_dir / "vencedores.csv", index=False)

    erros = nab_scores["erro"].fillna("").astype(str)
    resumo = {
        "data": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "origem_deteccoes": str(deteccoes_dir),
        "observacao": "repontuação das detecções já salvas; nenhum detector re-rodado",
        "n_series": int(len(manifesto)),
        "formas_limiar": FORMAS_LIMIAR,
        "perfil": perfil,
        "train_fraction": train_fraction,
        "frac_refratario": frac_refratario,
        "pos_processamento": _descricao_pos_processamento(frac_refratario),
        "n_linhas_nab_scores": int(len(nab_scores)),
        "n_linhas_com_erro": int((erros != "").sum()),
        "n_linhas_sem_tempo": int(nab_scores["tempo_deteccao_s"].isna().sum()),
        "consistencia_rigido": consistencia,
        "tempo_total_s": round(perf_counter() - inicio, 1),
        "versoes": versoes_bibliotecas(),
    }
    (output_dir / "resumo_repontuacao.json").write_text(
        json.dumps(resumo, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(
        f"\n{len(manifesto)} séries · {len(nab_scores)} linhas · "
        f"{resumo['n_linhas_com_erro']} com erro · {resumo['tempo_total_s']}s"
    )
    return resumo


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed-dir", default="data/processed")
    parser.add_argument("--output-dir", default="results/etapa1")
    parser.add_argument("--labels", default="data/raw/combined_windows.json")
    parser.add_argument("--frac-refratario", type=float, default=FRAC_REFRATARIO_PADRAO)
    parser.add_argument("--perfil", default="standard")
    parser.add_argument("--train-fraction", type=float, default=0.15)
    parser.add_argument("--tempos-de", default=None,
                        help="nab_scores.csv de onde copiar tempo_deteccao_s (padrão: o existente na saída)")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    repontuar_etapa1_nab(
        processed_dir=args.processed_dir,
        output_dir=args.output_dir,
        labels_path=args.labels,
        frac_refratario=args.frac_refratario,
        perfil=args.perfil,
        train_fraction=args.train_fraction,
        tempos_de=args.tempos_de,
    )
