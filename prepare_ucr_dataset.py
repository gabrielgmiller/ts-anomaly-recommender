"""Prepara e padroniza as séries do UCR Time Series Anomaly Archive.

Para cada arquivo em `data/ucr_anomaly_archive/series/*.txt`:
1. Carrega e padroniza com `src.ucr_loader.carregar_serie_ucr` (parsing do
   nome do arquivo, timestamps sintéticos, janela de anomalia via
   `src.data_loader.add_window_labels` — mesmo mecanismo do NAB).
2. Salva o resultado em `data/processed_ucr/<slug>.csv` (colunas
   `timestamp`, `value`, `anomalia_real`).
3. Registra metadados por série (linhas, `fim_treino` — o segmento de
   ajuste garantido livre de anomalia pelo próprio arquivo, ver
   "Comparação estatística"/README —, janela de anomalia, % de pontos
   anômalos) em `data/processed_ucr/dataset_manifest_ucr.csv`.

Uso:
    python prepare_ucr_dataset.py
    python prepare_ucr_dataset.py --ucr-source data/ucr_anomaly_archive --limit 5
"""

import argparse
from pathlib import Path

import pandas as pd

from src.ucr_loader import carregar_serie_ucr

PROJECT_ROOT = Path(__file__).resolve().parent


def _caminho_relativo_ou_absoluto(caminho: Path) -> str:
    try:
        return str(caminho.relative_to(PROJECT_ROOT))
    except ValueError:
        return str(caminho)


def preparar_serie(arquivo_origem: Path, processed_dir: Path) -> dict:
    processed_dir.mkdir(parents=True, exist_ok=True)

    serie, metadados = carregar_serie_ucr(arquivo_origem)

    destino_processed = processed_dir / f"{metadados.slug}.csv"
    serie.to_csv(destino_processed, index=False)

    n_anomalos = int(serie["anomalia_real"].sum())
    return {
        "slug": metadados.slug,
        "nome_serie": metadados.nome,
        "n_observacoes": len(serie),
        "fim_treino": metadados.fim_treino,
        "inicio_anomalia": metadados.inicio_anomalia,
        "fim_anomalia": metadados.fim_anomalia,
        "n_pontos_anomalos": n_anomalos,
        "pct_pontos_anomalos": round(100 * n_anomalos / len(serie), 3) if len(serie) else 0.0,
        "arquivo_processado": _caminho_relativo_ou_absoluto(destino_processed),
    }


def preparar_dataset(
    ucr_source: Path,
    processed_dir: Path | None = None,
    limit: int | None = None,
) -> pd.DataFrame:
    series_dir = ucr_source / "series"
    if not series_dir.is_dir():
        raise FileNotFoundError(f"Pasta de séries do UCR não encontrada: {series_dir}")
    processed_dir = processed_dir or (PROJECT_ROOT / "data" / "processed_ucr")

    arquivos = sorted(series_dir.glob("*.txt"))
    if limit is not None:
        arquivos = arquivos[:limit]
    if not arquivos:
        raise FileNotFoundError(f"Nenhum arquivo .txt encontrado em {series_dir}")

    registros = []
    for arquivo in arquivos:
        registro = preparar_serie(arquivo, processed_dir)
        registros.append(registro)
        print(
            f"  OK  {registro['slug']:45s} n={registro['n_observacoes']:>6} "
            f"fim_treino={registro['fim_treino']:>6} "
            f"anomalos={registro['pct_pontos_anomalos']:>5.2f}%"
        )

    manifest = pd.DataFrame(registros)
    colunas_ordem = [
        "slug", "nome_serie", "n_observacoes", "fim_treino", "inicio_anomalia",
        "fim_anomalia", "n_pontos_anomalos", "pct_pontos_anomalos", "arquivo_processado",
    ]
    manifest = manifest[colunas_ordem]
    processed_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = processed_dir / "dataset_manifest_ucr.csv"
    manifest.to_csv(manifest_path, index=False)
    print(f"\n{len(manifest)} série(s) processada(s). Manifesto salvo em {manifest_path}")
    return manifest


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ucr-source", default="data/ucr_anomaly_archive")
    parser.add_argument("--processed-dir", default="data/processed_ucr")
    parser.add_argument("--limit", type=int, default=None)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    preparar_dataset(
        (PROJECT_ROOT / args.ucr_source).resolve(),
        (PROJECT_ROOT / args.processed_dir).resolve(),
        limit=args.limit,
    )
