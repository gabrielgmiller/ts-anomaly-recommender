"""Prepara e padroniza as 24 séries selecionadas do NAB para o TCC-II.

Entrega "ago/26 (1)" do cronograma (Tabela 2 do relatório ANEXO II):
scripts de leitura, tratamento, normalização e geração de janelas de
anomalia; documentação da base.

Para cada série listada em `data/nab_selecao_series.csv` (gerado por
`select_nab_series.py`):
1. Copia o CSV bruto do NAB-master para `data/raw/` (fonte única dentro do
   repositório do experimento, sem depender do caminho externo `Fontes/`).
2. Carrega com `src.data_loader.load_csv_series` e padroniza com
   `src.preprocessing.prepare_time_series` (mesmas funções já usadas por
   `run_real_experiment.py` — nenhuma lógica nova de parsing é introduzida).
3. Marca os pontos dentro de janela de anomalia rotulada
   (`src.data_loader.add_window_labels`).
4. Salva o resultado padronizado em `data/processed/<slug>.csv` (colunas
   `timestamp`, `value`, `anomalia_real`).
5. Registra metadados por série (linhas, intervalo de amostragem mediano,
   período coberto, % de pontos anômalos) em
   `data/processed/dataset_manifest.csv` — a "documentação da base" exigida
   pelo cronograma.

Uso:
    python prepare_nab_dataset.py \
        --selecao data/nab_selecao_series.csv \
        --nab-source ../../Fontes/NAB-master
"""

import argparse
import shutil
from pathlib import Path

import pandas as pd

from src.data_loader import add_window_labels, load_csv_series, load_nab_windows
from src.preprocessing import prepare_time_series

PROJECT_ROOT = Path(__file__).resolve().parent


def _caminho_relativo_ou_absoluto(caminho: Path) -> str:
    try:
        return str(caminho.relative_to(PROJECT_ROOT))
    except ValueError:
        return str(caminho)


def slug_para_arquivo(chave_rotulo: str) -> str:
    """`categoria/arquivo.csv` -> `categoria__arquivo` (sem espaços/pontos)."""
    categoria, arquivo = chave_rotulo.split("/", 1)
    return f"{categoria}__{arquivo.removesuffix('.csv')}"


def preparar_serie(
    csv_origem: Path,
    labels_path: Path,
    chave_rotulo: str,
    raw_dir: Path,
    processed_dir: Path,
) -> dict:
    raw_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)

    slug = slug_para_arquivo(chave_rotulo)
    destino_raw = raw_dir / f"{slug}.csv"
    if not destino_raw.exists():
        shutil.copy2(csv_origem, destino_raw)

    serie = load_csv_series(destino_raw)
    serie = prepare_time_series(serie, "value", "timestamp")
    windows = load_nab_windows(labels_path, chave_rotulo)
    serie = add_window_labels(serie, "timestamp", windows)

    destino_processed = processed_dir / f"{slug}.csv"
    serie.to_csv(destino_processed, index=False)

    intervalos = serie["timestamp"].diff().dropna()
    intervalo_mediano = intervalos.median() if not intervalos.empty else pd.NaT
    n_anomalos = int(serie["anomalia_real"].sum())

    return {
        "slug": slug,
        "chave_rotulo": chave_rotulo,
        "n_observacoes": len(serie),
        "inicio": serie["timestamp"].min(),
        "fim": serie["timestamp"].max(),
        "intervalo_amostragem_mediano": intervalo_mediano,
        "n_janelas_anomalia": len(windows),
        "n_pontos_anomalos": n_anomalos,
        "pct_pontos_anomalos": round(100 * n_anomalos / len(serie), 3) if len(serie) else 0.0,
        "arquivo_processado": _caminho_relativo_ou_absoluto(destino_processed),
    }


def preparar_dataset(
    selecao_path: Path,
    nab_source: Path,
    raw_dir: Path | None = None,
    processed_dir: Path | None = None,
) -> pd.DataFrame:
    selecao = pd.read_csv(selecao_path)
    labels_path = nab_source / "labels" / "combined_windows.json"
    raw_dir = raw_dir or (PROJECT_ROOT / "data" / "raw")
    processed_dir = processed_dir or (PROJECT_ROOT / "data" / "processed")

    registros = []
    for _, linha in selecao.iterrows():
        csv_origem = nab_source / "data" / linha["categoria"] / linha["arquivo"]
        registro = preparar_serie(
            csv_origem, labels_path, linha["chave_rotulo"], raw_dir, processed_dir
        )
        registro["categoria"] = linha["categoria"]
        registros.append(registro)
        print(f"  OK  {linha['chave_rotulo']:55s} n={registro['n_observacoes']:>6} "
              f"anomalos={registro['pct_pontos_anomalos']:>5.2f}%")

    manifest = pd.DataFrame(registros)
    colunas_ordem = [
        "slug", "categoria", "chave_rotulo", "n_observacoes", "inicio", "fim",
        "intervalo_amostragem_mediano", "n_janelas_anomalia", "n_pontos_anomalos",
        "pct_pontos_anomalos", "arquivo_processado",
    ]
    manifest = manifest[colunas_ordem]
    processed_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = processed_dir / "dataset_manifest.csv"
    manifest.to_csv(manifest_path, index=False)
    print(f"\nManifesto salvo em {manifest_path}")
    return manifest


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selecao", default="data/nab_selecao_series.csv")
    parser.add_argument("--nab-source", default="../../Fontes/NAB-master")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    selecao_path = PROJECT_ROOT / args.selecao
    nab_source = (PROJECT_ROOT / args.nab_source).resolve()
    preparar_dataset(selecao_path, nab_source)
