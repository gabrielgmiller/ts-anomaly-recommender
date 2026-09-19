"""Gera a tabela de meta-características (X do meta-aprendiz) para as
séries padronizadas em `data/processed/` (saída de `prepare_nab_dataset.py`).

Não depende da execução dos 18 detectores — apenas da série já padronizada
— por isso pode ser produzido em paralelo à etapa "Execução dos
experimentos" do cronograma (set/26 (2)), adiantando o próximo marco
("Seleção de finalistas e extração das meta-características", out/26 (1)).

Uso:
    python build_features_table.py
"""

from pathlib import Path

import pandas as pd

from src.feature_extraction import extrair_caracteristicas

PROJECT_ROOT = Path(__file__).resolve().parent


def construir_tabela(manifest_path: Path, processed_dir: Path) -> pd.DataFrame:
    manifest = pd.read_csv(manifest_path)
    linhas = []
    for _, linha in manifest.iterrows():
        caminho_serie = PROJECT_ROOT / linha["arquivo_processado"]
        serie = pd.read_csv(caminho_serie, parse_dates=["timestamp"])
        caracteristicas = extrair_caracteristicas(serie)
        registro = {"slug": linha["slug"], "categoria": linha["categoria"]}
        registro.update(caracteristicas.as_dict())
        linhas.append(registro)
        aviso = f" [{registro['aviso']}]" if registro["aviso"] else ""
        print(f"  OK  {linha['slug']:45s} F_T={registro['forca_tendencia']:.3f} "
              f"F_S={registro['forca_sazonalidade']:.3f} ACF1={registro['acf1']:.3f} "
              f"ADF_p={registro['adf_pvalor']:.3f}{aviso}")
    return pd.DataFrame(linhas)


if __name__ == "__main__":
    manifest_path = PROJECT_ROOT / "data/processed/dataset_manifest.csv"
    processed_dir = PROJECT_ROOT / "data/processed"
    tabela = construir_tabela(manifest_path, processed_dir)
    saida = processed_dir / "meta_features.csv"
    tabela.to_csv(saida, index=False)
    print(f"\n{len(tabela)} séries caracterizadas. Salvo em: {saida}")
    n_com_aviso = tabela["aviso"].notna().sum()
    if n_com_aviso:
        print(f"Atenção: {n_com_aviso} série(s) com aviso (ver coluna 'aviso').")
