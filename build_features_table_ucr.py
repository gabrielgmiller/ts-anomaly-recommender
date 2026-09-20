"""Gera a tabela de meta-características (X do meta-aprendiz) para as
séries padronizadas em `data/processed_ucr/` (saída de
`prepare_ucr_dataset.py`) — equivalente UCR de `build_features_table.py`.

`forca_tendencia`/`forca_sazonalidade` saem `NaN` para todas as séries: o
UCR não tem uma taxa de amostragem real (timestamps são sintéticos, ver
`src/ucr_loader.py`), então a hipótese de sazonalidade diária de
`src.feature_extraction.inferir_periodo_sazonal` não se aplica — é o
comportamento esperado, não um erro (ver comentário em `ucr_loader.py`).
ACF1 e ruído não dependem de timestamp e saem normalmente.

O teste ADF usa `adf_maxlag=20` (defasagem fixa, sem busca por AIC) — a
busca padrão (`autolag="AIC"`, usada pelo NAB) é inviável nas séries
grandes do UCR (~60s/~12GB de RAM por série de 900 mil pontos mesmo já
limitada a 50 defasagens; com defasagem fixa, ~0.8s/~0.8GB). Ver docstring
de `extrair_caracteristicas` em `src/feature_extraction.py`.

Uso:
    python build_features_table_ucr.py
"""

from pathlib import Path

import pandas as pd

from src.feature_extraction import extrair_caracteristicas

PROJECT_ROOT = Path(__file__).resolve().parent
ADF_MAXLAG_UCR = 20


def construir_tabela(manifest_path: Path) -> pd.DataFrame:
    manifest = pd.read_csv(manifest_path)
    linhas = []
    for _, linha in manifest.iterrows():
        caminho_serie = PROJECT_ROOT / linha["arquivo_processado"]
        serie = pd.read_csv(caminho_serie, parse_dates=["timestamp"])
        caracteristicas = extrair_caracteristicas(serie, adf_maxlag=ADF_MAXLAG_UCR)
        registro = {"slug": linha["slug"], "nome_serie": linha["nome_serie"]}
        registro.update(caracteristicas.as_dict())
        linhas.append(registro)
        aviso = f" [{registro['aviso']}]" if registro["aviso"] else ""
        print(
            f"  OK  {linha['slug']:45s} F_T={registro['forca_tendencia']:.3f} "
            f"F_S={registro['forca_sazonalidade']:.3f} ACF1={registro['acf1']:.3f} "
            f"ADF_p={registro['adf_pvalor']:.3f}{aviso}"
        )
    return pd.DataFrame(linhas)


if __name__ == "__main__":
    manifest_path = PROJECT_ROOT / "data/processed_ucr/dataset_manifest_ucr.csv"
    tabela = construir_tabela(manifest_path)
    saida = PROJECT_ROOT / "data/processed_ucr/meta_features_ucr.csv"
    tabela.to_csv(saida, index=False)
    print(f"\n{len(tabela)} séries caracterizadas. Salvo em: {saida}")
    n_com_aviso = tabela["aviso"].notna().sum()
    if n_com_aviso:
        print(f"Atenção: {n_com_aviso} série(s) com aviso (ver coluna 'aviso').")
