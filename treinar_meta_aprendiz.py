"""Treina e valida o meta-aprendiz: recomenda o método de detecção de
anomalias mais provável de vencer numa série, a partir das suas
características estatísticas (`meta_features.csv`/`meta_features_ucr.csv`).

Combina as duas fontes (NAB, 24 séries + UCR, 247 séries válidas — exclui
as 3 com janela de anomalia de 1 ponto, mesma exclusão da Fase C) numa
única tabela, com uma coluna `origem_ucr` (0/1) marcando a procedência.
`forca_tendencia`/`forca_sazonalidade` são `NaN` em todas as linhas do UCR
(não tem taxa de amostragem real, ver `src/ucr_loader.py`) — usa
`HistGradientBoostingClassifier`, que aceita `NaN` nativamente, em vez de
imputar ou descartar essas colunas (decisão registrada: "pipeline
generalista", sem tratamento por origem).

Um modelo por forma de limiarização (rígido/adaptativo/fuzzy) — a Fase C já
mostrou que o método vencedor muda bastante entre as 3 — sem pré-filtro de
finalistas (todos os 19 métodos são classes possíveis). Validação por
leave-one-series-out (cada série sai do treino, é prevista, entra de
volta): a métrica realista para "qual método recomendar numa série nova".

Saída em `results/meta_aprendiz/<forma>/`:
  - relatorio_classificacao.json   precision/recall/f1 por método (LOSO)
  - matriz_confusao.csv            vencedor real x previsto (LOSO)
  - importancia_features.csv       permutation importance (modelo final)
  - resumo.json                    acurácia, n_series, etc.

Uso:
    python treinar_meta_aprendiz.py
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import LeaveOneOut

PROJECT_ROOT = Path(__file__).resolve().parent
FORMAS_LIMIAR = ["rigido", "adaptativo", "fuzzy"]
RANDOM_STATE = 42

COLUNAS_FEATURES = [
    "n_observacoes",
    "forca_tendencia",
    "forca_sazonalidade",
    "ruido_desvio_padrao",
    "acf1",
    "adf_estatistica",
    "adf_pvalor",
    "estacionaria",
    "taxa_anomalia_rotulada",
    "origem_ucr",
]


def carregar_meta_features(
    nab_path: Path,
    ucr_path: Path,
) -> pd.DataFrame:
    """Combina meta_features.csv (NAB) e meta_features_ucr.csv (UCR) numa
    tabela só, com `origem_ucr` (0=NAB, 1=UCR). `periodo_sazonal_inferido`,
    `categoria`/`nome_serie` e `aviso` não entram (não comparáveis entre as
    duas origens ou não numéricos) — só a coluna de identificação `slug`."""
    nab = pd.read_csv(nab_path)
    nab["origem_ucr"] = 0
    ucr = pd.read_csv(ucr_path)
    ucr["origem_ucr"] = 1

    combinado = pd.concat([nab, ucr], ignore_index=True, sort=False)
    combinado["estacionaria"] = combinado["estacionaria"].astype(float)
    return combinado[["slug", "origem_ucr"] + COLUNAS_FEATURES[:-1]]


def carregar_vencedores(nab_path: Path, ucr_path: Path, forma_limiar: str) -> pd.DataFrame:
    nab = pd.read_csv(nab_path)
    ucr = pd.read_csv(ucr_path)
    combinado = pd.concat([nab, ucr], ignore_index=True)
    return combinado[combinado["forma_limiar"] == forma_limiar]


def montar_dataset(
    meta_features: pd.DataFrame, vencedores: pd.DataFrame
) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """@return (X, y, slugs) -- só séries com vencedor válido (as 3 do UCR
    com janela de 1 ponto não têm score em nenhum método, então não
    aparecem em `vencedores` e são excluídas aqui por construção)."""
    tabela = meta_features.merge(
        vencedores[["serie", "metodo_vencedor"]], left_on="slug", right_on="serie", how="inner"
    )
    X = tabela[COLUNAS_FEATURES]
    y = tabela["metodo_vencedor"]
    return X, y, tabela["slug"]


def validar_loso(X: pd.DataFrame, y: pd.Series) -> np.ndarray:
    """Leave-one-series-out: cada série é prevista por um modelo treinado
    em todas as outras. @return vetor de previsões, mesma ordem de `y`."""
    y_pred = np.empty(len(y), dtype=object)
    for treino_idx, teste_idx in LeaveOneOut().split(X):
        modelo = HistGradientBoostingClassifier(random_state=RANDOM_STATE)
        modelo.fit(X.iloc[treino_idx], y.iloc[treino_idx])
        y_pred[teste_idx[0]] = modelo.predict(X.iloc[teste_idx])[0]
    return y_pred


def treinar_e_avaliar(
    forma_limiar: str,
    meta_features: pd.DataFrame,
    vencedores_forma: pd.DataFrame,
    saida_dir: Path,
) -> dict:
    X, y, slugs = montar_dataset(meta_features, vencedores_forma)
    saida_forma = saida_dir / forma_limiar
    saida_forma.mkdir(parents=True, exist_ok=True)

    y_pred = validar_loso(X, y)
    acuracia = accuracy_score(y, y_pred)
    rotulos = sorted(set(y) | set(y_pred))

    relatorio = classification_report(y, y_pred, labels=rotulos, output_dict=True, zero_division=0)
    with open(saida_forma / "relatorio_classificacao.json", "w", encoding="utf-8") as arquivo:
        json.dump(relatorio, arquivo, indent=2, ensure_ascii=False)

    matriz = confusion_matrix(y, y_pred, labels=rotulos)
    pd.DataFrame(matriz, index=rotulos, columns=rotulos).to_csv(saida_forma / "matriz_confusao.csv")

    modelo_final = HistGradientBoostingClassifier(random_state=RANDOM_STATE).fit(X, y)
    importancia = permutation_importance(
        modelo_final, X, y, n_repeats=20, random_state=RANDOM_STATE, n_jobs=-1
    )
    pd.DataFrame(
        {"feature": COLUNAS_FEATURES, "importancia_media": importancia.importances_mean,
         "importancia_desvio": importancia.importances_std}
    ).sort_values("importancia_media", ascending=False).to_csv(
        saida_forma / "importancia_features.csv", index=False
    )

    resumo = {
        "forma_limiar": forma_limiar,
        "n_series": len(y),
        "n_metodos_distintos_vencedores": int(y.nunique()),
        "acuracia_loso": acuracia,
        "metodos_nunca_previstos": sorted(set(y.unique()) - set(y_pred)),
    }
    with open(saida_forma / "resumo.json", "w", encoding="utf-8") as arquivo:
        json.dump(resumo, arquivo, indent=2, ensure_ascii=False)

    print(
        f"  {forma_limiar:12s} acurácia LOSO={acuracia:.3f}  "
        f"n={len(y)}  métodos distintos={y.nunique()}"
    )
    return resumo


def treinar_meta_aprendiz(
    *,
    nab_features_path: str | Path = "data/processed/meta_features.csv",
    ucr_features_path: str | Path = "data/processed_ucr/meta_features_ucr.csv",
    nab_vencedores_path: str | Path = "results/etapa1/vencedores.csv",
    ucr_vencedores_path: str | Path = "results/etapa1_ucr/vencedores.csv",
    saida_dir: str | Path = "results/meta_aprendiz",
) -> dict:
    saida_dir = PROJECT_ROOT / saida_dir if not Path(saida_dir).is_absolute() else Path(saida_dir)
    saida_dir.mkdir(parents=True, exist_ok=True)

    meta_features = carregar_meta_features(
        PROJECT_ROOT / nab_features_path, PROJECT_ROOT / ucr_features_path
    )

    resumos = []
    for forma in FORMAS_LIMIAR:
        vencedores_forma = carregar_vencedores(
            PROJECT_ROOT / nab_vencedores_path, PROJECT_ROOT / ucr_vencedores_path, forma
        )
        resumos.append(treinar_e_avaliar(forma, meta_features, vencedores_forma, saida_dir))

    resumo_geral = {"formas": resumos}
    with open(saida_dir / "resumo_geral.json", "w", encoding="utf-8") as arquivo:
        json.dump(resumo_geral, arquivo, indent=2, ensure_ascii=False)
    return resumo_geral


if __name__ == "__main__":
    treinar_meta_aprendiz()
