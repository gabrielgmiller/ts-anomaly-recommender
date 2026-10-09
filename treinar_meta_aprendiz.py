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
finalistas (todos os 19 métodos são classes possíveis).

Mudanças de 08/10/2026 (ver `docs/registro_fases_cd_2026-10-08.md`):
- Validação por **leave-one-group-out** (`src/grupos_series.py`, padrão
  "base"): as variantes DISTORTED/NOISE/original de uma série do UCR (e
  séries da mesma entidade no NAB) saem juntas do treino. O LOSO antigo
  deixava a "gêmea" no treino e inflava a acurácia.
- `taxa_anomalia_rotulada` saiu das features: vem dos rótulos (vazamento).
- Só séries **informativas** na forma (melhor método com score > 0): nas
  demais o "vencedor" é só o menos ruim e o rótulo seria ruído.
- `acuracia_maioria` = prever sempre a classe mais frequente do treino de
  cada fold (mesma validação), para dar escala à acurácia do modelo.

Saída em `results/meta_aprendiz/<forma>/`:
  - relatorio_classificacao.json   precision/recall/f1 por método (validação por grupo)
  - matriz_confusao.csv            vencedor real x previsto (validação por grupo)
  - previsoes.csv                  série, grupo, real, previsto, maioria
  - importancia_features.csv       permutation importance (modelo final)
  - resumo.json                    acurácia, acurácia da maioria, n_series, n_grupos

Uso:
    python treinar_meta_aprendiz.py                       # grupos = "base"
    python treinar_meta_aprendiz.py --agrupamento serie   # LOSO antigo (diagnóstico)
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import LeaveOneGroupOut

from src.grupos_series import grupos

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
    meta_features: pd.DataFrame, vencedores: pd.DataFrame, so_informativas: bool = True
) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """@return (X, y, slugs) -- só séries com vencedor e, com
    `so_informativas`, só aquelas em que o vencedor tem score > 0 (nas
    demais nenhum método supera "não detectar nada")."""
    if so_informativas:
        vencedores = vencedores[vencedores["score_vencedor"] > 0]
    tabela = meta_features.merge(
        vencedores[["serie", "metodo_vencedor"]], left_on="slug", right_on="serie", how="inner"
    )
    X = tabela[COLUNAS_FEATURES]
    y = tabela["metodo_vencedor"]
    return X, y, tabela["slug"]


def grupos_do_dataset(X: pd.DataFrame, slugs: pd.Series, agrupamento: str = "base") -> np.ndarray:
    origens = np.where(X["origem_ucr"].to_numpy() == 1, "UCR", "NAB")
    return np.array(grupos(slugs.tolist(), origens.tolist(), agrupamento))


def validar_por_grupo(
    X: pd.DataFrame, y: pd.Series, grupos_series: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Leave-one-group-out: cada grupo é previsto por um modelo treinado nos
    demais grupos. @return (previsões do modelo, previsões da classe
    majoritária do treino do fold), na mesma ordem de `y`."""
    y_pred = np.empty(len(y), dtype=object)
    y_maioria = np.empty(len(y), dtype=object)
    for treino_idx, teste_idx in LeaveOneGroupOut().split(X, y, grupos_series):
        y_tr = y.iloc[treino_idx]
        y_maioria[teste_idx] = y_tr.value_counts().idxmax()
        if y_tr.nunique() == 1:
            y_pred[teste_idx] = y_tr.iloc[0]
            continue
        modelo = HistGradientBoostingClassifier(random_state=RANDOM_STATE)
        modelo.fit(X.iloc[treino_idx], y_tr)
        y_pred[teste_idx] = modelo.predict(X.iloc[teste_idx])
    return y_pred, y_maioria


def treinar_e_avaliar(
    forma_limiar: str,
    meta_features: pd.DataFrame,
    vencedores_forma: pd.DataFrame,
    saida_dir: Path,
    agrupamento: str = "base",
) -> dict:
    X, y, slugs = montar_dataset(meta_features, vencedores_forma)
    saida_forma = saida_dir / forma_limiar
    saida_forma.mkdir(parents=True, exist_ok=True)

    grupos_series = grupos_do_dataset(X, slugs, agrupamento)
    y_pred, y_maioria = validar_por_grupo(X, y, grupos_series)
    acuracia = accuracy_score(y, y_pred)
    acuracia_maioria = accuracy_score(y, y_maioria)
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

    pd.DataFrame({"serie": slugs, "grupo": grupos_series, "real": y, "previsto": y_pred,
                  "maioria": y_maioria}).to_csv(saida_forma / "previsoes.csv", index=False)

    resumo = {
        "forma_limiar": forma_limiar,
        "validacao": f"leave-one-group-out ({agrupamento})",
        "series": "informativas (score_vencedor > 0)",
        "n_series": len(y),
        "n_series_nab": int((X["origem_ucr"] == 0).sum()),
        "n_series_ucr": int((X["origem_ucr"] == 1).sum()),
        "n_grupos": int(len(set(grupos_series))),
        "n_metodos_distintos_vencedores": int(y.nunique()),
        "acuracia": acuracia,
        "acuracia_maioria": acuracia_maioria,
        "classe_mais_frequente": y.value_counts().idxmax(),
        "metodos_nunca_previstos": sorted(set(y.unique()) - set(y_pred)),
    }
    with open(saida_forma / "resumo.json", "w", encoding="utf-8") as arquivo:
        json.dump(resumo, arquivo, indent=2, ensure_ascii=False)

    print(
        f"  {forma_limiar:12s} acurácia={acuracia:.3f} (maioria={acuracia_maioria:.3f})  "
        f"n={len(y)}  grupos={len(set(grupos_series))}  métodos distintos={y.nunique()}"
    )
    return resumo


def treinar_meta_aprendiz(
    *,
    nab_features_path: str | Path = "data/processed/meta_features.csv",
    ucr_features_path: str | Path = "data/processed_ucr/meta_features_ucr.csv",
    nab_vencedores_path: str | Path = "results/etapa1/vencedores.csv",
    ucr_vencedores_path: str | Path = "results/etapa1_ucr/vencedores.csv",
    saida_dir: str | Path = "results/meta_aprendiz",
    agrupamento: str = "base",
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
        resumos.append(
            treinar_e_avaliar(forma, meta_features, vencedores_forma, saida_dir, agrupamento)
        )

    resumo_geral = {"agrupamento": agrupamento, "features": COLUNAS_FEATURES, "formas": resumos}
    with open(saida_dir / "resumo_geral.json", "w", encoding="utf-8") as arquivo:
        json.dump(resumo_geral, arquivo, indent=2, ensure_ascii=False)
    return resumo_geral


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--agrupamento", choices=["base", "familia", "serie"], default="base")
    parser.add_argument("--saida", default="results/meta_aprendiz")
    args = parser.parse_args()
    treinar_meta_aprendiz(saida_dir=args.saida, agrupamento=args.agrupamento)
