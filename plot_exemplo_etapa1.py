"""Gera a figura de exemplo do Capítulo 5 (monografia): NAB Score normalizado
dos dezenove métodos para uma única série, facetado pelas três formas de
limiarização (rígido, adaptativo, fuzzy).

Lê `results/etapa1/nab_scores.csv` (Etapa 1, já rodada) — não roda nenhum
detector nem recalcula pontuação. Uso:

    python plot_exemplo_etapa1.py --serie realTraffic__speed_7578
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

# Paleta (dataviz skill, superfície clara — ver referencia/palette.md):
COR_SURFACE = "#fcfcfb"
COR_TEXTO_PRIMARIO = "#0b0b0b"
COR_TEXTO_MUDO = "#898781"
COR_GRADE = "#e1e0d9"
COR_EIXO = "#c3c2b7"
COR_BARRA_NEUTRA = "#e1e0d9"
COR_BARRA_VENCEDOR = "#2a78d6"  # slot categórico 1 (azul), único acento usado

NOMES_METODO = {
    "zscore": "Z-Score",
    "mahalanobis": "Mahalanobis",
    "gmm": "GMM",
    "regressao": "Regressão polinomial",
    "iqr": "IQR",
    "histogram": "Histograma / HBOS",
    "kde": "KDE",
    "media_movel": "Média móvel ±kσ",
    "cusum": "CUSUM",
    "grubbs": "Grubbs",
    "knn": "KNN",
    "lof": "LOF",
    "kmeans": "K-Means",
    "cblof": "CBLOF",
    "svm": "One-Class SVM",
    "isolation_forest": "Isolation Forest",
    "pca": "PCA",
    "autoencoder": "Autoencoder",
    "arima": "ARIMA",
}

FORMAS = [("rigido", "Rígido"), ("adaptativo", "Adaptativo"), ("fuzzy", "Fuzzy")]


def gerar_figura(nab_scores: pd.DataFrame, serie: str):
    dados = nab_scores[nab_scores["serie"] == serie].copy()
    if dados.empty:
        raise ValueError(f"Série '{serie}' não encontrada em nab_scores.csv")
    dados["metodo_nome"] = dados["metodo"].map(NOMES_METODO).fillna(dados["metodo"])

    # Ordem fixa dos métodos nas três facetas = a ordem por escore na forma
    # "rigido", para que a queda de posição/escore de um mesmo método entre
    # painéis fique visualmente comparável (mesma linha em todos os painéis).
    ordem = (
        dados[dados["forma_limiar"] == "rigido"]
        .sort_values("score_normalizado")["metodo_nome"]
        .tolist()
    )

    figura, eixos = plt.subplots(
        1, 3, figsize=(11, 5.2), sharey=True, facecolor=COR_SURFACE
    )

    for eixo, (forma, titulo) in zip(eixos, FORMAS):
        sub = dados[dados["forma_limiar"] == forma].set_index("metodo_nome").reindex(ordem)
        vencedor = sub["score_normalizado"].idxmax()
        cores = [
            COR_BARRA_VENCEDOR if metodo == vencedor else COR_BARRA_NEUTRA
            for metodo in sub.index
        ]
        eixo.set_facecolor(COR_SURFACE)
        eixo.barh(
            sub.index,
            sub["score_normalizado"],
            color=cores,
            edgecolor=COR_EIXO,
            linewidth=0.6,
            height=0.68,
            zorder=3,
        )
        eixo.axvline(0, color=COR_TEXTO_MUDO, linewidth=0.9, linestyle="--", zorder=2)
        eixo.set_xscale("symlog", linthresh=20, linscale=0.9)
        eixo.set_title(titulo, color=COR_TEXTO_PRIMARIO, fontsize=11, fontweight="bold")
        eixo.set_xlabel("NAB Score normalizado (escala simétrica log)", color=COR_TEXTO_MUDO, fontsize=8.5)
        eixo.tick_params(colors=COR_TEXTO_MUDO, labelsize=8.5)
        eixo.grid(axis="x", color=COR_GRADE, linewidth=0.7, zorder=0)
        for spine in ("top", "right", "left"):
            eixo.spines[spine].set_visible(False)
        eixo.spines["bottom"].set_color(COR_EIXO)

        score_vencedor = sub.loc[vencedor, "score_normalizado"]
        eixo.annotate(
            f"{score_vencedor:.1f}".replace(".", ","),
            xy=(score_vencedor, vencedor),
            xytext=(8 if score_vencedor >= 0 else -8, 0),
            textcoords="offset points",
            va="center",
            ha="left" if score_vencedor >= 0 else "right",
            fontsize=8.5,
            fontweight="bold",
            color=COR_TEXTO_PRIMARIO,
        )

    eixos[0].tick_params(axis="y", labelsize=9)
    figura.suptitle(
        f"NAB Score normalizado por método — série {serie.replace('__', '/')}",
        color=COR_TEXTO_PRIMARIO,
        fontsize=12,
        fontweight="bold",
        y=1.02,
    )
    legenda = [
        plt.Rectangle((0, 0), 1, 1, facecolor=COR_BARRA_VENCEDOR, edgecolor="none"),
        plt.Rectangle((0, 0), 1, 1, facecolor=COR_BARRA_NEUTRA, edgecolor=COR_EIXO),
    ]
    figura.legend(
        legenda,
        ["Método vencedor (maior escore) na forma", "Demais métodos"],
        loc="lower center",
        ncol=2,
        frameon=False,
        bbox_to_anchor=(0.5, -0.04),
        fontsize=9,
        labelcolor=COR_TEXTO_PRIMARIO,
    )
    figura.tight_layout()
    return figura


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--serie", default="realTraffic__speed_7578")
    parser.add_argument(
        "--nab-scores",
        default="results/etapa1/nab_scores.csv",
        help="Caminho para o nab_scores.csv já gerado pela Etapa 1.",
    )
    parser.add_argument(
        "--saida",
        default=None,
        help="Caminho do PNG de saída (default: results/figures/etapa1_exemplo_<serie>.png).",
    )
    args = parser.parse_args()

    nab_scores = pd.read_csv(args.nab_scores)
    figura = gerar_figura(nab_scores, args.serie)

    saida = Path(args.saida) if args.saida else Path("results/figures") / f"etapa1_exemplo_{args.serie}.png"
    saida.parent.mkdir(parents=True, exist_ok=True)
    figura.savefig(saida, dpi=200, bbox_inches="tight", facecolor=figura.get_facecolor())
    print(f"Figura salva em {saida}")


if __name__ == "__main__":
    main()
