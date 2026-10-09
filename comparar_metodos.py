"""Fase C: comparacao estatistica entre os 19 metodos de deteccao.

Le results/etapa1/nab_scores.csv (24 series x 19 metodos x 3 formas de
limiarizacao) e, para cada forma de limiarizacao separadamente, roda:

- teste de Friedman (scipy.stats.friedmanchisquare) sobre a matriz
  serie x metodo de score_normalizado, tratando cada serie como um bloco;
- se o resultado for significativo (p < 0.05), post-hoc de Nemenyi
  (scikit_posthocs.posthoc_nemenyi_friedman) comparando todos os pares
  de metodos;
- rank medio por metodo (base do diagrama de diferenca critica,
  Demsar 2006).

Blocos (desde 08/10/2026, `--agrupamento`, default "base"): series que nao
sao independentes -- no UCR, as variantes DISTORTED/NOISE/original da mesma
serie-base; no NAB, series da mesma entidade (src/grupos_series.py) -- viram
UM bloco, com a media do score_normalizado de cada metodo entre as series
do grupo. Tratar 250 series do UCR (100 series-base) como 250 blocos
independentes deixa chi2 e p-valores otimistas. `--agrupamento serie`
reproduz o comportamento antigo (1 bloco por serie).

Nao re-executa nenhum metodo de deteccao nem recalcula score algum; e
so uma camada de analise sobre a matriz ja calculada na Etapa 1.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import scikit_posthocs as sp
from scipy import stats

from src.grupos_series import grupos

FORMAS_LIMIAR = ["rigido", "adaptativo", "fuzzy"]
NIVEL_SIGNIFICANCIA = 0.05


def montar_matriz_serie_metodo(nab_scores: pd.DataFrame, forma_limiar: str) -> pd.DataFrame:
    """Pivota nab_scores para uma matriz serie (linha) x metodo (coluna).

    Levanta ValueError se houver erro registrado ou valor faltante em
    score_normalizado para essa forma de limiarizacao -- a Etapa 1 nao
    teve falhas, entao qualquer buraco aqui indica um problema a investigar,
    nao algo pra silenciar.
    """
    subconjunto = nab_scores[nab_scores["forma_limiar"] == forma_limiar]

    com_erro = subconjunto[subconjunto["erro"].notna()]
    if not com_erro.empty:
        raise ValueError(
            f"forma_limiar={forma_limiar!r} tem {len(com_erro)} linha(s) com erro "
            "registrado -- resolva antes de comparar (ex.: serie/metodo que falhou)."
        )

    matriz = subconjunto.pivot(index="serie", columns="metodo", values="score_normalizado")
    if matriz.isna().any().any():
        faltantes = matriz.columns[matriz.isna().any()].tolist()
        raise ValueError(
            f"forma_limiar={forma_limiar!r} tem score_normalizado faltante nos "
            f"metodos {faltantes} -- matriz precisa ser completa (serie x metodo)."
        )
    return matriz


def agregar_por_grupo(
    matriz: pd.DataFrame, origem_por_serie: pd.Series, agrupamento: str = "base"
) -> pd.DataFrame:
    """Matriz grupo (linha) x metodo (coluna): media do score_normalizado das
    series de cada grupo. Com agrupamento="serie", devolve a matriz como esta."""
    if agrupamento == "serie":
        return matriz
    rotulos = grupos(matriz.index, origem_por_serie.reindex(matriz.index).tolist(), agrupamento)
    return matriz.groupby(pd.Index(rotulos, name="grupo")).mean()


def origem_das_series(nab_scores: pd.DataFrame) -> pd.Series:
    """'UCR' se categoria == 'ucr' (run_etapa1_ucr.py), senao 'NAB'."""
    por_serie = nab_scores.drop_duplicates("serie").set_index("serie")["categoria"]
    return por_serie.map(lambda c: "UCR" if str(c).lower() == "ucr" else "NAB")


def calcular_ranks_medios(matriz: pd.DataFrame) -> pd.Series:
    """Rank medio por metodo; rank 1 = melhor score_normalizado naquela serie."""
    ranks_por_serie = matriz.rank(axis=1, ascending=False, method="average")
    return ranks_por_serie.mean(axis=0).sort_values()


def _grupos_maximais_indistinguiveis(nemenyi: pd.DataFrame, metodos_ordenados: list[str]) -> list[tuple[int, int]]:
    """Runs (i, j) contiguos na ordenacao por rank medio onde o metodo em i
    nao e estatisticamente distinguivel (p >= 0.05) de nenhum metodo entre
    i e j, mantendo so os runs maximais (nao contidos em nenhum outro) --
    a relacao de indistinguibilidade nao e transitiva, entao grupos maximais
    podem (e costumam, com muitos metodos) se sobrepor."""
    n = len(metodos_ordenados)
    runs = []
    for i in range(n):
        j = i
        while (
            j + 1 < n
            and nemenyi.loc[metodos_ordenados[i], metodos_ordenados[j + 1]] >= NIVEL_SIGNIFICANCIA
        ):
            j += 1
        if j > i:
            runs.append((i, j))

    return [
        run
        for run in runs
        if not any(
            outro != run and outro[0] <= run[0] and outro[1] >= run[1] for outro in runs
        )
    ]


def plotar_diferenca_critica(
    ranks_medios: pd.Series, n_series: int, nemenyi: pd.DataFrame, caminho_saida: Path
) -> None:
    """Diagrama de diferenca critica (Demsar 2006): rank medio por metodo,
    com barras verticais ligando os grupos maximais de metodos estatisticamente
    indistinguiveis (p >= 0.05 no post-hoc de Nemenyi), um nivel (posicao em x)
    por grupo -- grupos podem se sobrepor em y, por isso nao compartilham nivel."""
    metodos_ordenados = ranks_medios.index.tolist()
    n_metodos = len(metodos_ordenados)

    grupos = _grupos_maximais_indistinguiveis(nemenyi, metodos_ordenados)
    n_niveis = max(len(grupos), 1)

    largura_extra = 2.5 + 0.4 * len(grupos)
    fig, ax = plt.subplots(figsize=(10 + largura_extra, max(4, n_metodos * 0.35)))
    y_pos = range(n_metodos)
    ax.barh(y_pos, ranks_medios.values, color="#4477AA")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(metodos_ordenados)
    ax.invert_yaxis()
    ax.set_xlabel("Rank medio (menor = melhor)")
    ax.set_title(f"Diagrama de diferenca critica -- Nemenyi (n_blocos={n_series})")

    x_max = ranks_medios.max()
    deslocamento = x_max * 0.04
    for nivel, (i, j) in enumerate(grupos):
        x = x_max + deslocamento * (nivel + 1)
        ax.plot([x, x], [i, j], color="black", linewidth=2)
    ax.set_xlim(right=x_max + deslocamento * (n_niveis + 1))

    fig.tight_layout()
    fig.savefig(caminho_saida, dpi=150)
    plt.close(fig)


def comparar_forma_limiar(
    nab_scores: pd.DataFrame, forma_limiar: str, saida_dir: Path, agrupamento: str = "base"
) -> dict:
    tabelas_dir = saida_dir / "tabelas"
    figuras_dir = saida_dir / "figuras"
    tabelas_dir.mkdir(parents=True, exist_ok=True)
    figuras_dir.mkdir(parents=True, exist_ok=True)

    matriz_series = montar_matriz_serie_metodo(nab_scores, forma_limiar)
    n_series = len(matriz_series)
    matriz = agregar_por_grupo(matriz_series, origem_das_series(nab_scores), agrupamento)
    n_blocos, n_metodos = matriz.shape

    estatistica, p_valor = stats.friedmanchisquare(*[matriz[coluna] for coluna in matriz.columns])

    ranks_medios = calcular_ranks_medios(matriz)
    ranks_medios.rename("rank_medio").rename_axis("metodo").to_csv(
        tabelas_dir / f"ranks_medios_{forma_limiar}.csv"
    )

    resumo = {
        "forma_limiar": forma_limiar,
        "n_series": n_series,
        "agrupamento": agrupamento,
        "n_blocos": n_blocos,
        "n_metodos": n_metodos,
        "estatistica_friedman": float(estatistica),
        "p_valor_friedman": float(p_valor),
        "significativo": bool(p_valor < NIVEL_SIGNIFICANCIA),
        "nemenyi_executado": False,
    }

    if p_valor < NIVEL_SIGNIFICANCIA:
        nemenyi = sp.posthoc_nemenyi_friedman(matriz.to_numpy())
        nemenyi.index = matriz.columns
        nemenyi.columns = matriz.columns
        nemenyi.to_csv(tabelas_dir / f"nemenyi_{forma_limiar}.csv")
        plotar_diferenca_critica(
            ranks_medios, n_blocos, nemenyi, figuras_dir / f"diagrama_diferenca_critica_{forma_limiar}.png"
        )
        resumo["nemenyi_executado"] = True

    return resumo


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--nab-scores",
        default="results/etapa1/nab_scores.csv",
        help="CSV de entrada com os scores da Etapa 1 (default: results/etapa1/nab_scores.csv)",
    )
    parser.add_argument(
        "--saida",
        default="results/etapa1/comparacao_estatistica",
        help="Diretorio de saida (default: results/etapa1/comparacao_estatistica)",
    )
    parser.add_argument(
        "--agrupamento",
        choices=["base", "serie"],
        default="base",
        help="blocos do Friedman: 'base' = 1 bloco por grupo de series nao independentes "
        "(src/grupos_series.py); 'serie' = 1 bloco por serie (comportamento antigo)",
    )
    args = parser.parse_args()

    saida_dir = Path(args.saida)
    saida_dir.mkdir(parents=True, exist_ok=True)

    nab_scores = pd.read_csv(args.nab_scores)

    resumos = [
        comparar_forma_limiar(nab_scores, forma, saida_dir, args.agrupamento) for forma in FORMAS_LIMIAR
    ]

    with open(saida_dir / "friedman_resumo.json", "w", encoding="utf-8") as arquivo:
        json.dump(
            {"nivel_significancia": NIVEL_SIGNIFICANCIA, "agrupamento": args.agrupamento, "formas": resumos},
            arquivo, indent=2, ensure_ascii=False,
        )

    for resumo in resumos:
        print(
            f"{resumo['forma_limiar']:>10}: blocos={resumo['n_blocos']} chi2={resumo['estatistica_friedman']:.3f} "
            f"p={resumo['p_valor_friedman']:.3e} "
            f"({'significativo' if resumo['significativo'] else 'nao significativo'})"
        )


if __name__ == "__main__":
    main()
