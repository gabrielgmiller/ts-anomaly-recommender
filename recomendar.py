"""Recomenda metodos de deteccao de anomalias para UMA serie nova, sem
executar nenhum detector: extrai o perfil da serie e consulta as series
parecidas da base de conhecimento (src/recomendador.py).

Usa a base de data/base_conhecimento/ e os hiperparametros escolhidos na
validacao (results/recomendador/base_<base>/config_final.json).

Uso:
    python recomendar.py caminho/serie.csv            # 6 melhores opcoes
    python recomendar.py caminho/serie.csv --n 10     # expande para 10
    python recomendar.py caminho/serie.csv --n 0      # todos os 19
    python recomendar.py serie.csv --coluna valor     # coluna dos valores

O CSV precisa de uma coluna numerica com os valores (por padrao `value`;
sem ela, usa a primeira coluna numerica).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from src.recomendador import BaseConhecimento, RecomendadorSimilaridade


def carregar_recomendador(pasta_base: str = "data/base_conhecimento", base: str = "todas",
                          pasta_resultados: str = "results/recomendador") -> RecomendadorSimilaridade:
    config = json.loads((Path(pasta_resultados) / f"base_{base}" / "config_final.json").read_text(encoding="utf-8"))
    perfis = pd.read_csv(Path(pasta_base) / "perfis.csv", index_col=0)
    desempenho = pd.read_csv(Path(pasta_base) / "desempenho.csv")
    if base == "informativas":
        maximo = desempenho.groupby("serie")["score_normalizado"].max()
        desempenho = desempenho[desempenho["serie"].isin(maximo.index[maximo > 0])]
    bc = BaseConhecimento(perfis.drop(columns=["origem"], errors="ignore"), desempenho)
    return RecomendadorSimilaridade(config["k_vizinhos"], config["peso"]).ajustar(bc)


def ler_valores(caminho: str, coluna: str | None) -> pd.Series:
    df = pd.read_csv(caminho)
    if coluna:
        return df[coluna]
    if "value" in df:
        return df["value"]
    numericas = df.select_dtypes("number").columns
    if not len(numericas):
        raise ValueError(f"{caminho}: nenhuma coluna numerica")
    return df[numericas[0]]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("serie_csv")
    parser.add_argument("--n", type=int, default=6, help="quantas opcoes mostrar (0 = todas)")
    parser.add_argument("--coluna", default=None)
    parser.add_argument("--base", choices=["informativas", "todas"], default="todas",
                        help="todas = base usada em producao (melhor resultado na validacao por grupo de 08/10/2026)")
    args = parser.parse_args()

    rec = carregar_recomendador(base=args.base)
    tabela = rec.recomendar_serie(ler_valores(args.serie_csv, args.coluna), args.n or None)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 80)
    print(f"base: {len(rec.base)} series; k={rec.k_vizinhos} vizinhos, peso={rec.peso}")
    print(tabela.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
