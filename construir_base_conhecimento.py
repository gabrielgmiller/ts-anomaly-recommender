"""Monta a base de conhecimento do recomendador por similaridade.

Para cada serie ja executada (NAB: results/etapa1/nab_scores.csv + as 28
extras em results/etapa1_nab_extra/nab_scores.csv; UCR:
results/etapa1_ucr/nab_scores_validas.csv) extrai o perfil
(`src.feature_extraction.extrair_perfil`, sem rotulo) a partir da serie
processada (data/processed/, data/processed_ucr/) e junta com o desempenho
das 57 opcoes (19 metodos x 3 formas). Nenhum detector e re-executado.

Saida em data/base_conhecimento/:
  perfis.csv       serie x COLUNAS_PERFIL (+ origem)
  desempenho.csv   formato longo: serie, origem, metodo, forma_limiar,
                   score_normalizado, tempo_deteccao_s

Uso:
    python construir_base_conhecimento.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.feature_extraction import COLUNAS_PERFIL, extrair_perfil

FONTES = [
    # (origem, CSV de scores, pasta das series processadas)
    ("NAB", "results/etapa1/nab_scores.csv", "data/processed"),
    # as 28 series elegiveis do NAB fora da amostra de 24 (data/nab_selecao_extra.csv),
    # rodadas com a mesma configuracao da Etapa 1 em 30/09/2026
    ("NAB", "results/etapa1_nab_extra/nab_scores.csv", "data/processed_nab_extra"),
    ("UCR", "results/etapa1_ucr/nab_scores_validas.csv", "data/processed_ucr"),
]
COLUNAS_DESEMPENHO = ["serie", "origem", "metodo", "forma_limiar", "score_normalizado", "tempo_deteccao_s"]


def carregar_desempenho(origem: str, caminho_scores: str) -> pd.DataFrame:
    d = pd.read_csv(caminho_scores)
    com_erro = d["erro"].notna() if "erro" in d else pd.Series(False, index=d.index)
    if com_erro.any():
        series_ruins = d.loc[com_erro, "serie"].unique()
        d = d[~d["serie"].isin(series_ruins)]
        print(f"[{origem}] {len(series_ruins)} serie(s) com erro excluidas: {list(series_ruins)[:5]}")
    return d.assign(origem=origem)[COLUNAS_DESEMPENHO]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--saida", default="data/base_conhecimento")
    args = parser.parse_args()
    saida = Path(args.saida)
    saida.mkdir(parents=True, exist_ok=True)

    desempenhos, perfis = [], []
    for origem, caminho_scores, pasta in FONTES:
        d = carregar_desempenho(origem, caminho_scores)
        completas = d.groupby("serie").size()
        d = d[d["serie"].isin(completas.index[completas == completas.max()])]
        desempenhos.append(d)
        for i, serie in enumerate(sorted(d["serie"].unique()), start=1):
            valores = pd.read_csv(Path(pasta) / f"{serie}.csv", usecols=["value"])["value"]
            perfis.append({"serie": serie, "origem": origem, **extrair_perfil(valores)})
            if i % 25 == 0:
                print(f"[{origem}] {i} perfis")
        print(f"[{origem}] {d['serie'].nunique()} series")

    pd.DataFrame(perfis).set_index("serie")[["origem"] + COLUNAS_PERFIL].to_csv(saida / "perfis.csv")
    pd.concat(desempenhos, ignore_index=True).to_csv(saida / "desempenho.csv", index=False)
    print(f"base salva em {saida}/ ({len(perfis)} series)")


if __name__ == "__main__":
    main()
