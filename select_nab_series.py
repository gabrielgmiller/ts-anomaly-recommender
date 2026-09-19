"""Seleciona um subconjunto diverso e reprodutível de séries do NAB.

Entrega "ago/26 (1)" do cronograma do TCC-II (Tabela 2 do relatório ANEXO II):
preparação, análise e padronização do NAB.

Regra de seleção (documentada, para não ser um corte arbitrário):
1. A categoria `artificialNoAnomaly` é excluída — por definição não tem
   nenhuma janela de anomalia rotulada em `combined_windows.json`, então não
   produz um "método vencedor" e não serve de observação para o
   meta-aprendiz (serve apenas como controle de falso alarme, fora do escopo
   desta seleção).
2. Dentro de cada uma das 6 categorias restantes, as séries são ordenadas
   pelo número de observações (linhas do CSV) e são escolhidas até
   `MAX_POR_CATEGORIA` séries em posições igualmente espaçadas nessa lista
   ordenada — cobrindo série curta, mediana(s) e longa da categoria, em vez
   de pegar sempre as primeiras por ordem alfabética. Isso maximiza a
   diversidade de características (uma característica central do trabalho é
   justamente força de tendência/sazonalidade/ruído, que tende a covariar
   com o tamanho e o domínio da série).
3. Categorias com menos de `MAX_POR_CATEGORIA` séries entram inteiras.

Com `MAX_POR_CATEGORIA = 4` e 6 categorias elegíveis, o resultado tem 24
séries (dentro da faixa de 20-25 planejada em `planejamento_tcc1.md` e do
cronograma do TCC-I report).
"""

import argparse
import json
from pathlib import Path

import pandas as pd

MAX_POR_CATEGORIA = 4
CATEGORIAS_ELEGIVEIS = [
    "artificialWithAnomaly",
    "realAdExchange",
    "realAWSCloudwatch",
    "realKnownCause",
    "realTraffic",
    "realTweets",
]


def contar_linhas(csv_path: Path) -> int:
    """Conta linhas de dados (sem cabeçalho) sem carregar tudo em memória."""
    with csv_path.open(encoding="utf-8", errors="replace") as f:
        return sum(1 for _ in f) - 1


def indices_espacados(n_disponivel: int, n_desejado: int) -> list[int]:
    """Índices igualmente espaçados em uma lista ordenada de tamanho n_disponivel."""
    if n_disponivel <= n_desejado:
        return list(range(n_disponivel))
    if n_desejado == 1:
        return [n_disponivel // 2]
    passo = (n_disponivel - 1) / (n_desejado - 1)
    return sorted({round(i * passo) for i in range(n_desejado)})


def selecionar(nab_source: Path) -> pd.DataFrame:
    with (nab_source / "labels" / "combined_windows.json").open(encoding="utf-8") as f:
        janelas = json.load(f)

    linhas = []
    for categoria in CATEGORIAS_ELEGIVEIS:
        pasta = nab_source / "data" / categoria
        candidatos = []
        for csv_path in sorted(pasta.glob("*.csv")):
            chave = f"{categoria}/{csv_path.name}"
            n_janelas = len(janelas.get(chave, []))
            n_linhas = contar_linhas(csv_path)
            candidatos.append(
                {
                    "categoria": categoria,
                    "arquivo": csv_path.name,
                    "chave_rotulo": chave,
                    "n_observacoes": n_linhas,
                    "n_janelas_anomalia": n_janelas,
                }
            )
        candidatos.sort(key=lambda c: c["n_observacoes"])
        escolhidos_idx = indices_espacados(len(candidatos), MAX_POR_CATEGORIA)
        for posicao, idx in enumerate(escolhidos_idx):
            item = dict(candidatos[idx])
            item["posicao_na_categoria"] = f"{posicao + 1}/{len(escolhidos_idx)}"
            linhas.append(item)

    return pd.DataFrame(linhas)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--nab-source",
        default="../../Fontes/NAB-master",
        help="Raiz do repositório NAB-master (contém data/ e labels/).",
    )
    parser.add_argument(
        "--output",
        default="data/nab_selecao_series.csv",
        help="CSV de saída com a seleção e a justificativa (metadados).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    project_root = Path(__file__).resolve().parent
    nab_source = (project_root / args.nab_source).resolve()
    selecao = selecionar(nab_source)
    output_path = project_root / args.output
    output_path.parent.mkdir(parents=True, exist_ok=True)
    selecao.to_csv(output_path, index=False)
    print(f"{len(selecao)} séries selecionadas em {len(selecao['categoria'].unique())} categorias.")
    print(selecao.groupby("categoria").size().to_string())
    print(f"\nSalvo em: {output_path}")
