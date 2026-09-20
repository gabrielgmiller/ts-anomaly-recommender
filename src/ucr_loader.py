"""Carregamento das séries do UCR Time Series Anomaly Archive.

Formato dos arquivos (`data/ucr_anomaly_archive/series/*.txt`): uma coluna
de valores, sem cabeçalho e sem timestamp — o corte treino/teste e a janela
de anomalia vêm embutidos no NOME do arquivo, não num `combined_windows.json`
como no NAB:

    <indice>_UCR_Anomaly_<nome>_<fim_treino>_<inicio_anomalia>_<fim_anomalia>.txt

`fim_treino` é o comprimento (posição 1-based do último ponto) do prefixo
que os curadores do arquivo garantem livre de anomalia; `inicio_anomalia`/
`fim_anomalia` (também 1-based, inclusive) delimitam a única janela anômala
da série. Ver Wu & Keogh, "Current Time Series Anomaly Detection Benchmarks
are Flawed" (PDF em `data/ucr_anomaly_archive/`), que descreve o desenho do
arquivo e por que ele evita os problemas de rotulagem do NAB.

Este módulo só faz parsing e padronização — reaproveita
`src.data_loader.add_window_labels` pra marcar a janela de anomalia (uma
janela sintética `[(inicio, fim)]`, mesmo mecanismo usado pelo NAB) em vez
de duplicar essa lógica.
"""

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from src.data_loader import add_window_labels

_PADRAO_NOME = re.compile(
    r"^(?P<indice>\d+)_UCR_Anomaly_(?P<nome>.+)_(?P<fim_treino>\d+)_"
    r"(?P<inicio_anomalia>\d+)_(?P<fim_anomalia>\d+)\.txt$"
)

FREQ_SINTETICA = "ms"
EPOCA_SINTETICA = "2000-01-01"
# "ms" (1 milissegundo/ponto), não "1min": `feature_extraction.
# inferir_periodo_sazonal` assume sazonalidade diária a partir do intervalo
# mediano entre timestamps (hipótese razoável pro NAB, sem sentido aqui — a
# taxa de amostragem original do UCR não é 1/dia nem é sequer conhecida).
# Com "ms", o período inferido (86400/0.001 = 86.4 milhões) é sempre muito
# maior que qualquer série do UCR (a maior tem ~900 mil pontos), então
# `extrair_caracteristicas` pula a STL pela própria checagem que já tem
# (`n >= periodo * CICLOS_MINIMOS_PARA_STL`) — força de tendência/
# sazonalidade saem `NaN`, em vez de um número sobre uma premissa de tempo
# inventada. Frequência tão fina (em vez de "D", 1 dia/ponto) é também o
# que evita o estouro do intervalo representável por `datetime64[ns]`
# (~1677-2262) nas séries maiores: 900 mil dias a partir de uma época
# qualquer facilmente excede esse limite, 900 mil milissegundos (15 min) não.
# Não afeta nenhum dos 19 métodos de detecção (nenhum usa `timestamp`) nem
# o NAB Score (usa só a posição relativa dos timestamps, não o tempo real
# decorrido — confirmado em `src/vendor/nab_sweeper.py`).


@dataclass(frozen=True)
class MetadadosUCR:
    """Metadados extraídos do nome de um arquivo do UCR Anomaly Archive."""

    indice: str
    nome: str
    slug: str
    arquivo: Path
    fim_treino: int
    inicio_anomalia: int
    fim_anomalia: int


def parse_nome_arquivo_ucr(caminho: str | Path) -> MetadadosUCR:
    """Extrai os metadados embutidos no nome de um arquivo do UCR Archive."""
    caminho = Path(caminho)
    correspondencia = _PADRAO_NOME.match(caminho.name)
    if correspondencia is None:
        raise ValueError(
            f"Nome de arquivo fora do padrão do UCR Anomaly Archive: {caminho.name!r} "
            "(esperado '<indice>_UCR_Anomaly_<nome>_<fim_treino>_<inicio_anomalia>_"
            "<fim_anomalia>.txt')."
        )
    grupos = correspondencia.groupdict()
    return MetadadosUCR(
        indice=grupos["indice"],
        nome=grupos["nome"],
        slug=f"{grupos['indice']}_{grupos['nome']}",
        arquivo=caminho,
        fim_treino=int(grupos["fim_treino"]),
        inicio_anomalia=int(grupos["inicio_anomalia"]),
        fim_anomalia=int(grupos["fim_anomalia"]),
    )


def carregar_serie_ucr(
    caminho: str | Path,
    *,
    freq: str = FREQ_SINTETICA,
    epoca: str = EPOCA_SINTETICA,
) -> tuple[pd.DataFrame, MetadadosUCR]:
    """Carrega uma série do UCR Archive já padronizada.

    `fim_treino`/`inicio_anomalia`/`fim_anomalia` no nome do arquivo são
    1-based (posição do ponto na série, convenção do arquivo original).
    `freq`/`epoca` só existem para gerar timestamps sintéticos e reaproveitar
    `add_window_labels` (mesmo mecanismo de janela do NAB) — a série não tem
    tempo real, e a frequência escolhida não afeta nenhum cálculo.

    @return (dataframe, metadados):
      - `dataframe`: colunas `timestamp`, `value`, `anomalia_real`.
      - `metadados`: `MetadadosUCR` — `fim_treino` é o comprimento do
        segmento de ajuste garantido livre de anomalia por essa série (uso:
        `n_ajuste` nos 15 métodos de `src/anomaly_methods.py` e nas 3 formas
        de limiarização de `src/thresholding.py`, no lugar de
        `comprimento_ajuste(n, train_fraction)`).
    """
    metadados = parse_nome_arquivo_ucr(caminho)
    valores = np.loadtxt(metadados.arquivo, dtype=float)
    if valores.ndim != 1:
        raise ValueError(f"Esperava uma única coluna de valores em {caminho}.")

    n = len(valores)
    if not 0 < metadados.fim_treino <= n:
        raise ValueError(f"fim_treino ({metadados.fim_treino}) fora de [1, {n}] em {caminho}.")
    if not 1 <= metadados.inicio_anomalia <= metadados.fim_anomalia <= n:
        raise ValueError(
            f"janela de anomalia ({metadados.inicio_anomalia}, {metadados.fim_anomalia}) "
            f"fora de [1, {n}] em {caminho}."
        )

    timestamps = pd.date_range(epoca, periods=n, freq=freq)
    dataframe = pd.DataFrame({"timestamp": timestamps, "value": valores})

    inicio_janela = timestamps[metadados.inicio_anomalia - 1]
    fim_janela = timestamps[metadados.fim_anomalia - 1]
    dataframe = add_window_labels(dataframe, "timestamp", [(inicio_janela, fim_janela)])

    return dataframe, metadados
