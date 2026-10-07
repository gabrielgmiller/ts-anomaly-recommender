"""NAB Score por série — a métrica alvo prioritária prometida no relatório
do TCC-I (`relatorio_anexoII.tex`, seção "Avaliação em dois níveis": "NAB
Score (métrica alvo prioritária para o meta-rótulo)... Não se usará F1
ponto a ponto como critério único").

Reusa a implementação de referência do NAB (`src/vendor/nab_sweeper.py`,
vendorizada sem modificações — ver o cabeçalho desse arquivo) em vez de
reimplementar a função sigmoide de pontuação por janela: é a mesma conta
usada no benchmark oficial citado em `lavin2015`.

Diferença importante em relação ao uso padrão do NAB: o benchmark original
normaliza o score por *corpus inteiro* (soma de todos os arquivos). Aqui a
unidade de análise é a série — cada série é uma observação do meta-aprendiz
— então a normalização (contra os detectores de referência "nulo" e
"perfeito") é feita **por série**, não por corpus. Isso é uma adaptação
deliberada, documentada aqui e a ser citada na monografia, não um desvio
não intencional do NAB original.

O score de cada método usa a **decisão binária já calculada** por
`anomaly_methods.py` (a coluna `anomalia_*`, calibrada de forma não
supervisionada via `contamination`) — não se varre o limiar usando os
rótulos verdadeiros, o que contradiria a separação ajuste/teste prometida
no relatório.
"""

import json
from pathlib import Path

import pandas as pd

from src.vendor.nab_sweeper import Sweeper

CAMINHO_PERFIS_PADRAO = Path(__file__).resolve().parent / "vendor" / "nab_profiles.json"


class _SweeperProbationFixo(Sweeper):
    """`Sweeper` com probation de comprimento absoluto (em pontos).

    O `Sweeper` original calcula o probation como
    ``min(floor(f · n), f · 5000)`` — o teto de ``f · 5000`` existe porque no
    NAB o probation é só um aquecimento de 15%. No UCR o segmento livre de
    anomalia (`fim_treino`, nome do arquivo) é usado como segmento de ajuste
    e costuma passar de 20-40% de séries com dezenas de milhares de pontos:
    com o teto, ``f = fim_treino / n`` vira ``f · 5000`` pontos de probation
    (na mediana, ~1.500 em vez de ~9.000) e as flags entre esse ponto e
    `fim_treino` contam como FP. Subclasse aqui em vez de editar o vendor
    (mantido sem modificações).
    """

    def __init__(self, n_probation: int, **kwargs):
        super().__init__(**kwargs)
        self.n_probation = int(n_probation)

    def _getProbationaryLength(self, numRows):
        return min(self.n_probation, numRows)


def _validar_janelas(timestamps: list, windows: list, nome_serie: str) -> None:
    """Janelas de 1 ponto quebram o `Sweeper`: depois da janela ele divide a
    distância por ``largura - 1`` (ZeroDivisionError). No NAB original isso
    nunca acontece (janelas têm 10% de n); falhar aqui com mensagem clara em
    vez de deixar estourar dentro do vendor."""
    for inicio, fim in windows:
        try:  # mesma busca por igualdade que o Sweeper usa (`timestamps.index`)
            i_inicio, i_fim = timestamps.index(inicio), timestamps.index(fim)
        except ValueError:
            continue  # limites fora da série: comportamento do Sweeper inalterado
        if i_fim - i_inicio + 1 < 2:
            raise ValueError(
                f"Janela ({inicio}, {fim}) de '{nome_serie}' tem menos de 2 pontos — o NAB "
                "Score não é definido (divisão por largura-1 no Sweeper). Use janelas no "
                "padrão NAB (ex.: `ucr_loader.janela_nab_ucr`)."
            )


def carregar_perfis(caminho: Path = CAMINHO_PERFIS_PADRAO) -> dict:
    with open(caminho, encoding="utf-8") as f:
        return json.load(f)


def _linha_no_limiar(sweeper: Sweeper, lista_anomalias: list, limiar: float):
    """Réplica do laço final de `Sweeper.scoreDataSet`, com um ajuste: se o
    limiar-alvo nunca for cruzado (todo ponto tem o mesmo score — ex.: um
    método que marca a série inteira), usa a última linha vista em vez de
    retornar None. Ver comentário em `calcular_nab_score._score`.
    """
    scores_por_limiar = sweeper.calcScoreByThreshold(lista_anomalias)
    anterior = None
    for linha in scores_por_limiar:
        if linha.threshold == limiar:
            return linha
        if linha.threshold < limiar:
            return anterior
        anterior = linha
    return anterior


def _scores_binarios(flags) -> list:
    return [1.0 if bool(v) else 0.0 for v in flags]


def _scores_perfeitos(timestamps: list, windows: list) -> list:
    """Detector de referência que marca (score 1.0) todo ponto dentro de
    alguma janela de anomalia e nada fora dela — o melhor caso possível
    para normalização (ver módulo `_docstring`)."""
    marcados = pd.Series(False, index=range(len(timestamps)))
    ts = pd.Series(timestamps)
    for inicio, fim in windows:
        marcados |= ts.between(inicio, fim, inclusive="both")
    return [1.0 if v else 0.0 for v in marcados]


def calcular_nab_score(
    timestamps: list,
    decisao_binaria,
    windows: list,
    nome_serie: str,
    perfil: str = "standard",
    probation_percent: float = 0.15,
    perfis: dict | None = None,
    n_probation: int | None = None,
) -> dict:
    """Calcula o NAB Score (bruto e normalizado 0-100) da decisão de UM
    método sobre UMA série, usando os detectores de referência "nulo"
    (nada detectado) e "perfeito" (janelas marcadas exatamente) para
    normalizar, como no NAB original — só que por série, não por corpus
    (ver docstring do módulo).

    @param timestamps        lista de timestamps da série (mesma ordem dos
                              demais parâmetros).
    @param decisao_binaria    coluna booleana (`anomalia_<metodo>`) já
                              calculada por `anomaly_methods.py`.
    @param windows            janelas de anomalia rotuladas, formato de
                              `data_loader.load_nab_windows` (lista de
                              tuplas (início, fim)).
    @param nome_serie         identificador da série (usado só para nomear
                              as janelas internamente no Sweeper).
    @param perfil             "standard", "reward_low_FP_rate" ou
                              "reward_low_FN_rate" (ver `nab_profiles.json`,
                              os 3 perfis oficiais do NAB).
    @param probation_percent  fração inicial da série ignorada na pontuação
                              (mesmo valor padrão do NAB, 0.15 = 15%).
    @param n_probation        se dado, comprimento absoluto (em pontos) do
                              probation, sem o teto ``f · 5000`` do NAB —
                              usado no UCR com ``n_probation = fim_treino``
                              (ver `_SweeperProbationFixo`). Ignora
                              `probation_percent`.

    @return dict com `score_bruto`, `score_nulo`, `score_perfeito` e
            `score_normalizado` (0-100; pode passar de 100 ou ser negativo
            em séries degeneradas — documentar se ocorrer).
    """
    perfis = perfis or carregar_perfis()
    if perfil not in perfis:
        raise ValueError(f"Perfil desconhecido: {perfil!r}. Opções: {sorted(perfis)}")
    cost_matrix = perfis[perfil]["CostMatrix"]

    timestamps = list(timestamps)
    n = len(timestamps)
    _validar_janelas(timestamps, list(windows), nome_serie)

    def _novo_sweeper() -> Sweeper:
        if n_probation is not None:
            return _SweeperProbationFixo(n_probation, costMatrix=cost_matrix)
        return Sweeper(probationPercent=probation_percent, costMatrix=cost_matrix)

    def _score(scores_lista: list) -> float:
        sweeper = _novo_sweeper()
        # Não usamos `sweeper.scoreDataSet` diretamente: seu laço de busca do
        # limiar não cobre o caso degenerado em que TODOS os pontos têm o
        # mesmo score (ex.: um método que marca a série inteira como
        # anômala) — nesse caso ele nunca "cruza" o limiar-alvo e retorna
        # None mesmo havendo uma resposta correta. `_linha_no_limiar`
        # replica a mesma lógica com esse caso coberto (ver teste
        # `test_falsos_positivos_generalizados_penalizam_o_score`).
        lista_anomalias = sweeper.calcSweepScore(
            timestamps, scores_lista, list(windows), nome_serie
        )
        linha = _linha_no_limiar(sweeper, lista_anomalias, limiar=0.5)
        if linha is None:
            raise RuntimeError(
                f"Sweeper não encontrou threshold correspondente para '{nome_serie}' "
                "— verifique se os timestamps das janelas existem na série."
            )
        return linha.score

    score_bruto = _score(_scores_binarios(decisao_binaria))
    score_nulo = _score([0.0] * n)
    score_perfeito = _score(_scores_perfeitos(timestamps, windows))

    denominador = score_perfeito - score_nulo
    if abs(denominador) < 1e-9:
        score_normalizado = float("nan")
    else:
        score_normalizado = 100.0 * (score_bruto - score_nulo) / denominador

    return {
        "score_bruto": score_bruto,
        "score_nulo": score_nulo,
        "score_perfeito": score_perfeito,
        "score_normalizado": score_normalizado,
    }


def avaliar_nab_score_todos_metodos(
    dataframe: pd.DataFrame,
    timestamp_column: str,
    windows: list,
    nome_serie: str,
    anomaly_columns: list[str] | None = None,
    perfil: str = "standard",
    probation_percent: float = 0.15,
) -> pd.DataFrame:
    """Aplica `calcular_nab_score` a todas as colunas `anomalia_*` de uma
    vez (uma linha por método) — pensado para ser chamado logo depois de
    `evaluation.evaluate_detections` na Etapa 1 (rodar os 18/20 métodos
    sobre as séries selecionadas), reusando as mesmas colunas.
    """
    from src.evaluation import ANOMALY_COLUMNS  # import local: evita ciclo

    metodos = anomaly_columns or [c for c in ANOMALY_COLUMNS if c in dataframe.columns]
    timestamps = dataframe[timestamp_column].tolist()

    linhas = []
    for metodo in metodos:
        resultado = calcular_nab_score(
            timestamps,
            dataframe[metodo],
            windows,
            nome_serie,
            perfil=perfil,
            probation_percent=probation_percent,
        )
        resultado["metodo"] = metodo.removeprefix("anomalia_")
        linhas.append(resultado)

    colunas = ["metodo", "score_bruto", "score_nulo", "score_perfeito", "score_normalizado"]
    return pd.DataFrame(linhas)[colunas]
