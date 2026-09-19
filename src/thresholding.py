"""Formas de limiarização (transformação escore -> decisão binária).

O relatório do TCC-I (`relatorio_anexoII.tex`, seção "Métodos candidatos")
é explícito: "a lógica fuzzy não é um detector independente, mas um
mecanismo de decisão aplicado aos escores; assim, a limiarização será
comparada em três formas: limiar rígido, limiar estatístico/adaptativo e
limiar fuzzy". Este módulo implementa as três formas como funções que
recebem um vetor de escores contínuos (a coluna `score_<metodo>` já
calculada por `anomaly_methods.py`) e devolvem uma decisão booleana — elas
não são detectores novos, e por isso são genéricas: aplicam-se a qualquer
um dos 19 métodos, sem duplicar código por método.

Nenhuma das três formas usa os rótulos verdadeiros para calibrar o limiar
(evitaria a "separação estrita entre ajuste e teste... sem uso de dados
futuros nem dos rótulos de teste para calibrar limiares" prometida no
relatório). `limiar_adaptativo`, em particular, é estritamente causal: o
limiar em cada instante t usa apenas escores anteriores a t.

Separação ajuste/teste (Fase B.2): `limiar_rigido` e `grau_pertinencia_fuzzy`
aceitam um `n_ajuste` opcional — quando dado, o quantil/os percentis de corte
são estimados **só** em `scores[:n_ajuste]` (o segmento inicial de AJUSTE,
`src.particao_ajuste.comprimento_ajuste`), a mesma correção que a Fase A fez
em `anomaly_methods.py`. Com o default `n_ajuste=None` o comportamento é o
histórico (corte global sobre todo o vetor recebido), preservado para os
testes e chamadas que passam já a série de calibração. Um `valido` opcional
(máscara booleana) exclui do cálculo pontos sem escore real dentro do
ajuste — os `window_size - 1` primeiros pontos de `pca`/`mahalanobis`/
`autoencoder`, que `detect_*` preenche com zero.

  - `limiar_rigido`      : um único corte fixo (quantil do escore),
                           calculado uma vez sobre o segmento de ajuste (ou,
                           com `n_ajuste=None`, sobre todo o vetor) — é a
                           mesma lógica de limiarização já usada internamente
                           por cada `detect_*` via `contamination`; delega a
                           `particao_ajuste.decidir_por_quantil_no_ajuste`
                           quando `n_ajuste` é dado, de modo que o resultado
                           bate por construção com a coluna `anomalia_<m>`.
  - `limiar_adaptativo`  : corte estatístico recalculado em janela móvel
                           causal (mediana + k * MAD, robusto a outliers),
                           que se adapta a mudanças de nível/dispersão do
                           escore ao longo do tempo (ex.: deriva/concept
                           drift) — diferente do rígido, que é fixo para
                           toda a série. Já era causal por construção
                           (`shift(1)` antes do `rolling`): não usa
                           `n_ajuste`.
  - `limiar_fuzzy`       : função de pertinência trapezoidal/linear entre
                           dois percentis do escore (grau de anomalia em
                           [0, 1], sem corte abrupto) com defuzzificação por
                           um limiar de grau de pertinência.
"""

import math

import numpy as np
import pandas as pd

from src.particao_ajuste import (
    comprimento_ajuste,
    decidir_por_quantil_no_ajuste,
    validar_segmento_ajuste,
)


def _scores_para_array(scores) -> np.ndarray:
    array = np.asarray(scores, dtype=float)
    if array.ndim != 1:
        raise ValueError("scores deve ser um vetor unidimensional.")
    if array.size == 0:
        raise ValueError("scores não pode ser vazio.")
    if np.isnan(array).any():
        raise ValueError("scores contém valores ausentes (NaN).")
    return array


def limiar_rigido(
    scores,
    contaminacao: float = 0.1,
    *,
    n_ajuste: int | None = None,
    valido=None,
) -> np.ndarray:
    """Limiar rígido: quantil do escore, fixo para toda a série.

    Calibrado uma única vez e aplicado estaticamente a todos os pontos — não
    se adapta a mudanças de nível ou dispersão ao longo do tempo. Equivalente
    à limiarização já embutida em cada `detect_*` via `contamination`.

    - `n_ajuste=None` (default): o quantil de corte é o `1 - contaminacao`
      de **todo** o vetor recebido (comportamento histórico; use quando
      `scores` já é a série de calibração).
    - `n_ajuste` inteiro: delega a
      `particao_ajuste.decidir_por_quantil_no_ajuste` — o quantil vem só de
      `scores[:n_ajuste]` (segmento de ajuste), a decisão é `score >= limite`
      com o próprio segmento de ajuste e os pontos `~valido` forçados a
      `False`. É o que `_decidir_com_segmento_ajuste` faz dentro de cada
      `detect_*`, então o resultado bate com a coluna `anomalia_<metodo>`
      por construção (ver `tests/test_consistencia_limiarizacao.py`).

    @param scores        vetor de escores contínuos (`score_<metodo>`).
    @param contaminacao  fração esperada de pontos anômalos, em (0, 1) —
                          define o quantil de corte (1 - contaminacao).
    @param n_ajuste      comprimento do segmento inicial de ajuste; `None`
                          usa o vetor inteiro.
    @param valido        máscara booleana (tamanho de `scores`); pontos
                          `False` não entram no quantil de ajuste nem podem
                          ser sinalizados. Só usado quando `n_ajuste` é dado.
    @return               vetor booleano, mesmo tamanho de `scores`.
    """
    array = _scores_para_array(scores)
    if not 0 < contaminacao < 1:
        raise ValueError("contaminacao deve estar entre 0 e 1.")
    if n_ajuste is None:
        limite = np.quantile(array, 1 - contaminacao)
        return array >= limite

    mascara = None if valido is None else np.asarray(valido, dtype=bool)
    n_treino = n_ajuste if mascara is None else int(np.count_nonzero(mascara[:n_ajuste]))
    validar_segmento_ajuste(
        n_treino,
        math.ceil(1 / contaminacao),
        "calibrar o limiar rígido (quantil 1 - contaminacao)",
    )
    anomalia, _ = decidir_por_quantil_no_ajuste(array, n_ajuste, contaminacao, mascara)
    return anomalia


def limiar_adaptativo(
    scores,
    janela: int = 50,
    n_desvios: float = 3.0,
    periodos_minimos: int = 10,
) -> np.ndarray:
    """Limiar estatístico/adaptativo: mediana + k * MAD em janela móvel causal.

    Para cada instante t, o limiar é calculado só com os `janela` escores
    estritamente anteriores a t (via `shift(1)` antes do `rolling`) — nunca
    usa o próprio ponto avaliado nem pontos futuros, preservando a
    causalidade estrita prometida no relatório. Usa mediana e MAD (desvio
    absoluto mediano, escalado por 1.4826 para ser comparável a um desvio
    padrão sob normalidade) em vez de média/desvio padrão por serem mais
    robustos a anomalias já presentes na própria janela de referência.

    Pontos sem histórico suficiente (os `periodos_minimos - 1` primeiros
    pontos da série) não podem ser avaliados de forma causal e são
    marcados como não-anômalos por padrão — mesma convenção usada pelas
    janelas de `detect_pca`/`detect_mahalanobis` em `anomaly_methods.py`.

    @param scores            vetor de escores contínuos (`score_<metodo>`).
    @param janela            tamanho da janela móvel usada como referência.
    @param n_desvios         número de MADs (escalados) acima da mediana
                              móvel para considerar um ponto anômalo.
    @param periodos_minimos  quantidade mínima de escores passados exigida
                              antes de emitir uma decisão para o ponto.
    @return                   vetor booleano, mesmo tamanho de `scores`.
    """
    array = _scores_para_array(scores)
    if janela < 2:
        raise ValueError("janela deve ser pelo menos 2.")
    if n_desvios <= 0:
        raise ValueError("n_desvios deve ser positivo.")
    if periodos_minimos < 1:
        raise ValueError("periodos_minimos deve ser pelo menos 1.")

    serie = pd.Series(array).shift(1)
    mediana_movel = serie.rolling(janela, min_periods=periodos_minimos).median()
    mad_movel = serie.rolling(janela, min_periods=periodos_minimos).apply(
        lambda janela_valores: np.median(np.abs(janela_valores - np.median(janela_valores))),
        raw=True,
    )
    limite = mediana_movel + n_desvios * 1.4826 * mad_movel

    decisao = pd.Series(array) > limite
    return decisao.fillna(False).to_numpy()


def _referencia_calibracao(array, n_ajuste, valido, minimo, para):
    """Sub-vetor sobre o qual quantis/percentis de corte são estimados.

    `n_ajuste=None` -> vetor inteiro (comportamento histórico). Caso
    contrário, `array[:n_ajuste]` restrito a `valido` (quando dado) — o
    mesmo segmento de ajuste que `anomaly_methods.py` usa —, com um
    `ValueError` claro (via `validar_segmento_ajuste`) se sobrarem pontos
    de menos para o estimador fazer sentido.
    """
    if n_ajuste is None:
        return array
    referencia = array[:n_ajuste]
    if valido is not None:
        referencia = referencia[np.asarray(valido, dtype=bool)[:n_ajuste]]
    validar_segmento_ajuste(referencia.size, minimo, para)
    return referencia


def grau_pertinencia_fuzzy(
    scores,
    percentil_baixo: float = 70.0,
    percentil_alto: float = 95.0,
    *,
    n_ajuste: int | None = None,
    valido=None,
) -> np.ndarray:
    """Grau de pertinência (função trapezoidal/linear) ao conjunto "anômalo".

    Escores até `percentil_baixo` têm grau 0 (normal); escores a partir de
    `percentil_alto` têm grau 1 (anômalo); entre os dois, o grau cresce
    linearmente — a "zona de incerteza" característica da lógica fuzzy, em
    contraste com o corte abrupto dos limiares rígido/adaptativo.

    Os dois percentis de corte são estimados sobre o segmento de ajuste
    (`scores[:n_ajuste]`, opcionalmente restrito a `valido`) quando
    `n_ajuste` é dado; com `n_ajuste=None` usam todo o vetor (histórico). O
    grau é sempre devolvido para **todos** os pontos — só a calibração muda.
    Diferente de `limiar_rigido`, os pontos do próprio segmento de ajuste
    não são forçados a grau 0: eles caem no período de "probation" que o NAB
    Score já descarta da pontuação (probation = `train_fraction`, idêntico a
    `n_ajuste`), então mascará-los aqui não mudaria nenhuma métrica.

    @param n_ajuste  comprimento do segmento inicial de ajuste; `None` usa o
                      vetor inteiro.
    @param valido    máscara booleana (tamanho de `scores`); pontos `False`
                      não entram nos percentis de ajuste. Só usada com
                      `n_ajuste`.
    @return  vetor de graus de pertinência em [0, 1], mesmo tamanho de
             `scores`.
    """
    array = _scores_para_array(scores)
    if not 0 <= percentil_baixo < percentil_alto <= 100:
        raise ValueError(
            "É necessário 0 <= percentil_baixo < percentil_alto <= 100."
        )
    referencia = _referencia_calibracao(
        array,
        n_ajuste,
        valido,
        math.ceil(100 / (100 - percentil_alto)) if percentil_alto < 100 else 2,
        "calibrar o limiar fuzzy (percentis do escore)",
    )
    limite_baixo = np.percentile(referencia, percentil_baixo)
    limite_alto = np.percentile(referencia, percentil_alto)

    if limite_alto - limite_baixo < 1e-12:
        # Série degenerada (percentis baixo e alto coincidem: a maioria dos
        # escores está "empatada" nesse nível). Sem zona de transição, usa
        # corte estrito acima desse nível — pontos empatados com o nível
        # dominante (ex.: série constante) ficam com grau 0 (nada se destaca
        # do resto), e só o que estiver estritamente acima é tratado como
        # anômalo (ex.: um único pico bem alto que os percentis 70/95 não
        # capturaram por estarem ambos "presos" no valor dominante).
        return (array > limite_alto).astype(float)

    grau = (array - limite_baixo) / (limite_alto - limite_baixo)
    return np.clip(grau, 0.0, 1.0)


def limiar_fuzzy(
    scores,
    percentil_baixo: float = 70.0,
    percentil_alto: float = 95.0,
    corte_defuzzificacao: float = 0.5,
    *,
    n_ajuste: int | None = None,
    valido=None,
) -> np.ndarray:
    """Limiar fuzzy: defuzzificação por corte no grau de pertinência.

    Aplica `grau_pertinencia_fuzzy` e converte para uma decisão binária
    comparando o grau resultante a `corte_defuzzificacao` — a forma mais
    simples de defuzzificação (equivalente a um alpha-cut), suficiente para
    comparar contra os limiares rígido e adaptativo no mesmo protocolo.
    `n_ajuste`/`valido` são repassados a `grau_pertinencia_fuzzy` (calibração
    dos percentis só no segmento de ajuste).

    @param corte_defuzzificacao  grau de pertinência mínimo (em [0, 1])
                                  para considerar o ponto anômalo.
    @return                       vetor booleano, mesmo tamanho de `scores`.
    """
    if not 0 <= corte_defuzzificacao <= 1:
        raise ValueError("corte_defuzzificacao deve estar entre 0 e 1.")
    grau = grau_pertinencia_fuzzy(
        scores, percentil_baixo, percentil_alto, n_ajuste=n_ajuste, valido=valido
    )
    return grau >= corte_defuzzificacao


def comparar_formas_limiarizacao(
    scores,
    contaminacao: float = 0.1,
    janela_adaptativa: int = 50,
    n_desvios_adaptativo: float = 3.0,
    percentil_baixo_fuzzy: float = 70.0,
    percentil_alto_fuzzy: float = 95.0,
    corte_defuzzificacao: float = 0.5,
    *,
    train_fraction: float | None = None,
) -> pd.DataFrame:
    """Aplica as três formas de limiarização ao mesmo vetor de escores.

    Conveniência para comparar rígido/adaptativo/fuzzy lado a lado sobre um
    único `score_<metodo>` — usada por `aplicar_formas_limiarizacao` para
    fazer isso em lote sobre todas as colunas `score_*` de um dataframe.

    `train_fraction` (opcional): quando dado, o rígido e o fuzzy calibram só
    no segmento de ajuste (`comprimento_ajuste(n, train_fraction)`); o
    adaptativo é causal por construção e ignora o parâmetro. Sem
    `train_fraction`, as três calibram sobre o vetor inteiro (histórico).
    Este helper não recebe máscara `valido` por método (é genérico) — o
    caminho que precisa disso é `pontuar_limiarizacao.py`, que chama
    `limiar_fuzzy` direto.

    @return  dataframe com uma linha por ponto e as colunas `rigido`,
             `adaptativo`, `fuzzy` (booleanas) e `grau_fuzzy` (contínuo).
    """
    array = _scores_para_array(scores)
    n_ajuste = (
        None if train_fraction is None else comprimento_ajuste(array.size, train_fraction)
    )
    grau_fuzzy = grau_pertinencia_fuzzy(
        array, percentil_baixo_fuzzy, percentil_alto_fuzzy, n_ajuste=n_ajuste
    )
    return pd.DataFrame(
        {
            "rigido": limiar_rigido(array, contaminacao, n_ajuste=n_ajuste),
            "adaptativo": limiar_adaptativo(array, janela_adaptativa, n_desvios_adaptativo),
            "fuzzy": grau_fuzzy >= corte_defuzzificacao,
            "grau_fuzzy": grau_fuzzy,
        }
    )


def aplicar_formas_limiarizacao(
    dataframe: pd.DataFrame,
    score_columns: list[str] | None = None,
    contaminacao: float = 0.1,
    janela_adaptativa: int = 50,
    n_desvios_adaptativo: float = 3.0,
    percentil_baixo_fuzzy: float = 70.0,
    percentil_alto_fuzzy: float = 95.0,
    corte_defuzzificacao: float = 0.5,
    *,
    train_fraction: float | None = None,
) -> pd.DataFrame:
    """Aplica as três formas de limiarização a todas as colunas `score_*`.

    Para cada coluna `score_<metodo>` encontrada (ou listada em
    `score_columns`), adiciona três colunas de decisão:
    `anomalia_<metodo>_rigido`, `anomalia_<metodo>_adaptativo` e
    `anomalia_<metodo>_fuzzy`. Pensado para ser chamado depois que os 19
    métodos de `anomaly_methods.py` já rodaram sobre uma série (Etapa 1),
    para comparar as três formas de decisão prometidas no relatório sem
    reimplementar a limiarização método a método.

    @param score_columns   lista explícita de colunas `score_*` a processar;
                            por padrão, processa todas as colunas cujo nome
                            comece com `score_`.
    @param train_fraction  repassado a `comparar_formas_limiarizacao` —
                            calibra rígido/fuzzy só no segmento de ajuste.
    """
    colunas = score_columns or [c for c in dataframe.columns if c.startswith("score_")]
    if not colunas:
        raise ValueError("Nenhuma coluna 'score_*' encontrada no dataframe.")

    resultado = dataframe.copy()
    for coluna in colunas:
        metodo = coluna.removeprefix("score_")
        decisoes = comparar_formas_limiarizacao(
            resultado[coluna],
            contaminacao=contaminacao,
            janela_adaptativa=janela_adaptativa,
            n_desvios_adaptativo=n_desvios_adaptativo,
            percentil_baixo_fuzzy=percentil_baixo_fuzzy,
            percentil_alto_fuzzy=percentil_alto_fuzzy,
            corte_defuzzificacao=corte_defuzzificacao,
            train_fraction=train_fraction,
        )
        resultado[f"anomalia_{metodo}_rigido"] = decisoes["rigido"].to_numpy()
        resultado[f"anomalia_{metodo}_adaptativo"] = decisoes["adaptativo"].to_numpy()
        resultado[f"anomalia_{metodo}_fuzzy"] = decisoes["fuzzy"].to_numpy()

    return resultado
