"""Partição ajuste/teste — primitivas compartilhadas.

Módulo-folha (só depende de `numpy`) com a noção de "segmento inicial de
AJUSTE" usada tanto por `src/anomaly_methods.py` (os 19 detectores) quanto
por `src/thresholding.py` (as formas de limiarização aplicadas a posteriori
sobre a coluna `score_*`). Fica isolado aqui para que a fórmula do período
de "probation" do NAB tenha **uma única definição** e para que
`thresholding.py` continue sendo folha (`numpy`/`pandas`) — importar de
`anomaly_methods.py` arrastaria `scikit-learn`/`statsmodels` para dentro de
um módulo que só transforma escores em decisões.

O relatório do TCC-I (`relatorio_anexoII.tex`, seção "Hiperparâmetros,
limiares e análise estatística") promete "separação estrita entre ajuste e
teste, sem uso de dados futuros nem dos rótulos de teste para calibrar
limiares": modelo e limiar são estimados só em `valores[:n_ajuste]`, e
`n_ajuste` espelha `Sweeper._getProbationaryLength`
(`src/vendor/nab_sweeper.py`) — com o default `train_fraction = 0.15` esse
segmento coincide com o "probation" que `src/nab_score.py` já descarta da
pontuação.
"""

import numpy as np

LIMITE_PROBATION_NAB = 5000  # Sweeper._getProbationaryLength: floor(f*n) vs f*5000


def comprimento_ajuste(n: int, train_fraction: float = 0.15) -> int:
    """Comprimento do segmento inicial de AJUSTE (calibração de modelo e limiar).

    Espelha `Sweeper._getProbationaryLength` do NAB
    (`src/vendor/nab_sweeper.py`): ``min(floor(f * n), f * 5000)``. Com o
    default ``f = 0.15`` (o mesmo do NAB), o segmento de ajuste coincide com
    o período de "probation" que `src/nab_score.py` já descarta da
    pontuação — logo nenhum ponto usado para calibrar entra na métrica alvo.
    """
    if not 0 < train_fraction < 1:
        raise ValueError("train_fraction deve estar entre 0 e 1.")
    return int(min(np.floor(train_fraction * n), train_fraction * LIMITE_PROBATION_NAB))


def validar_segmento_ajuste(n_ajuste: int, minimo: int, para: str = "") -> None:
    """Garante que o segmento de ajuste tem pontos suficientes para calibrar."""
    if n_ajuste < minimo:
        alvo = f" para {para}" if para else ""
        raise ValueError(
            f"Série curta demais para separação ajuste/teste: segmento de ajuste "
            f"tem {n_ajuste} ponto(s), mínimo {minimo}{alvo}. Aumente a série ou "
            f"train_fraction."
        )


def decidir_por_quantil_no_ajuste(
    full_scores: np.ndarray,
    n_ajuste: int,
    contamination: float,
    valido: np.ndarray | None = None,
) -> tuple[np.ndarray, float]:
    """Decisão binária com limiar calibrado SÓ no segmento de ajuste.

    O limiar é o quantil ``1 - contamination`` dos escores do segmento de
    ajuste (opcionalmente restrito aos pontos ``valido``, para métodos de
    janela cujos primeiros ``window_size - 1`` pontos não têm escore). A
    decisão é ``score >= limiar``, com o segmento de ajuste e os pontos
    inválidos forçados a ``False`` (não são avaliados).
    """
    if not 0 < contamination < 1:
        raise ValueError("contamination deve estar entre 0 e 1.")
    treino = full_scores[:n_ajuste]
    if valido is not None:
        treino = treino[valido[:n_ajuste]]
    if treino.size == 0:
        raise ValueError(
            "Série curta demais para separação ajuste/teste: segmento de ajuste "
            "sem escores válidos."
        )
    limite = float(np.quantile(treino, 1 - contamination))
    anomalia = np.asarray(full_scores >= limite)
    anomalia[:n_ajuste] = False
    if valido is not None:
        anomalia[~valido] = False
    return anomalia, limite
