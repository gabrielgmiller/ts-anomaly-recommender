"""Pós-processamento de decisões por ponto em ALARMES esparsos.

Os 19 métodos (`src/anomaly_methods.py`) e as 3 formas de limiarização
(`src/thresholding.py`: rígido, adaptativo, fuzzy) emitem uma decisão
binária **por ponto** (`anomalia_*`). O NAB Score, porém, foi desenhado
para detectores que emitem **alarmes esparsos**: o detector de referência
do NAB original reporta um alarme no início de um evento e fica em silêncio
por um tempo, e a pontuação pune cada ponto marcado fora da janela como um
falso positivo (≈ −0,11 no perfil "standard"). Pontuar a decisão por ponto
diretamente faz um único evento longo (dezenas/centenas de pontos marcados
consecutivos) valer dezenas/centenas de FPs — no UCR (mediana ~30 mil
pontos, 1 janela por série) isso afundava praticamente todo método abaixo
do detector "nulo".

Este módulo converte a decisão por ponto em alarmes, imitando a saída
esparsa dos detectores do NAB original, em duas regras:

1. **Dedup de eventos:** cada sequência de pontos marcados consecutivos é
   um evento → um único alarme, no primeiro ponto do evento.
2. **Período refratário:** depois de cada alarme, eventos que *começam*
   dentro dos próximos ``r`` pontos são descartados por inteiro (mesmo que
   se estendam além do refratário). ``r = round(frac_refratario · n)``.

``r`` depende só do comprimento ``n`` da série — **nenhum rótulo é usado**
(usar a largura da janela rotulada seria vazamento). Com
``frac_refratario = 0`` só a regra 1 se aplica.

Aplicado a toda coluna `anomalia_*` (3 formas, NAB e UCR) imediatamente
antes do NAB Score — ver `run_etapa1._linha_nab`.
"""

import numpy as np

FRAC_REFRATARIO_PADRAO = 0.01


def periodo_refratario(n: int, frac_refratario: float = FRAC_REFRATARIO_PADRAO) -> int:
    """Comprimento ``r`` (em pontos) do período refratário: ``round(frac · n)``."""
    if not 0 <= frac_refratario < 1:
        raise ValueError("frac_refratario deve estar em [0, 1).")
    if n < 0:
        raise ValueError("n deve ser não negativo.")
    return int(round(frac_refratario * n))


def pontos_para_alarmes(flags, frac_refratario: float = FRAC_REFRATARIO_PADRAO) -> np.ndarray:
    """Converte decisões binárias por ponto em alarmes esparsos.

    @param flags            sequência booleana (array, lista ou `pd.Series`)
                            com a decisão por ponto (`anomalia_*`).
    @param frac_refratario  fração de ``n`` usada como período refratário
                            após cada alarme (0 = só dedup de eventos).

    @return array booleano do mesmo comprimento, ``True`` só nos pontos de
            alarme (primeiro ponto de cada evento que sobreviveu ao
            refratário).
    """
    marcado = np.asarray(flags, dtype=bool).ravel()
    n = marcado.size
    r = periodo_refratario(n, frac_refratario)
    alarmes = np.zeros(n, dtype=bool)
    if n == 0:
        return alarmes

    anterior = np.concatenate(([False], marcado[:-1]))
    inicios_evento = np.flatnonzero(marcado & ~anterior)

    ultimo_alarme = None
    for i in inicios_evento:
        if ultimo_alarme is not None and i - ultimo_alarme <= r:
            continue
        alarmes[i] = True
        ultimo_alarme = i
    return alarmes
