"""Extração de características estatísticas de séries temporais.

Implementa as características descritas na Metodologia do relatório
TCC-I (`relatorio_anexoII.tex`, seção "Desenho do recomendador") e no
capítulo de Metodologia do TCC-II (`04-metodologia.tex`, seção "Extração de
características (planejada)"): força de tendência e de sazonalidade via
decomposição STL, autocorrelação de defasagem 1 (ACF1), nível de ruído e
estacionariedade pelo teste ADF. Essas características compõem o vetor de
entrada (X) do meta-aprendiz — este módulo não depende da execução dos 18
detectores (o rótulo/alvo y), podendo ser produzido em paralelo.

Fórmulas de força de tendência/sazonalidade seguem Hyndman & Athanasopoulos
(2021, `tsfeatures`): dada a decomposição série = tendência + sazonal +
resíduo,
    F_T = max(0, 1 - Var(resíduo) / Var(tendência + resíduo))
    F_S = max(0, 1 - Var(resíduo) / Var(sazonal + resíduo))
ambas em [0, 1]; valores próximos de 1 indicam componente forte.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.stattools import acf, adfuller

PERIODO_MINIMO = 2
CICLOS_MINIMOS_PARA_STL = 2  # STL exige pelo menos ~2 períodos completos


@dataclass
class CaracteristicasSerie:
    n_observacoes: int
    periodo_sazonal_inferido: int | None
    forca_tendencia: float
    forca_sazonalidade: float
    ruido_desvio_padrao: float
    acf1: float
    adf_estatistica: float
    adf_pvalor: float
    estacionaria: bool
    taxa_anomalia_rotulada: float
    aviso: str | None = None

    def as_dict(self) -> dict:
        return {
            "n_observacoes": self.n_observacoes,
            "periodo_sazonal_inferido": self.periodo_sazonal_inferido,
            "forca_tendencia": self.forca_tendencia,
            "forca_sazonalidade": self.forca_sazonalidade,
            "ruido_desvio_padrao": self.ruido_desvio_padrao,
            "acf1": self.acf1,
            "adf_estatistica": self.adf_estatistica,
            "adf_pvalor": self.adf_pvalor,
            "estacionaria": self.estacionaria,
            "taxa_anomalia_rotulada": self.taxa_anomalia_rotulada,
            "aviso": self.aviso,
        }


def inferir_periodo_sazonal(timestamps: pd.Series) -> int | None:
    """Infere o período sazonal (em nº de observações) a partir do
    intervalo de amostragem mediano, assumindo sazonalidade diária —
    hipótese razoável para métricas de infraestrutura/sensores do NAB
    (a maioria das séries reais do benchmark tem padrão diário) e
    documentada como tal; séries sem padrão diário terão F_S baixo, o que é
    o comportamento esperado, não um erro.
    """
    intervalos = pd.to_datetime(timestamps).diff().dropna()
    if intervalos.empty:
        return None
    intervalo_mediano = intervalos.median()
    segundos = intervalo_mediano.total_seconds()
    if segundos <= 0:
        return None
    periodo = round(86400 / segundos)
    return periodo if periodo >= PERIODO_MINIMO else None


def _forca_componente(residuo: np.ndarray, componente: np.ndarray) -> float:
    var_residuo = np.var(residuo)
    var_total = np.var(componente + residuo)
    if var_total <= 1e-12:
        return 0.0
    return float(max(0.0, 1.0 - var_residuo / var_total))


def extrair_caracteristicas(
    dataframe: pd.DataFrame,
    value_column: str = "value",
    timestamp_column: str = "timestamp",
    label_column: str = "anomalia_real",
    adf_maxlag: int | None = None,
) -> CaracteristicasSerie:
    """Extrai o vetor de características de uma série já padronizada
    (saída de `prepare_nab_dataset.py`: colunas timestamp/value/anomalia_real).

    `adf_maxlag`: por padrão (`None`), o teste ADF busca a defasagem que
    minimiza o AIC (`autolag="AIC"`, comportamento histórico, usado pelo
    NAB) — a busca testa O(maxlag) regressões e, em séries de centenas de
    milhares de pontos (UCR Anomaly Archive), isso fica caro demais (~60s e
    ~12GB de RAM por série de 900 mil pontos, mesmo limitando a busca a 50
    defasagens). Quando `adf_maxlag` é dado, pula a busca e usa essa
    defasagem fixa (`autolag=None`) — ~75x mais rápido e ~15x mais leve
    nesse caso (0.8s / 0.8GB), ao custo de uma defasagem não
    necessariamente ótima por AIC. Para o propósito de meta-característica
    (indicar se a série é estacionária, não um teste econométrico de
    precisão), essa perda não é relevante. Só `build_features_table_ucr.py`
    passa esse parâmetro; `build_features_table.py` (NAB) mantém o default,
    então `meta_features.csv` não muda.
    """
    for coluna in (value_column, timestamp_column):
        if coluna not in dataframe.columns:
            raise ValueError(f"Coluna ausente para extração de características: {coluna}")

    valores = dataframe[value_column].to_numpy(dtype=float)
    n = len(valores)
    if n < 4:
        raise ValueError("A série precisa de ao menos 4 observações para extrair características.")

    aviso = None
    periodo = inferir_periodo_sazonal(dataframe[timestamp_column])

    forca_tendencia = float("nan")
    forca_sazonalidade = float("nan")
    ruido = float(np.std(valores))

    if periodo is not None and n >= periodo * CICLOS_MINIMOS_PARA_STL:
        try:
            resultado_stl = STL(valores, period=periodo, robust=True).fit()
            forca_tendencia = _forca_componente(resultado_stl.resid, resultado_stl.trend)
            forca_sazonalidade = _forca_componente(resultado_stl.resid, resultado_stl.seasonal)
            ruido = float(np.std(resultado_stl.resid))
        except Exception as erro:  # decomposição pode falhar em séries degeneradas
            aviso = f"STL falhou ({erro.__class__.__name__}); forças de tendência/sazonalidade não disponíveis."
    else:
        aviso = (
            f"Série curta demais para {CICLOS_MINIMOS_PARA_STL} ciclos completos "
            f"do período inferido ({periodo}); STL não aplicada."
        )

    valores_acf = acf(valores, nlags=1, fft=True)
    acf1 = float(valores_acf[1])

    adf_estatistica, adf_pvalor = float("nan"), float("nan")
    try:
        if adf_maxlag is None:
            resultado_adf = adfuller(valores, autolag="AIC")
        else:
            resultado_adf = adfuller(valores, maxlag=adf_maxlag, autolag=None)
        adf_estatistica, adf_pvalor = float(resultado_adf[0]), float(resultado_adf[1])
    except Exception as erro:
        aviso = (aviso + " " if aviso else "") + f"ADF falhou ({erro.__class__.__name__})."

    taxa_anomalia = (
        float(dataframe[label_column].astype(bool).mean())
        if label_column in dataframe.columns
        else float("nan")
    )

    return CaracteristicasSerie(
        n_observacoes=n,
        periodo_sazonal_inferido=periodo,
        forca_tendencia=forca_tendencia,
        forca_sazonalidade=forca_sazonalidade,
        ruido_desvio_padrao=ruido,
        acf1=acf1,
        adf_estatistica=adf_estatistica,
        adf_pvalor=adf_pvalor,
        estacionaria=bool(adf_pvalor < 0.05) if not np.isnan(adf_pvalor) else False,
        taxa_anomalia_rotulada=taxa_anomalia,
        aviso=aviso,
    )

# ---------------------------------------------------------------------------
# Perfil para o recomendador por similaridade (Fase D)
# ---------------------------------------------------------------------------

COLUNAS_PERFIL = [
    "log10_n",
    "acf1",
    "acf10",
    "acf1_diferencas",
    "aspereza",
    "assimetria",
    "curtose",
    "frac_atipicos_robustos",
    "razao_valores_unicos",
    "frac_moda",
    "r2_tendencia_linear",
    "mudanca_nivel",
    "entropia_espectral",
    "pico_espectral",
    "variabilidade_desvio_local",
    "adf_estatistica",
]


def _autocorrelacao(v: np.ndarray, lag: int) -> float:
    if len(v) <= lag + 1:
        return 0.0
    c = v - v.mean()
    den = float(np.dot(c, c))
    return float(np.dot(c[:-lag], c[lag:]) / den) if den > 0 else 0.0


def extrair_perfil(valores, adf_maxlag: int = 20) -> dict:
    """Perfil estatistico de UMA serie para o recomendador por similaridade.

    Diferente de `extrair_caracteristicas`: (i) nao usa rotulo nenhum (nada
    de taxa de anomalia rotulada -- uma serie nova nao tem rotulo); (ii) todas
    as medidas sao invariantes a escala/deslocamento (calculadas sobre a serie
    z-normalizada), para que series de bases diferentes (NAB, UCR, ...) sejam
    comparaveis por distancia; (iii) nao depende de timestamp nem de STL
    (rapido, ~1 s nas series de 900 mil pontos). Valores nao finitos sao
    descartados; serie constante devolve perfil "degenerado" (zeros/uns),
    sem NaN.
    """
    from scipy import signal
    from scipy import stats as st

    x = np.asarray(valores, dtype=float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 3:
        raise ValueError(f"serie curta demais para extrair perfil (n={n})")
    desvio = x.std()
    z = (x - x.mean()) / desvio if desvio > 0 else np.zeros(n)
    d = np.diff(z)

    mediana = np.median(z)
    mad = 1.4826 * np.median(np.abs(z - mediana))
    escala_robusta = mad if mad > 0 else (z.std() if z.std() > 0 else 1.0)
    _, contagens = np.unique(x, return_counts=True)

    t = np.arange(n, dtype=float)
    r = np.corrcoef(t, z)[0, 1] if desvio > 0 else 0.0

    if desvio > 0:
        _, potencia = signal.welch(z, nperseg=min(n, 1024))
        p = potencia[1:]
        total = p.sum()
        if total > 0 and len(p) > 1:
            pn = p / total
            entropia = float(-(pn[pn > 0] * np.log(pn[pn > 0])).sum() / np.log(len(pn)))
            pico = float(pn.max())
        else:
            entropia, pico = 0.0, 1.0
    else:
        entropia, pico = 0.0, 1.0

    janela = max(10, n // 100)
    desvio_local = pd.Series(z).rolling(janela, min_periods=janela).std().dropna()
    media_dl = desvio_local.mean()
    var_dl = float(desvio_local.std() / media_dl) if len(desvio_local) > 1 and media_dl > 0 else 0.0

    adf_stat = 0.0
    if desvio > 0 and n > adf_maxlag + 10:
        try:
            adf_stat = float(adfuller(z, maxlag=adf_maxlag, autolag=None)[0])
        except (ValueError, np.linalg.LinAlgError):
            adf_stat = 0.0

    perfil = {
        "log10_n": float(np.log10(n)),
        "acf1": _autocorrelacao(z, 1),
        "acf10": _autocorrelacao(z, 10),
        "acf1_diferencas": _autocorrelacao(d, 1),
        "aspereza": float(d.std()) if desvio > 0 else 0.0,
        "assimetria": float(st.skew(z)) if desvio > 0 else 0.0,
        "curtose": float(st.kurtosis(z)) if desvio > 0 else 0.0,
        "frac_atipicos_robustos": float((np.abs(z - mediana) / escala_robusta > 3).mean()),
        "razao_valores_unicos": float(len(contagens) / n),
        "frac_moda": float(contagens.max() / n),
        "r2_tendencia_linear": float(r**2) if np.isfinite(r) else 0.0,
        "mudanca_nivel": float(abs(z[n // 2 :].mean() - z[: n // 2].mean())),
        "entropia_espectral": entropia,
        "pico_espectral": pico,
        "variabilidade_desvio_local": var_dl if np.isfinite(var_dl) else 0.0,
        "adf_estatistica": adf_stat,
    }
    return {k: (v if np.isfinite(v) else 0.0) for k, v in perfil.items()}
