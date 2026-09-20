"""Métodos de detecção de anomalias em séries temporais.

Organização segundo a taxonomia de Chandola et al. (2009):
  - Estatísticos Paramétricos : detect_zscore, detect_mahalanobis, detect_gmm,
                                detect_regression, detect_pca
  - Estatísticos Não-Param.   : detect_iqr, detect_histogram, detect_kde
  - Temporais / Sequenciais   : detect_rolling_statistics, detect_cusum,
                                detect_grubbs, detect_arima
  - Baseados em Proximidade   : detect_knn_distance, detect_lof
  - Agrupamento               : detect_kmeans_distance, detect_cblof
  - Classificação             : detect_one_class_svm, detect_isolation_forest
  - Reconstrução              : detect_pca, detect_autoencoder (19º método —
                                extensão prometida em `relatorio_anexoII.tex`,
                                tabela "Métodos candidatos": "autoencoder
                                (extensão, TCC-II)", sugerida pelo orientador)

Separação ajuste/teste (`relatorio_anexoII.tex`, seção "Hiperparâmetros,
limiares e análise estatística": "separação estrita entre ajuste e teste,
sem uso de dados futuros nem dos rótulos de teste para calibrar limiares"):
todo método que aprende algo dos dados — modelo, estatística de
localização/escala ou limiar de escore — calibra **somente** sobre o
segmento inicial de AJUSTE, `valores[:n_ajuste]`, com
`n_ajuste = min(floor(train_fraction * n), train_fraction * 5000)`
(`_comprimento_ajuste`, que espelha o período de "probation" do NAB em
`src/vendor/nab_sweeper.py`). Com o default `train_fraction = 0.15`, esse
segmento coincide com o trecho que `src/nab_score.py` já ignora na
pontuação — nenhum ponto usado para calibrar entra na métrica alvo. Os
pontos de `[n_ajuste:]` são puro teste; o segmento de ajuste sai sempre
como não-anômalo na coluna `anomalia_*` (mesma convenção do warm-up de
janela de `detect_pca`/`detect_mahalanobis`), enquanto a coluna `score_*`
continua completa (necessária para `src/thresholding.py` e para inspeção).

Os 15 métodos que calibram no ajuste também aceitam `n_ajuste: int | None`
(keyword-only). Quando dado, sobrepõe `train_fraction` inteiramente — é
usado como o comprimento do segmento de ajuste diretamente, sem passar
pelo teto `min(·, train_fraction * 5000)` de `_comprimento_ajuste`. Existe
porque esse teto (herdado do "probation" do NAB Sweeper, pensado para
séries de até ~20 mil pontos) é sempre o fator limitante em séries bem
maiores — caso do UCR Time Series Anomaly Archive, cujo corte treino/teste
vem embutido no nome do arquivo (`src/ucr_loader.py`) e costuma ser bem
maior que esse teto. Com `n_ajuste=None` (default) o comportamento é
idêntico ao histórico.

Exceções documentadas: `detect_zscore`, `detect_cusum` e `detect_grubbs`
usam um corte teórico fixo (z; h = k·sigma; valor crítico de Grubbs), não
um quantil calibrado na distribuição da série sob teste — são testes
estatísticos clássicos de amostra completa por definição, não por
conveniência, e por isso não recebem a divisão ajuste/teste.
`detect_rolling_statistics` já é estritamente causal (`shift(1).rolling`).

A limiarização "rígida" (quantil de `contamination`) usada nas funções
`detect_*` abaixo é calculada sobre o segmento de ajuste. As outras duas
formas prometidas no relatório — limiar estatístico/adaptativo e limiar
*fuzzy* — são mecanismos de decisão aplicados a posteriori sobre a coluna
`score_*`, implementados em `src/thresholding.py` (não duplicados por
método).
"""

import warnings

import numpy as np
import pandas as pd
from scipy.stats import zscore, t as t_dist, gaussian_kde
from sklearn.cluster import KMeans
from sklearn.covariance import MinCovDet
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LinearRegression
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import LocalOutlierFactor, NearestNeighbors
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.svm import OneClassSVM
from statsmodels.tsa.arima.model import ARIMA

# Primitivas da partição ajuste/teste — módulo-folha (só `numpy`),
# compartilhado com `src/thresholding.py`. Reexpostas com os nomes privados
# históricos para não mexer nos ~15 call sites abaixo nem nos testes que
# importam `_comprimento_ajuste`. Ver "Separação ajuste/teste" no docstring.
from src.particao_ajuste import (
    LIMITE_PROBATION_NAB as _LIMITE_PROBATION_NAB,
    comprimento_ajuste as _comprimento_ajuste,
    decidir_por_quantil_no_ajuste as _decidir_com_segmento_ajuste,
    validar_segmento_ajuste as _validar_segmento_ajuste,
)


def _validate_value_column(dataframe: pd.DataFrame, value_column: str) -> None:
    if value_column not in dataframe.columns:
        raise ValueError(f"A coluna de valor '{value_column}' não existe.")
    if dataframe[value_column].isna().any():
        raise ValueError("A coluna de valor contém dados ausentes.")


def detect_zscore(
    dataframe: pd.DataFrame,
    value_column: str,
    threshold: float = 2.5,
) -> pd.DataFrame:
    """Detecta pontos distantes da média global por Z-Score."""
    _validate_value_column(dataframe, value_column)
    result = dataframe.copy()
    values = result[value_column].to_numpy(dtype=float)

    if np.std(values) == 0:
        scores = np.zeros(len(values))
    else:
        scores = np.abs(zscore(values, nan_policy="omit"))

    result["score_zscore"] = scores
    result["anomalia_zscore"] = result["score_zscore"] > threshold
    return result


def detect_rolling_statistics(
    dataframe: pd.DataFrame,
    value_column: str,
    window_size: int = 3,
    threshold: float = 3.0,
) -> pd.DataFrame:
    """Compara cada ponto com a média e o desvio padrão dos pontos anteriores."""
    _validate_value_column(dataframe, value_column)
    if window_size < 2:
        raise ValueError("O tamanho da janela deve ser pelo menos 2.")

    result = dataframe.copy()
    history = result[value_column].shift(1)
    rolling_mean = history.rolling(window=window_size, min_periods=2).mean()
    rolling_std = history.rolling(window=window_size, min_periods=2).std(ddof=0)
    safe_std = rolling_std.replace(0, np.nan)

    result["media_movel"] = rolling_mean
    result["limite_superior_media_movel"] = rolling_mean + threshold * rolling_std
    result["limite_inferior_media_movel"] = rolling_mean - threshold * rolling_std
    result["score_media_movel"] = (
        (result[value_column] - rolling_mean).abs() / safe_std
    ).fillna(0.0)
    result["anomalia_media_movel"] = (
        (result[value_column] > result["limite_superior_media_movel"])
        | (result[value_column] < result["limite_inferior_media_movel"])
    ).fillna(False)
    return result


def detect_knn_distance(
    dataframe: pd.DataFrame,
    value_column: str,
    k_neighbors: int = 3,
    contamination: float = 0.1,
    *,
    train_fraction: float = 0.15,
    n_ajuste: int | None = None,
) -> pd.DataFrame:
    """Usa a distância média aos k vizinhos mais próximos como score.

    Vizinhos e limiar vêm apenas do segmento de ajuste (`_comprimento_ajuste`,
    `train_fraction`): a distância de cada ponto é medida contra os pontos de
    ajuste, nunca contra pontos futuros.
    """
    _validate_value_column(dataframe, value_column)
    if not 0 < contamination < 1:
        raise ValueError("contamination deve estar entre 0 e 1.")
    if not 1 <= k_neighbors < len(dataframe):
        raise ValueError("k_neighbors deve estar entre 1 e n_amostras - 1.")

    result = dataframe.copy()
    values = result[[value_column]].to_numpy(dtype=float)
    n = len(values)
    if n_ajuste is None:
        n_ajuste = _comprimento_ajuste(n, train_fraction)
    _validar_segmento_ajuste(n_ajuste, k_neighbors + 1, "os k vizinhos (k_neighbors + 1)")

    model = NearestNeighbors(n_neighbors=k_neighbors + 1)
    model.fit(values[:n_ajuste])
    distances, _ = model.kneighbors(values)

    scores = np.empty(n)
    # Segmento de ajuste: a 1ª distância é zero (o próprio ponto) — descartada.
    scores[:n_ajuste] = distances[:n_ajuste, 1:].mean(axis=1)
    # Segmento de teste: o ponto não está no conjunto ajustado, então os k
    # primeiros já são os k vizinhos de ajuste mais próximos.
    scores[n_ajuste:] = distances[n_ajuste:, :k_neighbors].mean(axis=1)

    result["score_knn"] = scores
    result["anomalia_knn"], _ = _decidir_com_segmento_ajuste(
        scores, n_ajuste, contamination
    )
    return result


def detect_kmeans_distance(
    dataframe: pd.DataFrame,
    value_column: str,
    n_clusters: int = 1,
    contamination: float = 0.1,
    random_state: int = 42,
    *,
    train_fraction: float = 0.15,
    n_ajuste: int | None = None,
) -> pd.DataFrame:
    """Usa a distância ao centroide atribuído pelo K-Means como score.

    Centroides e limiar são calibrados apenas no segmento de ajuste
    (`_comprimento_ajuste`, `train_fraction`); os pontos de teste são
    atribuídos ao centroide mais próximo já aprendido.
    """
    _validate_value_column(dataframe, value_column)
    if not 0 < contamination < 1:
        raise ValueError("contamination deve estar entre 0 e 1.")
    if not 1 <= n_clusters <= len(dataframe):
        raise ValueError("n_clusters deve estar entre 1 e o número de amostras.")

    result = dataframe.copy()
    values = result[[value_column]].to_numpy(dtype=float)
    if n_ajuste is None:
        n_ajuste = _comprimento_ajuste(len(values), train_fraction)
    _validar_segmento_ajuste(n_ajuste, n_clusters, "n_clusters")

    model = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10)
    model.fit(values[:n_ajuste])
    clusters = model.predict(values)
    assigned_centroids = model.cluster_centers_[clusters]

    result["cluster_kmeans"] = clusters
    result["score_kmeans"] = np.linalg.norm(values - assigned_centroids, axis=1)
    result["anomalia_kmeans"], _ = _decidir_com_segmento_ajuste(
        result["score_kmeans"].to_numpy(), n_ajuste, contamination
    )
    return result


def detect_cblof(
    dataframe: pd.DataFrame,
    value_column: str,
    n_clusters: int = 8,
    alpha: float = 0.9,
    beta: float = 5.0,
    contamination: float = 0.1,
    random_state: int = 42,
    *,
    train_fraction: float = 0.15,
    n_ajuste: int | None = None,
) -> pd.DataFrame:
    """Cluster-Based Local Outlier Factor (CBLOF).

    Agrupa os dados com K-Means e separa clusters "grandes" (LC) de clusters
    "pequenos" (SC) pela heurística de He, Xu & Deng (2003): ordenando os
    clusters por tamanho decrescente, um cluster entra em LC enquanto o
    tamanho acumulado não atingir `alpha` da série, ou até a razão entre
    dois clusters consecutivos ultrapassar `beta` (o que ocorrer primeiro).

    Score = distância do ponto ao centroide do próprio cluster, se ele
    pertence a um LC; ou distância ao centroide do LC mais próximo, se
    pertence a um SC. A formulação original pondera essa distância pelo
    tamanho do cluster e usa a convenção inversa (menor valor = mais
    anômalo); aqui a ponderação foi omitida e o sinal invertido para manter
    a mesma convenção do restante do módulo (quanto maior o score, mais
    anômalo o ponto).
    Referência: He, Xu & Deng (2003); Chandola et al. (2009), Seção 4 —
    Métodos Baseados em Agrupamento (Clustering).

    Clusters, partição LC/SC e limiar são calibrados apenas no segmento de
    ajuste (`_comprimento_ajuste`, `train_fraction`); os pontos de teste são
    atribuídos aos centroides já aprendidos.
    """
    _validate_value_column(dataframe, value_column)
    if not 0 < contamination < 1:
        raise ValueError("contamination deve estar entre 0 e 1.")
    if not 2 <= n_clusters <= len(dataframe):
        raise ValueError("n_clusters deve estar entre 2 e o número de amostras.")

    result = dataframe.copy()
    values = result[[value_column]].to_numpy(dtype=float)
    n = len(values)
    if n_ajuste is None:
        n_ajuste = _comprimento_ajuste(n, train_fraction)
    _validar_segmento_ajuste(n_ajuste, n_clusters, "n_clusters")

    model = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10)
    train_clusters = model.fit_predict(values[:n_ajuste])
    centroids = model.cluster_centers_

    sizes = np.bincount(train_clusters, minlength=n_clusters)
    order = np.argsort(sizes)[::-1]
    sorted_sizes = sizes[order]

    boundary = len(order)  # por padrão, todos os clusters são "grandes" (LC)
    cumulative = 0
    for i, size in enumerate(sorted_sizes):
        cumulative += size
        if cumulative / n_ajuste >= alpha:
            boundary = i + 1
            break
        if (
            i + 1 < len(sorted_sizes)
            and sorted_sizes[i + 1] > 0
            and sorted_sizes[i] / sorted_sizes[i + 1] >= beta
        ):
            boundary = i + 1
            break

    large_cluster_ids = order[:boundary]
    large_centroids = centroids[large_cluster_ids]

    clusters = model.predict(values)
    scores = np.empty(n)
    for idx in range(n):
        cluster_id = clusters[idx]
        point = values[idx]
        if cluster_id in large_cluster_ids:
            scores[idx] = np.linalg.norm(point - centroids[cluster_id])
        else:
            scores[idx] = np.min(np.linalg.norm(large_centroids - point, axis=1))

    result["cluster_cblof"] = clusters
    result["score_cblof"] = scores
    result["anomalia_cblof"], _ = _decidir_com_segmento_ajuste(
        scores, n_ajuste, contamination
    )
    return result


# ── Estatísticos Não-Paramétricos ─────────────────────────────────────────────

def detect_iqr(
    dataframe: pd.DataFrame,
    value_column: str,
    k: float = 1.5,
    *,
    train_fraction: float = 0.15,
    n_ajuste: int | None = None,
) -> pd.DataFrame:
    """IQR / Cercas de Tukey.

    Score = distância do ponto além da cerca; zero se estiver dentro. Q1/Q3
    e, portanto, as cercas (o próprio limiar do método) são estimados apenas
    no segmento de ajuste (`_comprimento_ajuste`, `train_fraction`) e
    aplicados aos demais pontos; o segmento de ajuste não é avaliado.
    Referência Chandola: Seção 3 — Técnicas Estatísticas Não-Paramétricas.
    """
    _validate_value_column(dataframe, value_column)
    result = dataframe.copy()
    values = result[value_column].to_numpy(dtype=float)
    if n_ajuste is None:
        n_ajuste = _comprimento_ajuste(len(values), train_fraction)
    _validar_segmento_ajuste(n_ajuste, 4, "estimar Q1/Q3")

    q1, q3 = np.percentile(values[:n_ajuste], [25, 75])
    iqr = q3 - q1
    lower = q1 - k * iqr
    upper = q3 + k * iqr

    dist_above = np.maximum(values - upper, 0.0)
    dist_below = np.maximum(lower - values, 0.0)
    result["score_iqr"] = dist_above + dist_below
    result["limite_inferior_iqr"] = lower
    result["limite_superior_iqr"] = upper
    anomaly = (values < lower) | (values > upper)
    anomaly[:n_ajuste] = False
    result["anomalia_iqr"] = anomaly
    return result


def detect_histogram(
    dataframe: pd.DataFrame,
    value_column: str,
    n_bins: int = 10,
    contamination: float = 0.1,
    *,
    train_fraction: float = 0.15,
    n_ajuste: int | None = None,
) -> pd.DataFrame:
    """Densidade por histograma (HBOS simplificado).

    Score = -log(densidade do bin). Bins vazios recebem score máximo. As
    bordas e densidades dos bins, e o limiar, vêm apenas do segmento de
    ajuste (`_comprimento_ajuste`, `train_fraction`).
    Referência Chandola: Seção 3 — Estimação de Densidade Não-Paramétrica.
    """
    _validate_value_column(dataframe, value_column)
    if not 0 < contamination < 1:
        raise ValueError("contamination deve estar entre 0 e 1.")
    result = dataframe.copy()
    values = result[value_column].to_numpy(dtype=float)
    if n_ajuste is None:
        n_ajuste = _comprimento_ajuste(len(values), train_fraction)
    _validar_segmento_ajuste(n_ajuste, n_bins, "os n_bins do histograma")

    hist, edges = np.histogram(values[:n_ajuste], bins=n_bins, density=True)
    bin_idx = np.clip(np.digitize(values, edges[:-1]) - 1, 0, n_bins - 1)
    densities = hist[bin_idx]
    scores = -np.log(densities + 1e-10)

    result["score_histogram"] = scores
    result["anomalia_histogram"], _ = _decidir_com_segmento_ajuste(
        scores, n_ajuste, contamination
    )
    return result


def detect_kde(
    dataframe: pd.DataFrame,
    value_column: str,
    contamination: float = 0.1,
    bandwidth: str = "silverman",
    *,
    train_fraction: float = 0.15,
    n_ajuste: int | None = None,
) -> pd.DataFrame:
    """Estimação de Densidade por Kernel (KDE).

    Score = -log(densidade estimada). Pontos em regiões esparsas têm score
    alto. A densidade e o limiar são estimados apenas no segmento de ajuste
    (`_comprimento_ajuste`, `train_fraction`).
    Referência Chandola: Seção 3 — Estimação de Densidade Não-Paramétrica.
    """
    _validate_value_column(dataframe, value_column)
    if not 0 < contamination < 1:
        raise ValueError("contamination deve estar entre 0 e 1.")
    result = dataframe.copy()
    values = result[value_column].to_numpy(dtype=float)
    if n_ajuste is None:
        n_ajuste = _comprimento_ajuste(len(values), train_fraction)
    _validar_segmento_ajuste(n_ajuste, 4, "estimar a densidade KDE")

    kde = gaussian_kde(values[:n_ajuste], bw_method=bandwidth)
    density = kde(values)
    scores = -np.log(density + 1e-10)

    result["score_kde"] = scores
    result["anomalia_kde"], _ = _decidir_com_segmento_ajuste(
        scores, n_ajuste, contamination
    )
    return result


# ── Estatísticos Paramétricos ─────────────────────────────────────────────────

def detect_mahalanobis(
    dataframe: pd.DataFrame,
    value_column: str,
    window_size: int = 5,
    contamination: float = 0.1,
    *,
    train_fraction: float = 0.15,
    n_ajuste: int | None = None,
) -> pd.DataFrame:
    """Distância de Mahalanobis com janela de atraso (lag window).

    Cria vetores de características [x_t, x_{t-1}, ..., x_{t-w+1}] e mede a
    distância robusta de cada janela à distribuição aprendida. A distribuição
    de referência (MinCovDet) e o limiar são estimados apenas sobre as
    janelas do segmento de ajuste (`_comprimento_ajuste`, `train_fraction`);
    a representação de janela já era causal.
    Referência Chandola: Seção 3 — Modelos Paramétricos (Gaussiano Multivariado).
    """
    _validate_value_column(dataframe, value_column)
    if not 0 < contamination < 1:
        raise ValueError("contamination deve estar entre 0 e 1.")
    result = dataframe.copy()
    values = result[value_column].to_numpy(dtype=float)
    n = len(values)

    if window_size < 2:
        raise ValueError("window_size deve ser pelo menos 2.")
    if n < window_size + 1:
        raise ValueError("Série muito curta para o window_size fornecido.")

    if n_ajuste is None:
        n_ajuste = _comprimento_ajuste(n, train_fraction)
    _validar_segmento_ajuste(n_ajuste, window_size, "pelo menos uma janela de ajuste")
    # Nº de janelas cujo índice-alvo (window_size - 1 + j) cai no ajuste.
    n_treino_win = n_ajuste - (window_size - 1)
    if n_treino_win < 2:
        raise ValueError(
            "Série curta demais para separação ajuste/teste: janelas de ajuste "
            "insuficientes para Mahalanobis."
        )

    # Matriz de janelas deslizantes
    X = np.array([values[i : n - window_size + i + 1] for i in range(window_size)]).T
    X_treino = X[:n_treino_win]

    try:
        with warnings.catch_warnings():
            # MinCovDet emite RuntimeWarning ("determinant increased",
            # "covariance not full rank") em janelas quase colineares; o
            # resultado ainda é utilizável e há fallback abaixo se falhar.
            warnings.simplefilter("ignore")
            mcd = MinCovDet(random_state=42, support_fraction=0.75)
            mcd.fit(X_treino)
            scores_win = mcd.mahalanobis(X)
    except Exception:
        mu = X_treino.mean(axis=0)
        cov = np.cov(X_treino.T) + np.eye(window_size) * 1e-8
        cov_inv = np.linalg.pinv(cov)
        diff = X - mu
        scores_win = np.einsum("ij,jk,ik->i", diff, cov_inv, diff)

    full_scores = np.zeros(n)
    full_scores[window_size - 1 :] = scores_win

    result["score_mahalanobis"] = full_scores
    valido = np.zeros(n, dtype=bool)
    valido[window_size - 1 :] = True
    result["anomalia_mahalanobis"], _ = _decidir_com_segmento_ajuste(
        full_scores, n_ajuste, contamination, valido=valido
    )
    return result


def detect_gmm(
    dataframe: pd.DataFrame,
    value_column: str,
    n_components: int = 2,
    contamination: float = 0.1,
    random_state: int = 42,
    *,
    train_fraction: float = 0.15,
    n_ajuste: int | None = None,
) -> pd.DataFrame:
    """Mistura de Gaussianas (GMM) — log-verossimilhança negativa como score.

    Pontos em regiões de baixa verossimilhança sob o modelo aprendido são
    anômalos. A mistura e o limiar são estimados apenas no segmento de ajuste
    (`_comprimento_ajuste`, `train_fraction`).
    Referência Chandola: Seção 3 — Modelos de Mistura Paramétrica.
    """
    _validate_value_column(dataframe, value_column)
    if not 0 < contamination < 1:
        raise ValueError("contamination deve estar entre 0 e 1.")
    result = dataframe.copy()
    values = result[value_column].to_numpy(dtype=float).reshape(-1, 1)
    if n_ajuste is None:
        n_ajuste = _comprimento_ajuste(len(values), train_fraction)
    _validar_segmento_ajuste(n_ajuste, n_components, "os n_components do GMM")

    gmm = GaussianMixture(n_components=n_components, random_state=random_state)
    gmm.fit(values[:n_ajuste])
    scores = -gmm.score_samples(values)

    result["score_gmm"] = scores
    result["anomalia_gmm"], _ = _decidir_com_segmento_ajuste(
        scores, n_ajuste, contamination
    )
    return result


def detect_regression(
    dataframe: pd.DataFrame,
    value_column: str,
    degree: int = 1,
    contamination: float = 0.1,
    *,
    train_fraction: float = 0.15,
    n_ajuste: int | None = None,
) -> pd.DataFrame:
    """Modelo de regressão polinomial — resíduo como score.

    Ajusta uma tendência polinomial à série e marca como anômalos os pontos
    com resíduo elevado. A tendência é ajustada apenas sobre o segmento de
    ajuste (`_comprimento_ajuste`, `train_fraction`) e extrapolada para o
    restante; o limiar do resíduo também vem só do segmento de ajuste.
    Referência Chandola: Seção 3 — Modelos de Regressão.
    """
    _validate_value_column(dataframe, value_column)
    if not 0 < contamination < 1:
        raise ValueError("contamination deve estar entre 0 e 1.")
    result = dataframe.copy()
    values = result[value_column].to_numpy(dtype=float)
    n = len(values)
    if n_ajuste is None:
        n_ajuste = _comprimento_ajuste(n, train_fraction)
    _validar_segmento_ajuste(n_ajuste, degree + 1, "ajustar o polinômio")

    X = np.arange(n).reshape(-1, 1)
    poly = PolynomialFeatures(degree=degree, include_bias=True)
    X_poly = poly.fit_transform(X)

    model = LinearRegression()
    model.fit(X_poly[:n_ajuste], values[:n_ajuste])
    predicted = model.predict(X_poly)
    residuals = np.abs(values - predicted)

    result["predicao_regressao"] = predicted
    result["score_regressao"] = residuals
    result["anomalia_regressao"], _ = _decidir_com_segmento_ajuste(
        residuals, n_ajuste, contamination
    )
    return result


def detect_pca(
    dataframe: pd.DataFrame,
    value_column: str,
    window_size: int = 5,
    n_components: int | None = None,
    contamination: float = 0.1,
    random_state: int = 42,
    *,
    train_fraction: float = 0.15,
    n_ajuste: int | None = None,
) -> pd.DataFrame:
    """PCA — erro de reconstrução com janela de atraso (lag window).

    Constrói vetores de características [x_t, x_{t-1}, ..., x_{t-w+1}] (a
    mesma estratégia de janela deslizante de detect_mahalanobis) e projeta
    cada janela nos `n_components` componentes principais aprendidos sobre
    o segmento de ajuste. O score é o erro de reconstrução (norma euclidiana entre
    a janela original e sua reconstrução a partir dos componentes
    retidos): janelas que os componentes principais não conseguem
    representar bem são marcadas como anômalas. Os componentes principais e o
    limiar são aprendidos apenas sobre as janelas do segmento de ajuste
    (`_comprimento_ajuste`, `train_fraction`); a representação de janela já
    era causal.
    Referência Chandola: Seção 3 — Modelos Paramétricos / Redução de
    Dimensionalidade.
    """
    _validate_value_column(dataframe, value_column)
    if not 0 < contamination < 1:
        raise ValueError("contamination deve estar entre 0 e 1.")

    result = dataframe.copy()
    values = result[value_column].to_numpy(dtype=float)
    n = len(values)

    if window_size < 2:
        raise ValueError("window_size deve ser pelo menos 2.")
    if n < window_size + 1:
        raise ValueError("Série muito curta para o window_size fornecido.")

    n_components = n_components if n_components is not None else max(1, window_size // 2)
    if not 1 <= n_components < window_size:
        raise ValueError("n_components deve estar entre 1 e window_size - 1.")

    if n_ajuste is None:
        n_ajuste = _comprimento_ajuste(n, train_fraction)
    _validar_segmento_ajuste(n_ajuste, window_size, "pelo menos uma janela de ajuste")
    n_treino_win = n_ajuste - (window_size - 1)
    if n_treino_win <= n_components:
        raise ValueError(
            "Série curta demais para separação ajuste/teste: janelas de ajuste "
            "insuficientes para n_components."
        )

    X = np.array([values[i : n - window_size + i + 1] for i in range(window_size)]).T

    pca = PCA(n_components=n_components, random_state=random_state)
    pca.fit(X[:n_treino_win])
    projected = pca.transform(X)
    reconstructed = pca.inverse_transform(projected)
    scores_win = np.linalg.norm(X - reconstructed, axis=1)

    full_scores = np.zeros(n)
    full_scores[window_size - 1 :] = scores_win

    result["score_pca"] = full_scores
    valido = np.zeros(n, dtype=bool)
    valido[window_size - 1 :] = True
    result["anomalia_pca"], _ = _decidir_com_segmento_ajuste(
        full_scores, n_ajuste, contamination, valido=valido
    )
    return result


def detect_autoencoder(
    dataframe: pd.DataFrame,
    value_column: str,
    window_size: int = 5,
    bottleneck_size: int | None = None,
    contamination: float = 0.1,
    max_iter: int = 500,
    random_state: int = 42,
    *,
    train_fraction: float = 0.15,
    n_ajuste: int | None = None,
) -> pd.DataFrame:
    """Autoencoder raso — erro de reconstrução com janela de atraso (lag window).

    19º método candidato, extensão da família de erro de reconstrução (junto
    de detect_pca), incluída a pedido do orientador e prometida no relatório
    do TCC-I (`relatorio_anexoII.tex`, tabela "Métodos candidatos":
    "PCA (erro de reconstrução); autoencoder (extensão, TCC-II)").

    Usa exatamente a mesma representação de janela de atraso de detect_pca
    ([x_t, x_{t-1}, ..., x_{t-w+1}]), mas troca a projeção linear (PCA) por
    um autoencoder raso não linear: um `MLPRegressor` com uma única camada
    oculta (o "gargalo"/bottleneck) treinado para reconstruir a própria
    janela de entrada (X -> X). O score é o erro quadrático médio de
    reconstrução por janela (nas variáveis padronizadas); janelas que o
    gargalo não consegue representar bem são marcadas como anômalas. O
    scaler, o autoencoder e o limiar são ajustados apenas sobre as janelas
    do segmento de ajuste (`_comprimento_ajuste`, `train_fraction`).

    Deliberadamente não usa um framework de *deep learning* (Keras/PyTorch):
    o escopo do TCC exclui "deep learning pesado" — um único MLPRegressor
    raso já implementa o conceito de autoencoder com gargalo (Rumelhart et
    al., 1986) sem essa dependência pesada.
    Referência Chandola: Seção 3 — Modelos Paramétricos / Redução de
    Dimensionalidade (mesma família de detect_pca).
    """
    _validate_value_column(dataframe, value_column)
    if not 0 < contamination < 1:
        raise ValueError("contamination deve estar entre 0 e 1.")

    result = dataframe.copy()
    values = result[value_column].to_numpy(dtype=float)
    n = len(values)

    if window_size < 2:
        raise ValueError("window_size deve ser pelo menos 2.")
    if n < window_size + 1:
        raise ValueError("Série muito curta para o window_size fornecido.")

    bottleneck_size = (
        bottleneck_size if bottleneck_size is not None else max(1, window_size // 2)
    )
    if not 1 <= bottleneck_size < window_size:
        raise ValueError("bottleneck_size deve estar entre 1 e window_size - 1.")

    if n_ajuste is None:
        n_ajuste = _comprimento_ajuste(n, train_fraction)
    _validar_segmento_ajuste(n_ajuste, window_size, "pelo menos uma janela de ajuste")
    n_treino_win = n_ajuste - (window_size - 1)
    if n_treino_win < 2:
        raise ValueError(
            "Série curta demais para separação ajuste/teste: janelas de ajuste "
            "insuficientes para o autoencoder."
        )

    X = np.array([values[i : n - window_size + i + 1] for i in range(window_size)]).T
    X_treino = X[:n_treino_win]

    # Padronização: o MLP é sensível à escala das entradas (diferente do
    # PCA, que já opera bem sobre a covariância bruta).
    scaler = StandardScaler()
    scaler.fit(X_treino)
    X_scaled = scaler.transform(X)

    autoencoder = MLPRegressor(
        hidden_layer_sizes=(bottleneck_size,),
        activation="tanh",
        solver="adam",
        max_iter=max_iter,
        random_state=random_state,
    )
    with warnings.catch_warnings():
        # MLPRegressor emite ConvergenceWarning em séries curtas/pouco
        # informativas; o score de reconstrução continua válido mesmo sem
        # convergência total, então apenas suprimimos o aviso (mesmo padrão
        # já usado em detect_arima).
        warnings.simplefilter("ignore")
        autoencoder.fit(X_scaled[:n_treino_win], X_scaled[:n_treino_win])
    reconstructed_scaled = autoencoder.predict(X_scaled)
    scores_win = np.mean((X_scaled - reconstructed_scaled) ** 2, axis=1)

    full_scores = np.zeros(n)
    full_scores[window_size - 1 :] = scores_win

    result["score_autoencoder"] = full_scores
    valido = np.zeros(n, dtype=bool)
    valido[window_size - 1 :] = True
    result["anomalia_autoencoder"], _ = _decidir_com_segmento_ajuste(
        full_scores, n_ajuste, contamination, valido=valido
    )
    return result


# ── Temporais / Sequenciais ───────────────────────────────────────────────────

def detect_cusum(
    dataframe: pd.DataFrame,
    value_column: str,
    drift: float = 0.5,
    threshold: float = 4.0,
) -> pd.DataFrame:
    """CUSUM bidirecional (Cumulative Sum Control Chart).

    Detecta desvios persistentes acima ou abaixo da média histórica.
    k = drift * sigma é a folga; h = threshold * sigma é o intervalo de decisão.
    Referência Chandola: Seção 5 — Métodos para Séries Temporais (CUSUM).
    """
    _validate_value_column(dataframe, value_column)
    result = dataframe.copy()
    values = result[value_column].to_numpy(dtype=float)
    n = len(values)

    mu = np.mean(values)
    sigma = np.std(values, ddof=1) if np.std(values, ddof=1) > 0 else 1.0
    k = drift * sigma
    h = threshold * sigma

    s_pos = np.zeros(n)
    s_neg = np.zeros(n)
    for i in range(1, n):
        s_pos[i] = max(0.0, s_pos[i - 1] + (values[i] - mu) - k)
        s_neg[i] = max(0.0, s_neg[i - 1] - (values[i] - mu) - k)

    scores = np.maximum(s_pos, s_neg)
    result["score_cusum_pos"] = s_pos
    result["score_cusum_neg"] = s_neg
    result["score_cusum"] = scores
    result["anomalia_cusum"] = scores > h
    return result


def detect_grubbs(
    dataframe: pd.DataFrame,
    value_column: str,
    alpha: float = 0.05,
) -> pd.DataFrame:
    """Teste de Grubbs — score G_i para cada ponto.

    G_i = |x_i - x̄| / s. O valor crítico G_crit usa a distribuição t com
    correção de Bonferroni para múltiplas comparações.
    Referência Chandola: Seção 3 — Testes Estatísticos (Grubbs/ESD).
    """
    _validate_value_column(dataframe, value_column)
    result = dataframe.copy()
    values = result[value_column].to_numpy(dtype=float)
    n = len(values)

    mu = np.mean(values)
    sigma = np.std(values, ddof=1) if np.std(values, ddof=1) > 0 else 1.0
    scores = np.abs(values - mu) / sigma

    # Valor crítico com correção de Bonferroni
    if n > 2:
        t_crit = t_dist.ppf(1 - alpha / (2 * n), df=n - 2)
        g_crit = ((n - 1) / np.sqrt(n)) * np.sqrt(t_crit**2 / (n - 2 + t_crit**2))
    else:
        g_crit = np.inf

    result["score_grubbs"] = scores
    result["limiar_grubbs"] = g_crit
    result["anomalia_grubbs"] = scores > g_crit
    return result


def detect_arima(
    dataframe: pd.DataFrame,
    value_column: str,
    orders: list[tuple[int, int, int]] | None = None,
    contamination: float = 0.1,
    *,
    train_fraction: float = 0.15,
    n_ajuste: int | None = None,
) -> pd.DataFrame:
    """ARIMA — resíduo do ajuste one-step-ahead como score de anomalia.

    Ajusta um pequeno grid determinístico de ordens (p, d, q) — em vez de
    busca automática (ex.: auto_arima) — e seleciona o modelo de menor AIC
    entre os que convergem. Os parâmetros são estimados **apenas** sobre o
    segmento de ajuste (`_comprimento_ajuste`, `train_fraction`); em seguida
    os parâmetros fixos são aplicados à série inteira
    (`ARIMAResults.apply(..., refit=False)`), de modo que os resíduos
    one-step-ahead do segmento de teste usam só passado + parâmetros de
    ajuste. O score é o resíduo absoluto; o limiar vem só do segmento de
    ajuste.
    Referência: Brockwell & Davis, Introduction to Time Series and
    Forecasting; Chandola et al. (2009), Seção 5 — Modelos Preditivos para
    Séries Temporais.
    """
    _validate_value_column(dataframe, value_column)
    if not 0 < contamination < 1:
        raise ValueError("contamination deve estar entre 0 e 1.")

    result = dataframe.copy()
    values = result[value_column].to_numpy(dtype=float)
    n = len(values)

    if n < 10:
        raise ValueError(
            "Série muito curta para ajustar um modelo ARIMA (mínimo 10 pontos)."
        )

    if n_ajuste is None:
        n_ajuste = _comprimento_ajuste(n, train_fraction)
    _validar_segmento_ajuste(n_ajuste, 10, "ajustar o modelo ARIMA")

    candidate_orders = orders or [
        (1, 0, 0),
        (0, 1, 1),
        (1, 1, 0),
        (1, 1, 1),
        (2, 1, 1),
        (0, 0, 1),
    ]

    best_fit = None
    best_aic = np.inf
    best_order = None
    for order in candidate_orders:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                fit = ARIMA(values[:n_ajuste], order=order).fit()
        except Exception:
            continue
        if fit.aic < best_aic:
            best_aic = fit.aic
            best_fit = fit
            best_order = order

    if best_fit is None:
        raise RuntimeError(
            "Nenhuma ordem ARIMA do grid convergiu para esta série; "
            "considere fornecer `orders` customizado ou trocar por "
            "Holt-Winters (contingência prevista no planejamento)."
        )

    # Parâmetros fixos (refit=False) aplicados à série inteira: as previsões
    # one-step-ahead do trecho de teste usam apenas o passado.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        full_res = best_fit.apply(values, refit=False)

    fitted = np.asarray(full_res.fittedvalues, dtype=float)
    # Séries diferenciadas (d > 0) têm menos valores ajustados no início.
    n_missing = n - len(fitted)
    residuals = np.full(n, np.nan)
    residuals[n_missing:] = np.abs(values[n_missing:] - fitted)
    valid = ~np.isnan(residuals)
    scores = np.nan_to_num(residuals, nan=0.0)

    result["score_arima"] = scores
    result["ordem_arima"] = str(best_order)
    result["anomalia_arima"], _ = _decidir_com_segmento_ajuste(
        scores, n_ajuste, contamination, valido=valid
    )
    return result


# ── Baseados em Proximidade ───────────────────────────────────────────────────

def detect_lof(
    dataframe: pd.DataFrame,
    value_column: str,
    n_neighbors: int = 5,
    contamination: float = 0.1,
    *,
    train_fraction: float = 0.15,
    n_ajuste: int | None = None,
) -> pd.DataFrame:
    """Local Outlier Factor (LOF), em modo *novelty*.

    Compara a densidade local de cada ponto com a de seus vizinhos. LOF > 1
    indica que o ponto está em região menos densa que seus vizinhos. O
    conjunto de referência (vizinhos) e o limiar vêm apenas do segmento de
    ajuste (`_comprimento_ajuste`, `train_fraction`): usa
    `LocalOutlierFactor(novelty=True)`, `fit` no ajuste e `score_samples`
    para pontuar os demais pontos — a decisão passa a ser o quantil de
    `contamination` sobre os escores de ajuste (antes usava o `fit_predict`
    in-sample do próprio LOF).
    Referência Chandola: Seção 4 — Métodos Baseados em Proximidade (LOF).
    """
    _validate_value_column(dataframe, value_column)
    if not 0 < contamination < 1:
        raise ValueError("contamination deve estar entre 0 e 1.")

    result = dataframe.copy()
    values = result[[value_column]].to_numpy(dtype=float)
    if n_ajuste is None:
        n_ajuste = _comprimento_ajuste(len(values), train_fraction)
    k = min(n_neighbors, max(1, n_ajuste - 1))
    _validar_segmento_ajuste(n_ajuste, k + 1, "os n_neighbors do LOF")

    lof = LocalOutlierFactor(n_neighbors=k, novelty=True)
    lof.fit(values[:n_ajuste])
    scores = -lof.score_samples(values)  # maior = mais anômalo

    result["score_lof"] = scores
    result["anomalia_lof"], _ = _decidir_com_segmento_ajuste(
        scores, n_ajuste, contamination
    )
    return result


# ── Classificação ─────────────────────────────────────────────────────────────

def detect_one_class_svm(
    dataframe: pd.DataFrame,
    value_column: str,
    contamination: float = 0.1,
    kernel: str = "rbf",
    *,
    train_fraction: float = 0.15,
    n_ajuste: int | None = None,
    svm_max_treino: int | None = None,
) -> pd.DataFrame:
    """One-Class SVM (SVDD).

    Aprende uma fronteira de decisão em torno dos dados normais; pontos fora
    da fronteira são marcados como anômalos. A fronteira e o limiar vêm
    apenas do segmento de ajuste (`_comprimento_ajuste`, `train_fraction`); a
    decisão passa a ser o quantil de `contamination` sobre os escores de
    ajuste (antes usava o `svm.predict` in-sample).
    Referência Chandola: Seção 6 — Métodos Baseados em Classificação (SVDD).

    `svm_max_treino`: o solver SMO do libsvm (`sklearn.svm.OneClassSVM`,
    kernel RBF) escala muito pior que quadrático com o tamanho do treino em
    dados reais (medido: 128 mil pontos ~48s; uma série do UCR Anomaly
    Archive com ~190 mil pontos de ajuste levou mais de 12h) — inviável em
    séries com segmento de ajuste muito maior que o teto histórico do NAB
    (~750 pontos, onde isso nunca foi um problema). Quando dado e menor que
    `n_ajuste`, a SVM treina numa subamostra de `svm_max_treino` pontos
    igualmente espaçados dentro do segmento de ajuste (preserva cobertura
    temporal, sem viés de posição) em vez do segmento inteiro; a pontuação
    (`score_samples`) e a decisão por quantil continuam sobre o segmento de
    ajuste completo — só o `fit` é subamostrado. `None` (default) preserva o
    comportamento histórico (usado pelo NAB, onde nunca é o fator limitante).
    """
    _validate_value_column(dataframe, value_column)
    if not 0 < contamination < 1:
        raise ValueError("contamination deve estar entre 0 e 1.")
    result = dataframe.copy()
    values = result[[value_column]].to_numpy(dtype=float)
    if n_ajuste is None:
        n_ajuste = _comprimento_ajuste(len(values), train_fraction)
    _validar_segmento_ajuste(n_ajuste, 4, "ajustar a One-Class SVM")

    if svm_max_treino is not None and n_ajuste > svm_max_treino:
        indices_treino = np.linspace(0, n_ajuste - 1, svm_max_treino).astype(int)
        treino = values[indices_treino]
    else:
        treino = values[:n_ajuste]

    svm = OneClassSVM(nu=contamination, kernel=kernel, gamma="scale")
    svm.fit(treino)
    scores = -svm.score_samples(values)  # maior = mais anômalo

    result["score_svm"] = scores
    result["anomalia_svm"], _ = _decidir_com_segmento_ajuste(
        scores, n_ajuste, contamination
    )
    return result


def detect_isolation_forest(
    dataframe: pd.DataFrame,
    value_column: str,
    contamination: float = 0.1,
    n_estimators: int = 100,
    random_state: int = 42,
    *,
    train_fraction: float = 0.15,
    n_ajuste: int | None = None,
) -> pd.DataFrame:
    """Isolation Forest.

    Isola pontos anômalos construindo árvores de decisão aleatórias:
    anomalias precisam de menos partições para ser isoladas. A floresta e o
    limiar vêm apenas do segmento de ajuste (`_comprimento_ajuste`,
    `train_fraction`); a decisão passa a ser o quantil de `contamination`
    sobre os escores de ajuste (antes usava o `iso.predict` in-sample).
    Referência: Liu et al. (2008) — paper incluído nas fontes do TCC.
    """
    _validate_value_column(dataframe, value_column)
    if not 0 < contamination < 1:
        raise ValueError("contamination deve estar entre 0 e 1.")
    result = dataframe.copy()
    values = result[[value_column]].to_numpy(dtype=float)
    if n_ajuste is None:
        n_ajuste = _comprimento_ajuste(len(values), train_fraction)
    _validar_segmento_ajuste(n_ajuste, 4, "ajustar a Isolation Forest")

    iso = IsolationForest(
        n_estimators=n_estimators,
        contamination=contamination,
        random_state=random_state,
    )
    iso.fit(values[:n_ajuste])
    scores = -iso.score_samples(values)  # maior = mais anômalo

    result["score_isolation_forest"] = scores
    result["anomalia_isolation_forest"], _ = _decidir_com_segmento_ajuste(
        scores, n_ajuste, contamination
    )
    return result

