import numpy as np
import pandas as pd
import pytest

from src.thresholding import (
    aplicar_formas_limiarizacao,
    comparar_formas_limiarizacao,
    grau_pertinencia_fuzzy,
    limiar_adaptativo,
    limiar_fuzzy,
    limiar_rigido,
)


# ── limiar_rigido ────────────────────────────────────────────────────────────


def test_limiar_rigido_marca_apenas_os_escores_mais_altos():
    scores = [1, 1, 1, 1, 1, 1, 1, 1, 1, 10]  # 1 escore alto entre 10 (10%)
    decisao = limiar_rigido(scores, contaminacao=0.1)
    assert decisao.tolist() == [False] * 9 + [True]


@pytest.mark.parametrize("contaminacao", [0, 1, -0.1])
def test_limiar_rigido_rejeita_contaminacao_invalida(contaminacao):
    with pytest.raises(ValueError, match="contaminacao"):
        limiar_rigido([1, 2, 3], contaminacao=contaminacao)


def test_limiar_rigido_com_n_ajuste_calibra_so_no_segmento_inicial():
    # Corte vem do quantil 0.9 dos primeiros 100 pontos (todos ~1.0); os
    # picos plantados depois disso são sinalizados, mas o próprio segmento
    # de ajuste nunca é (mesma convenção de anomaly_methods).
    rng = np.random.default_rng(0)
    scores = np.r_[1.0 + 0.01 * rng.standard_normal(100), np.full(50, 9.0)]
    decisao = limiar_rigido(scores, contaminacao=0.1, n_ajuste=100)
    assert not decisao[:100].any()
    assert decisao[100:].all()


def test_limiar_rigido_segmento_de_ajuste_curto_demais_gera_erro_claro():
    # ceil(1 / 0.01) = 100 pontos mínimos para o quantil 0.99 separar algo.
    with pytest.raises(ValueError, match="segmento de ajuste"):
        limiar_rigido(np.ones(200), contaminacao=0.01, n_ajuste=50)


def test_limiar_rigido_n_ajuste_none_mantem_comportamento_global():
    scores = [1, 1, 1, 1, 1, 1, 1, 1, 1, 10]
    assert limiar_rigido(scores, contaminacao=0.1).tolist() == (
        limiar_rigido(scores, contaminacao=0.1, n_ajuste=None).tolist()
    )


def test_limiar_rigido_e_estatico_ao_longo_da_serie():
    # Mesmo com dois "regimes" de escala diferentes, o corte é único e fixo
    # (diferente do adaptativo) — aqui isso faz com que os pontos altos do
    # primeiro regime também sejam sinalizados, mesmo sendo "normais" nele.
    regime_baixo = [1.0] * 20
    regime_alto = [10.0] * 20
    scores = regime_baixo + regime_alto
    decisao = limiar_rigido(scores, contaminacao=0.5)
    assert not decisao[:20].any()
    assert decisao[20:].all()


# ── limiar_adaptativo ────────────────────────────────────────────────────────


def test_limiar_adaptativo_nao_usa_pontos_futuros():
    # Um pico isolado no início não deve influenciar o limiar de pontos
    # muito depois dele se a janela for pequena (garantindo causalidade).
    scores = [100.0] + [1.0] * 60
    decisao = limiar_adaptativo(scores, janela=5, n_desvios=3.0, periodos_minimos=5)
    # O próprio pico não pode ser avaliado (sem histórico) -> não sinalizado.
    assert not decisao[0]
    # Pontos bem depois do pico, já fora da janela de 5, não são afetados.
    assert not decisao[10:].any()


def test_limiar_adaptativo_se_readapta_apos_mudanca_de_patamar():
    # Muda de patamar (1.0 -> 5.0) no índice 30; o limiar, sendo causal e
    # local, "esquece" o patamar antigo depois de uma janela cheia de
    # histórico do novo patamar — diferente do rígido, que usaria um único
    # corte calibrado sobre a série inteira.
    scores = [1.0] * 30 + [5.0] * 29 + [5.5]
    decisao = limiar_adaptativo(scores, janela=10, n_desvios=1.0, periodos_minimos=5)
    # Bem depois da mudança (janela causal já toda dentro do novo patamar),
    # o novo nível constante (5.0) não é mais sinalizado como anômalo.
    assert not decisao[45]
    # Já o pequeno desvio local (5.5) em relação ao patamar recém-adaptado
    # continua sendo detectado (último ponto da série, índice 59).
    assert decisao[59]


def test_limiar_adaptativo_rejeita_janela_invalida():
    with pytest.raises(ValueError, match="janela"):
        limiar_adaptativo([1, 2, 3], janela=1)


def test_limiar_adaptativo_marca_pontos_de_aquecimento_como_falso():
    scores = list(range(10))
    decisao = limiar_adaptativo(scores, janela=5, periodos_minimos=5)
    # Os primeiros `periodos_minimos - 1` pontos não têm histórico causal
    # suficiente e devem ficar como não-anômalos por convenção.
    assert not decisao[:4].any()


# ── grau_pertinencia_fuzzy / limiar_fuzzy ───────────────────────────────────


def test_grau_pertinencia_fuzzy_cresce_linearmente_na_zona_de_incerteza():
    scores = list(range(101))  # 0..100 -> percentis coincidem com o valor
    grau = grau_pertinencia_fuzzy(scores, percentil_baixo=70, percentil_alto=95)
    assert grau[70] == pytest.approx(0.0, abs=1e-6)
    assert grau[95] == pytest.approx(1.0, abs=1e-6)
    ponto_medio = (70 + 95) // 2
    assert 0.0 < grau[ponto_medio] < 1.0


def test_grau_pertinencia_fuzzy_satura_fora_da_zona():
    scores = list(range(101))
    grau = grau_pertinencia_fuzzy(scores, percentil_baixo=70, percentil_alto=95)
    assert grau[0] == 0.0
    assert grau[100] == 1.0


def test_grau_pertinencia_fuzzy_rejeita_percentis_invalidos():
    with pytest.raises(ValueError, match="percentil"):
        grau_pertinencia_fuzzy([1, 2, 3], percentil_baixo=95, percentil_alto=70)


def test_grau_pertinencia_fuzzy_com_n_ajuste_ignora_o_futuro():
    rng = np.random.default_rng(1)
    base = np.r_[rng.standard_normal(100), rng.standard_normal(100) + 20.0]
    grau_ref = grau_pertinencia_fuzzy(base, n_ajuste=100)
    perturbado = base.copy()
    perturbado[120:] += 500.0
    grau_pert = grau_pertinencia_fuzzy(perturbado, n_ajuste=100)
    # Percentis vêm só dos 100 primeiros -> grau dos pontos [:100] inalterado.
    np.testing.assert_allclose(grau_ref[:100], grau_pert[:100])


def test_limiar_fuzzy_segmento_de_ajuste_curto_demais_gera_erro_claro():
    # ceil(100 / (100 - 95)) = 20 pontos mínimos para p70/p95 se separarem.
    with pytest.raises(ValueError, match="segmento de ajuste"):
        limiar_fuzzy(np.arange(100.0), percentil_alto=95, n_ajuste=10)


def test_limiar_fuzzy_n_ajuste_none_mantem_comportamento_global():
    scores = list(range(101))
    np.testing.assert_array_equal(
        limiar_fuzzy(scores), limiar_fuzzy(scores, n_ajuste=None)
    )


def test_limiar_fuzzy_defuzzifica_no_corte_informado():
    scores = list(range(101))
    decisao_permissiva = limiar_fuzzy(
        scores, percentil_baixo=70, percentil_alto=95, corte_defuzzificacao=0.1
    )
    decisao_restritiva = limiar_fuzzy(
        scores, percentil_baixo=70, percentil_alto=95, corte_defuzzificacao=0.9
    )
    # Corte mais baixo (permissivo) marca mais pontos que um corte mais alto.
    assert decisao_permissiva.sum() > decisao_restritiva.sum()


def test_limiar_fuzzy_series_constante_nao_marca_nada():
    scores = [5.0] * 20
    decisao = limiar_fuzzy(scores, percentil_baixo=70, percentil_alto=95)
    assert not decisao.any()


def test_limiar_fuzzy_series_degenerada_ainda_detecta_pico_isolado():
    # Percentis 70 e 95 colapsam no mesmo valor (a maioria dos pontos é
    # igual), mas um único pico bem acima ainda deve ser sinalizado —
    # não pode "desaparecer" só porque os percentis empataram.
    scores = [1.0] * 99 + [1000.0]
    decisao = limiar_fuzzy(scores, percentil_baixo=70, percentil_alto=95)
    assert decisao.tolist() == [False] * 99 + [True]


# ── comparação e aplicação em lote ──────────────────────────────────────────


def test_comparar_formas_limiarizacao_retorna_as_tres_colunas():
    scores = np.concatenate([np.ones(90), np.full(10, 50.0)])
    comparacao = comparar_formas_limiarizacao(scores)
    assert set(comparacao.columns) == {"rigido", "adaptativo", "fuzzy", "grau_fuzzy"}
    assert len(comparacao) == len(scores)


def test_aplicar_formas_limiarizacao_gera_colunas_por_metodo():
    dataframe = pd.DataFrame(
        {
            "tempo": range(50),
            "score_zscore": np.concatenate([np.ones(45), np.full(5, 20.0)]),
            "score_pca": np.concatenate([np.ones(45), np.full(5, 20.0)]),
        }
    )

    resultado = aplicar_formas_limiarizacao(dataframe, contaminacao=0.1)

    for metodo in ("zscore", "pca"):
        for forma in ("rigido", "adaptativo", "fuzzy"):
            assert f"anomalia_{metodo}_{forma}" in resultado.columns


def test_aplicar_formas_limiarizacao_aceita_lista_explicita_de_colunas():
    dataframe = pd.DataFrame(
        {
            "score_a": np.ones(20),
            "score_b": np.ones(20),
        }
    )
    resultado = aplicar_formas_limiarizacao(dataframe, score_columns=["score_a"])
    assert "anomalia_a_rigido" in resultado.columns
    assert "anomalia_b_rigido" not in resultado.columns


def test_aplicar_formas_limiarizacao_rejeita_dataframe_sem_colunas_score():
    with pytest.raises(ValueError, match="score_"):
        aplicar_formas_limiarizacao(pd.DataFrame({"tempo": [0, 1, 2]}))
