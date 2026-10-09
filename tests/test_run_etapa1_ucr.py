"""Ponta a ponta de `run_etapa1_ucr.py` sobre séries sintéticas pequenas do
UCR — sem depender do arquivo real (`data/ucr_anomaly_archive/`)."""

import numpy as np
import pytest

import run_etapa1_ucr
from prepare_ucr_dataset import preparar_dataset
from run_etapa1_ucr import run_etapa1_ucr as executar_run_etapa1_ucr
from src.detection_pipeline import METODOS

N = 400
FIM_TREINO = 150
INICIO_ANOMALIA, FIM_ANOMALIA = 300, 310


def _escrever_series_ucr(pasta):
    series_dir = pasta / "ucr_source" / "series"
    series_dir.mkdir(parents=True)
    for idx, seed in [("001", 0), ("002", 1)]:
        rng = np.random.default_rng(seed)
        valores = rng.standard_normal(N)
        valores[INICIO_ANOMALIA:FIM_ANOMALIA] += 12
        np.savetxt(
            series_dir / f"{idx}_UCR_Anomaly_teste{seed}_{FIM_TREINO}_{INICIO_ANOMALIA}_{FIM_ANOMALIA}.txt",
            valores,
        )
    return ucr_source_de(pasta)


def ucr_source_de(pasta):
    return pasta / "ucr_source"


@pytest.fixture
def processed_dir_sintetico(tmp_path):
    ucr_source = _escrever_series_ucr(tmp_path)
    processed_dir = tmp_path / "processed_ucr"
    preparar_dataset(ucr_source, processed_dir=processed_dir)
    return processed_dir


def test_run_etapa1_ucr_gera_nab_scores_completo(tmp_path, processed_dir_sintetico):
    output_dir = tmp_path / "etapa1_ucr"

    resumo = executar_run_etapa1_ucr(
        processed_dir=processed_dir_sintetico, output_dir=output_dir
    )

    assert resumo["n_series"] == 2
    assert resumo["n_series_ok"] == 2
    assert resumo["n_series_retomadas"] == 0
    assert resumo["n_linhas_nab_scores"] == 2 * len(METODOS) * 3

    import pandas as pd

    nab_scores = pd.read_csv(output_dir / "nab_scores.csv")
    assert len(nab_scores) == 2 * len(METODOS) * 3
    assert set(nab_scores["forma_limiar"]) == {"rigido", "adaptativo", "fuzzy"}
    assert (output_dir / "deteccoes" / "001_teste0.csv.gz").exists()
    assert (output_dir / "deteccoes" / "002_teste1.csv.gz").exists()


def test_run_etapa1_ucr_retomar_nao_re_roda_deteccao(
    tmp_path, processed_dir_sintetico, monkeypatch
):
    output_dir = tmp_path / "etapa1_ucr"

    resumo_1 = executar_run_etapa1_ucr(
        processed_dir=processed_dir_sintetico, output_dir=output_dir
    )
    assert resumo_1["n_series_ok"] == 2

    def _avaliar_serie_bloqueado(*args, **kwargs):
        raise AssertionError("avaliar_serie (re-detecção) não deveria ser chamado com retomar=True")

    monkeypatch.setattr(run_etapa1_ucr, "avaliar_serie", _avaliar_serie_bloqueado)

    resumo_2 = executar_run_etapa1_ucr(
        processed_dir=processed_dir_sintetico, output_dir=output_dir, retomar=True
    )

    assert resumo_2["n_series_ok"] == 2
    assert resumo_2["n_series_retomadas"] == 2
    assert resumo_2["n_linhas_nab_scores"] == resumo_1["n_linhas_nab_scores"]


def test_run_etapa1_ucr_retomar_propaga_falhas_da_pontuacao(
    tmp_path, processed_dir_sintetico, monkeypatch
):
    # Regressão: falhas descobertas ao pontuar uma série retomada (ex.:
    # nab_score degenerado nela) tinham que aparecer no resumo tambem, não
    # só na tabela nab_scores.csv.
    output_dir = tmp_path / "etapa1_ucr"
    executar_run_etapa1_ucr(processed_dir=processed_dir_sintetico, output_dir=output_dir)

    falha_fake = {"serie": "001_teste0", "metodo": "zscore", "etapa": "nab_score:rigido", "motivo": "fake"}
    original = run_etapa1_ucr._pontuar_resultado

    def _com_falha_fake(*args, **kwargs):
        linhas, falhas = original(*args, **kwargs)
        return linhas, falhas + [falha_fake]

    monkeypatch.setattr(run_etapa1_ucr, "_pontuar_resultado", _com_falha_fake)

    resumo = executar_run_etapa1_ucr(
        processed_dir=processed_dir_sintetico, output_dir=output_dir, retomar=True
    )

    assert resumo["n_falhas"] >= 2  # uma por série retomada (fake injetada nas 2)
    assert falha_fake in resumo["falhas"]


def test_run_etapa1_ucr_sem_retomar_re_roda_tudo(
    tmp_path, processed_dir_sintetico, monkeypatch
):
    output_dir = tmp_path / "etapa1_ucr"
    executar_run_etapa1_ucr(processed_dir=processed_dir_sintetico, output_dir=output_dir)

    chamadas = []
    original = run_etapa1_ucr.avaliar_serie

    def _contador(*args, **kwargs):
        chamadas.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(run_etapa1_ucr, "avaliar_serie", _contador)

    executar_run_etapa1_ucr(
        processed_dir=processed_dir_sintetico, output_dir=output_dir, retomar=False
    )

    assert len(chamadas) == 2


def test_run_etapa1_ucr_registra_pontos_e_alarmes(tmp_path, processed_dir_sintetico):
    import pandas as pd

    output_dir = tmp_path / "etapa1_ucr"
    resumo = executar_run_etapa1_ucr(
        processed_dir=processed_dir_sintetico, output_dir=output_dir, frac_refratario=0.02
    )
    nab_scores = pd.read_csv(output_dir / "nab_scores.csv")

    assert resumo["frac_refratario"] == 0.02
    assert (nab_scores["frac_refratario"] == 0.02).all()
    validas = nab_scores[nab_scores["erro"].isna()]
    assert (validas["n_alarmes"] <= validas["n_anomalias_detectadas"]).all()
    assert (validas.loc[validas["n_anomalias_detectadas"] > 0, "n_alarmes"] >= 1).all()


def _resultado_sintetico(n, posicoes_marcadas):
    """`resultado` com todas as colunas anomalia_* (3 formas × 19 métodos)
    marcando as mesmas posições — isola a pontuação dos detectores."""
    import pandas as pd

    from src.ucr_loader import EPOCA_SINTETICA, FREQ_SINTETICA

    flags = np.zeros(n, dtype=bool)
    flags[list(posicoes_marcadas)] = True
    colunas = {"timestamp": pd.date_range(EPOCA_SINTETICA, periods=n, freq=FREQ_SINTETICA)}
    for metodo in METODOS:
        for sufixo in ("", "_adaptativo", "_fuzzy"):
            colunas[f"anomalia_{metodo}{sufixo}"] = flags
    return pd.DataFrame(colunas)


def _pontuar_sintetico(n, fim_treino, inicio_anomalia, fim_anomalia, posicoes_marcadas):
    import pandas as pd

    linha_manifesto = pd.Series(
        {"inicio_anomalia": inicio_anomalia, "fim_anomalia": fim_anomalia}
    )
    linhas, falhas = run_etapa1_ucr._pontuar_resultado(
        slug="sintetica",
        n_obs=n,
        resultado=_resultado_sintetico(n, posicoes_marcadas),
        tempos={},
        erros={},
        windows=run_etapa1_ucr._janela_serie(linha_manifesto, n),
        n_ajuste=fim_treino,
        perfil="standard",
    )
    return pd.DataFrame(linhas), falhas


def test_flag_dentro_de_fim_treino_nao_penaliza_mesmo_acima_do_teto_do_nab():
    # n=8000, fim_treino=4000 (f=0.5): o teto do Sweeper daria só 2500 pontos
    # de probation; a flag no ponto 3000 está no segmento de ajuste e não
    # pode contar como FP.
    nab, falhas = _pontuar_sintetico(8_000, 4_000, 6_000, 6_050, [3_000])
    assert not falhas
    assert np.allclose(nab["score_normalizado"], 0.0)


def test_regiao_rotulada_de_um_ponto_nao_gera_zerodivision():
    # Regressão dos 171 ZeroDivisionError (079/108/187 *resperation2*).
    nab, falhas = _pontuar_sintetico(8_000, 2_000, 5_000, 5_000, [5_000, 7_900])
    assert not falhas
    assert nab["score_normalizado"].notna().all()


def test_retomada_preserva_tempos_de_deteccao(tmp_path, processed_dir_sintetico):
    import pandas as pd

    output_dir = tmp_path / "etapa1_ucr"
    executar_run_etapa1_ucr(processed_dir=processed_dir_sintetico, output_dir=output_dir)
    antes = pd.read_csv(output_dir / "nab_scores.csv")
    assert antes["tempo_deteccao_s"].notna().any()

    resumo = executar_run_etapa1_ucr(processed_dir=processed_dir_sintetico, output_dir=output_dir, retomar=True)
    depois = pd.read_csv(output_dir / "nab_scores.csv")
    assert resumo["n_series_retomadas"] == 2
    assert depois["tempo_deteccao_s"].isna().sum() == antes["tempo_deteccao_s"].isna().sum()
