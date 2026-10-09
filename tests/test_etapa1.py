import json

import numpy as np
import pandas as pd
import pytest

import run_etapa1
from src.detection_pipeline import METODOS, executar_deteccoes


def _serie_sintetica(n=250, idx_janela=(120, 140), seed=0):
    rng = np.random.default_rng(seed)
    valores = 20 + rng.standard_normal(n)
    valores[idx_janela[0] : idx_janela[1]] += 12  # trecho anômalo
    ts = pd.date_range("2020-01-01", periods=n, freq="h")
    real = np.zeros(n, dtype=bool)
    real[idx_janela[0] : idx_janela[1]] = True
    return pd.DataFrame({"timestamp": ts, "value": valores, "anomalia_real": real})


# ── executar_deteccoes ──────────────────────────────────────────────────────


def test_executar_deteccoes_produz_todos_os_metodos():
    serie = _serie_sintetica()
    resultado, tempos, erros = executar_deteccoes(serie)

    assert erros == {}
    assert set(tempos) == set(METODOS)
    for metodo in METODOS:
        assert f"score_{metodo}" in resultado.columns
        assert f"anomalia_{metodo}" in resultado.columns


def test_executar_deteccoes_isola_falha_de_metodo(monkeypatch):
    def explode(*_args, **_kwargs):
        raise RuntimeError("falha proposital")

    monkeypatch.setattr("src.detection_pipeline.detect_arima", explode)

    resultado, tempos, erros = executar_deteccoes(_serie_sintetica())

    assert "arima" in erros
    assert "RuntimeError: falha proposital" in erros["arima"]
    assert "score_arima" not in resultado.columns
    assert set(tempos) == set(METODOS)  # todos foram tentados
    assert "score_zscore" in resultado.columns  # os demais seguiram


def test_executar_deteccoes_exige_coluna_value():
    serie = _serie_sintetica().rename(columns={"value": "valor"})
    with pytest.raises(ValueError, match="value"):
        executar_deteccoes(serie, value_column="valor")


# ── run_etapa1 (ponta a ponta com fixture) ──────────────────────────────────


@pytest.fixture
def ambiente_etapa1(tmp_path):
    processed = tmp_path / "processed"
    processed.mkdir()
    nab = tmp_path / "nab"
    (nab / "labels").mkdir(parents=True)

    series = {
        "testCat__serie_a": ("testCat/serie_a.csv", _serie_sintetica(seed=1)),
        "testCat__serie_b": ("testCat/serie_b.csv", _serie_sintetica(seed=2)),
    }
    manifesto = []
    janelas = {}
    for slug, (chave, df) in series.items():
        df.to_csv(processed / f"{slug}.csv", index=False)
        anom = df.loc[df["anomalia_real"], "timestamp"]
        janelas[chave] = [[str(anom.iloc[0]), str(anom.iloc[-1])]]
        manifesto.append(
            {"slug": slug, "categoria": "testCat", "chave_rotulo": chave, "n_observacoes": len(df)}
        )
    pd.DataFrame(manifesto).to_csv(processed / "dataset_manifest.csv", index=False)
    (nab / "labels" / "combined_windows.json").write_text(json.dumps(janelas), encoding="utf-8")

    return {"processed": processed, "nab": nab, "out": tmp_path / "out"}


def test_run_etapa1_gera_os_quatro_arquivos(ambiente_etapa1):
    resumo = run_etapa1.run_etapa1(
        nab_source=ambiente_etapa1["nab"],
        processed_dir=ambiente_etapa1["processed"],
        output_dir=ambiente_etapa1["out"],
    )
    out = ambiente_etapa1["out"]

    assert (out / "nab_scores.csv").is_file()
    assert (out / "vencedores.csv").is_file()
    assert (out / "resumo_execucao.json").is_file()
    assert (out / "deteccoes" / "testCat__serie_a.csv.gz").is_file()
    assert (out / "deteccoes" / "testCat__serie_b.csv.gz").is_file()

    nab = pd.read_csv(out / "nab_scores.csv")
    assert list(nab.columns) == run_etapa1.COLUNAS_NAB
    assert set(nab["forma_limiar"]) == {"rigido", "adaptativo"}
    assert set(nab["metodo"]) == set(METODOS)
    # 2 séries × 19 métodos × 2 formas
    assert len(nab) == 2 * 19 * 2
    assert resumo["n_series_ok"] == 2
    assert resumo["n_falhas"] == 0
    assert set(resumo["versoes"]) >= {"numpy", "pandas", "scikit-learn", "statsmodels"}

    venc = pd.read_csv(out / "vencedores.csv")
    assert set(venc.columns) == {
        "serie", "categoria", "forma_limiar", "metodo_vencedor",
        "score_vencedor", "metodo_2o", "margem_2o",
    }
    assert len(venc) == 4  # 2 séries × 2 formas

    deteccoes = pd.read_csv(out / "deteccoes" / "testCat__serie_a.csv.gz")
    assert {"timestamp", "value", "anomalia_real", "score_zscore", "anomalia_zscore"} <= set(
        deteccoes.columns
    )
    assert "anomalia_zscore_adaptativo" in deteccoes.columns


def test_run_etapa1_registra_falha_de_metodo(ambiente_etapa1, monkeypatch):
    def explode(*_args, **_kwargs):
        raise RuntimeError("kde quebrou")

    monkeypatch.setattr("src.detection_pipeline.detect_kde", explode)

    resumo = run_etapa1.run_etapa1(
        nab_source=ambiente_etapa1["nab"],
        processed_dir=ambiente_etapa1["processed"],
        output_dir=ambiente_etapa1["out"],
        limit=1,
    )

    assert resumo["n_falhas"] >= 1
    assert any(f["metodo"] == "kde" and f["etapa"] == "deteccao" for f in resumo["falhas"])

    nab = pd.read_csv(ambiente_etapa1["out"] / "nab_scores.csv")
    linhas_kde = nab[nab["metodo"] == "kde"]
    assert len(linhas_kde) == 2  # ainda emite as 2 formas
    assert linhas_kde["erro"].str.contains("kde quebrou").all()
    assert linhas_kde["score_normalizado"].isna().all()
    # os demais métodos seguiram normalmente
    assert nab[nab["metodo"] == "zscore"]["score_normalizado"].notna().any()


def test_run_etapa1_registra_pontos_e_alarmes(ambiente_etapa1):
    resumo = run_etapa1.run_etapa1(
        nab_source=ambiente_etapa1["nab"],
        processed_dir=ambiente_etapa1["processed"],
        output_dir=ambiente_etapa1["out"],
        frac_refratario=0.005,
    )
    nab = pd.read_csv(ambiente_etapa1["out"] / "nab_scores.csv")

    assert resumo["frac_refratario"] == 0.005
    assert (nab["frac_refratario"] == 0.005).all()
    assert (nab["n_alarmes"] <= nab["n_anomalias_detectadas"]).all()


def _linha_nab_evento_longo_fora_da_janela(frac_refratario):
    n = 1_000
    timestamps = pd.date_range("2020-01-01", periods=n, freq="h")
    decisao = np.zeros(n, dtype=bool)
    decisao[300:400] = True  # 1 evento de 100 pontos, fora da janela
    decisao[700] = True  # acerto dentro da janela
    resultado = pd.DataFrame({"timestamp": timestamps, "anomalia_x": decisao})
    return run_etapa1._linha_nab(
        slug="s", categoria="c", chave_rotulo="s", n_obs=n, metodo="x",
        forma="rigido", perfil="standard", resultado=resultado,
        coluna_decisao="anomalia_x", windows=[(timestamps[650], timestamps[749])],
        frac_refratario=frac_refratario,
    )


def test_linha_nab_conta_evento_longo_como_um_alarme():
    por_ponto = _linha_nab_evento_longo_fora_da_janela(None)
    com_alarmes = _linha_nab_evento_longo_fora_da_janela(0.0)

    assert por_ponto["n_alarmes"] == por_ponto["n_anomalias_detectadas"] == 101
    assert com_alarmes["n_anomalias_detectadas"] == 101
    assert com_alarmes["n_alarmes"] == 2
    # 100 FPs viram 1: o score sobe e fica acima do nulo.
    assert por_ponto["score_normalizado"] < 0 < com_alarmes["score_normalizado"]


def test_repontuar_sem_alarmes_reproduz_run_etapa1(ambiente_etapa1):
    from repontuar_etapa1_nab import repontuar_etapa1_nab

    out = ambiente_etapa1["out"]
    run_etapa1.run_etapa1(
        nab_source=ambiente_etapa1["nab"],
        processed_dir=ambiente_etapa1["processed"],
        output_dir=out,
        frac_refratario=None,
    )
    original = pd.read_csv(out / "nab_scores.csv")

    resumo = repontuar_etapa1_nab(
        processed_dir=ambiente_etapa1["processed"],
        output_dir=out,
        labels_path=ambiente_etapa1["nab"] / "labels" / "combined_windows.json",
        frac_refratario=None,
    )
    repontuado = pd.read_csv(out / "nab_scores.csv")

    assert set(repontuado["forma_limiar"]) == {"rigido", "adaptativo", "fuzzy"}
    assert resumo["n_linhas_nab_scores"] == 2 * 19 * 3
    chave = ["serie", "metodo", "forma_limiar"]
    juntos = original.merge(repontuado, on=chave, suffixes=("_orig", "_rep"))
    assert len(juntos) == 2 * 19 * 2
    assert np.allclose(
        juntos["score_normalizado_orig"], juntos["score_normalizado_rep"], equal_nan=True
    )


def test_repontuar_preserva_tempos_de_deteccao(ambiente_etapa1):
    from repontuar_etapa1_nab import repontuar_etapa1_nab

    out = ambiente_etapa1["out"]
    run_etapa1.run_etapa1(
        nab_source=ambiente_etapa1["nab"], processed_dir=ambiente_etapa1["processed"], output_dir=out
    )
    antes = pd.read_csv(out / "nab_scores.csv")
    assert antes["tempo_deteccao_s"].notna().all()

    resumo = repontuar_etapa1_nab(
        processed_dir=ambiente_etapa1["processed"],
        output_dir=out,
        labels_path=ambiente_etapa1["nab"] / "labels" / "combined_windows.json",
    )
    depois = pd.read_csv(out / "nab_scores.csv")
    chave = ["serie", "metodo", "forma_limiar"]
    juntos = antes.merge(depois, on=chave, suffixes=("_antes", "_depois"))
    assert np.allclose(juntos["tempo_deteccao_s_antes"], juntos["tempo_deteccao_s_depois"])
    sem_erro = depois["erro"].isna()
    assert depois.loc[sem_erro, "tempo_deteccao_s"].notna().all()
    assert resumo["n_linhas_sem_tempo"] == int((~sem_erro).sum())


def test_preencher_tempos_so_preenche_vazios():
    d = pd.DataFrame({"serie": ["s", "s"], "metodo": ["m", "m"], "forma_limiar": ["rigido", "fuzzy"],
                      "tempo_deteccao_s": [np.nan, 0.5]})
    tempos = {("s", "m", "rigido"): 2.0, ("s", "m", "fuzzy"): 9.0}
    assert run_etapa1.preencher_tempos(d, tempos)["tempo_deteccao_s"].tolist() == [2.0, 0.5]
