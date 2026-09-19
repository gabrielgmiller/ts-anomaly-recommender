"""Ponta a ponta de `pontuar_limiarizacao.py` (Fase B.2) sobre um
`results/etapa1/` sintético montado em `tmp_path` — sem depender da rodada
real."""

import json

import numpy as np
import pandas as pd
import pytest

from pontuar_limiarizacao import FORMA, pontuar_limiarizacao
from run_etapa1 import COLUNAS_NAB
from src.detection_pipeline import METODOS, executar_deteccoes

SLUGS = ["serie_a", "serie_b"]
N = 1200
FREQ = "5min"


def _serie_sintetica(seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    valores = 10.0 + rng.standard_normal(N)
    valores[900] = 70.0
    valores[1050] = -50.0
    return pd.DataFrame(
        {
            "timestamp": pd.date_range("2024-01-01", periods=N, freq=FREQ),
            "value": valores,
            "anomalia_real": False,
        }
    )


@pytest.fixture
def etapa1_sintetica(tmp_path):
    """Monta processed/, results/etapa1/{deteccoes,nab_scores.csv,
    vencedores.csv} e os rótulos NAB, tudo em tmp_path."""
    processed = tmp_path / "processed"
    deteccoes = tmp_path / "results" / "etapa1" / "deteccoes"
    labels_dir = tmp_path / "nab" / "labels"
    for d in (processed, deteccoes, labels_dir):
        d.mkdir(parents=True)

    manifesto, rotulos, linhas_nab = [], {}, []
    for i, slug in enumerate(SLUGS):
        serie = _serie_sintetica(seed=i)
        chave = f"synthetic/{slug}.csv"
        resultado, _, erros = executar_deteccoes(
            serie, contamination=0.01, train_fraction=0.15
        )
        assert not erros, erros
        colunas = ["timestamp", "value", "anomalia_real"] + [
            c
            for c in resultado.columns
            if c.startswith(("score_", "anomalia_")) and c != "anomalia_real"
        ]
        resultado[colunas].to_csv(
            deteccoes / f"{slug}.csv.gz", index=False, compression="gzip"
        )
        # janela de anomalia cobrindo os picos plantados (fora do probation)
        ts = serie["timestamp"]
        rotulos[chave] = [[str(ts.iloc[880]), str(ts.iloc[1070])]]
        manifesto.append(
            {"slug": slug, "categoria": "synthetic", "chave_rotulo": chave,
             "n_observacoes": N}
        )
        # linhas rígida/adaptativa pré-existentes (schema mínimo p/ o append)
        for metodo in METODOS:
            for forma in ("rigido", "adaptativo"):
                linhas_nab.append(
                    {c: "" for c in COLUNAS_NAB}
                    | {
                        "serie": slug, "categoria": "synthetic", "chave_rotulo": chave,
                        "n_obs": N, "metodo": metodo, "forma_limiar": forma,
                        "perfil": "standard", "score_normalizado": 0.0,
                    }
                )

    pd.DataFrame(manifesto).to_csv(processed / "dataset_manifest.csv", index=False)
    (labels_dir / "combined_windows.json").write_text(json.dumps(rotulos))
    nab_scores = pd.DataFrame(linhas_nab, columns=COLUNAS_NAB)
    nab_scores.to_csv(tmp_path / "results" / "etapa1" / "nab_scores.csv", index=False)
    pd.DataFrame(
        [{"serie": s, "categoria": "synthetic", "forma_limiar": f,
          "metodo_vencedor": "zscore", "score_vencedor": 0.0,
          "metodo_2o": None, "margem_2o": None}
         for s in SLUGS for f in ("rigido", "adaptativo")]
    ).to_csv(tmp_path / "results" / "etapa1" / "vencedores.csv", index=False)

    return tmp_path, len(nab_scores)


def _rodar(tmp_path):
    return pontuar_limiarizacao(
        nab_source=tmp_path / "nab",
        processed_dir=tmp_path / "processed",
        output_dir=tmp_path / "results" / "etapa1",
        train_fraction=0.15,
    )


def test_anexa_linhas_fuzzy_sem_destruir_as_existentes(etapa1_sintetica):
    tmp_path, n_antes = etapa1_sintetica
    resumo = _rodar(tmp_path)

    nab = pd.read_csv(tmp_path / "results" / "etapa1" / "nab_scores.csv")
    assert list(nab.columns) == COLUNAS_NAB
    assert (nab["forma_limiar"] == FORMA).sum() == len(SLUGS) * len(METODOS)
    # as 2 formas pré-existentes seguem lá, íntegras
    assert (nab["forma_limiar"] == "rigido").sum() == len(SLUGS) * len(METODOS)
    assert (nab["forma_limiar"] == "adaptativo").sum() == len(SLUGS) * len(METODOS)
    assert len(nab) == n_antes + len(SLUGS) * len(METODOS)
    assert resumo["n_linhas_nab_scores_total"] == len(nab)


def test_consistencia_do_rigido_recalibrado_bate_nos_dados(etapa1_sintetica):
    tmp_path, _ = etapa1_sintetica
    resumo = _rodar(tmp_path)
    consist = resumo["consistencia_rigido"]
    assert consist["n_checagens"] == len(SLUGS) * 14  # 14 métodos por série
    assert consist["n_divergencias"] == 0

    disco = json.loads(
        (tmp_path / "results" / "etapa1" / "resumo_limiarizacao.json").read_text()
    )
    assert disco["consistencia_rigido"]["n_divergencias"] == 0


def test_pontua_os_19_metodos_com_nab_score(etapa1_sintetica):
    tmp_path, _ = etapa1_sintetica
    _rodar(tmp_path)
    nab = pd.read_csv(tmp_path / "results" / "etapa1" / "nab_scores.csv")
    fuzzy = nab[nab["forma_limiar"] == FORMA]
    assert set(fuzzy["metodo"]) == set(METODOS)
    assert fuzzy["erro"].fillna("").eq("").all()
    assert fuzzy["score_normalizado"].notna().all()


def test_vencedores_ganha_a_forma_fuzzy(etapa1_sintetica):
    tmp_path, _ = etapa1_sintetica
    _rodar(tmp_path)
    venc = pd.read_csv(tmp_path / "results" / "etapa1" / "vencedores.csv")
    assert set(venc["forma_limiar"]) == {"rigido", "adaptativo", FORMA}
    assert (venc["forma_limiar"] == FORMA).sum() == len(SLUGS)


def test_recusa_segunda_rodada_sem_forcar_e_nao_duplica(etapa1_sintetica):
    tmp_path, _ = etapa1_sintetica
    _rodar(tmp_path)
    with pytest.raises(SystemExit, match="forcar"):
        _rodar(tmp_path)

    resumo = pontuar_limiarizacao(
        nab_source=tmp_path / "nab",
        processed_dir=tmp_path / "processed",
        output_dir=tmp_path / "results" / "etapa1",
        train_fraction=0.15,
        forcar=True,
    )
    nab = pd.read_csv(tmp_path / "results" / "etapa1" / "nab_scores.csv")
    assert (nab["forma_limiar"] == FORMA).sum() == len(SLUGS) * len(METODOS)
    assert resumo["consistencia_rigido"]["n_divergencias"] == 0
