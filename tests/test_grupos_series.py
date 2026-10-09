import pandas as pd
import pytest

from src.grupos_series import grupo_da_serie, grupos


def test_ucr_base_junta_variantes_distorted_noise_e_original():
    g = {grupo_da_serie(s, "UCR") for s in ["001_DISTORTED1sddb40", "093_NOISE1sddb40", "135_1sddb40"]}
    assert g == {"UCR:1sddb40"}


def test_ucr_base_separa_series_base_diferentes():
    assert grupo_da_serie("002_DISTORTED2sddb40", "UCR") != grupo_da_serie("001_DISTORTED1sddb40", "UCR")


def test_ucr_familia_junta_registros_da_mesma_fonte():
    assert grupo_da_serie("030_InternalBleeding4", "UCR", "familia") == grupo_da_serie(
        "040_DISTORTEDInternalBleeding16", "UCR", "familia"
    )
    assert grupo_da_serie("160_TkeepThirdMARS", "UCR", "familia") == grupo_da_serie(
        "161_TkeepFirstMARS", "UCR", "familia"
    )
    assert grupo_da_serie("1_ECG1", "UCR", "familia") != grupo_da_serie("2_apneaecg", "UCR", "familia")


def test_nab_base_junta_mesma_entidade():
    assert grupo_da_serie("realAdExchange__exchange-2_cpc_results", "NAB") == grupo_da_serie(
        "realAdExchange__exchange-2_cpm_results", "NAB"
    )
    assert grupo_da_serie("realTraffic__speed_6005", "NAB") == grupo_da_serie(
        "realTraffic__occupancy_6005", "NAB"
    )
    assert grupo_da_serie("realKnownCause__rogue_agent_key_hold", "NAB") == grupo_da_serie(
        "realKnownCause__rogue_agent_key_updown", "NAB"
    )


def test_nab_base_mantem_series_distintas_separadas():
    assert grupo_da_serie("realAdExchange__exchange-2_cpc_results", "NAB") != grupo_da_serie(
        "realAdExchange__exchange-3_cpc_results", "NAB"
    )
    assert grupo_da_serie("realTraffic__speed_6005", "NAB") != grupo_da_serie("realTraffic__speed_7578", "NAB")
    s = "realTweets__Twitter_volume_KO"
    assert grupo_da_serie(s, "NAB") == f"NAB:{s}"


def test_nivel_serie_e_o_loso():
    assert grupo_da_serie("001_DISTORTED1sddb40", "UCR", "serie") != grupo_da_serie(
        "093_NOISE1sddb40", "UCR", "serie"
    )


def test_origens_diferentes_nunca_colidem():
    assert grupo_da_serie("x", "NAB", "serie") != grupo_da_serie("x", "UCR", "serie")


def test_entradas_invalidas():
    with pytest.raises(ValueError, match="nivel"):
        grupo_da_serie("x", "UCR", "zzz")
    with pytest.raises(ValueError, match="origem"):
        grupo_da_serie("x", "Yahoo")


def test_contagem_de_grupos_nas_bases_reais():
    ucr = pd.read_csv("data/processed_ucr/dataset_manifest_ucr.csv")["slug"]
    nab = pd.concat([
        pd.read_csv("data/processed/dataset_manifest.csv")["slug"],
        pd.read_csv("data/processed_nab_extra/dataset_manifest.csv")["slug"],
    ])
    assert len(set(grupos(ucr, ["UCR"] * len(ucr)))) == 100
    assert len(set(grupos(nab, ["NAB"] * len(nab)))) == 52 - 6
    assert len(set(grupos(ucr, ["UCR"] * len(ucr), "familia"))) < 100
