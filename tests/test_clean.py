from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

import config as C
from src.clean import clean
from tests.helpers import make_raw


@pytest.fixture(autouse=True)
def no_parquet():
    with patch.object(pd.DataFrame, "to_parquet") as m:
        yield m


def test_raises_on_missing_columns():
    with pytest.raises(ValueError, match="Colonnes manquantes"):
        clean(make_raw(5).drop(columns=["ubat_w_par_m2_k"]))


def test_keeps_only_maison_appartement_lowercased():
    df = make_raw(6)
    df.loc[0, "type_batiment"] = "immeuble"
    df.loc[1, "type_batiment"] = "MAISON"
    out = clean(df)
    assert set(out["type_batiment"]) <= {"maison", "appartement"}
    assert len(out) == 5
    assert "id0" not in out["numero_dpe"].tolist()


def test_drops_invalid_target_rows():
    df = make_raw(8)
    df.loc[2, C.TARGET] = 0
    df.loc[3, C.TARGET] = -5
    df.loc[4, C.TARGET] = np.nan
    out = clean(df)
    assert len(out) == 5
    assert (out[C.TARGET] > 0).all()


def test_drops_leakage_columns():
    out = clean(make_raw(5))
    assert not set(C.FUITE) & set(out.columns)
    assert C.TARGET in out.columns


def test_removes_hidden_duplicates_ignoring_numero_dpe():
    df = make_raw(6)
    dup = df.iloc[[3]].assign(numero_dpe="autre-id")
    out = clean(pd.concat([df, dup], ignore_index=True))
    assert len(out) == 6


@pytest.mark.parametrize("col,value", [
    ("surface_habitable_logement", 5.0),
    ("ubat_w_par_m2_k", 0.05),
    ("ubat_w_par_m2_k", 6.0),
    (C.TARGET, 1500.0),
])
def test_removes_absurd_rows(col, value):
    df = make_raw(6)
    df.loc[0, col] = value
    out = clean(df)
    assert len(out) == 5
    assert "id0" not in out["numero_dpe"].tolist()


def test_keeps_rows_with_missing_surface():
    df = make_raw(4)
    df.loc[0, "surface_habitable_logement"] = np.nan
    assert len(clean(df)) == 4


def test_neutralises_out_of_range_ceiling_and_levels():
    df = make_raw(6)
    df.loc[0, "hauteur_sous_plafond"] = 1.0
    df.loc[1, "hauteur_sous_plafond"] = 9.0
    df.loc[2, "nombre_niveau_logement"] = 6
    out = clean(df).set_index("numero_dpe")
    assert np.isnan(out.loc["id0", "hauteur_sous_plafond"])
    assert np.isnan(out.loc["id1", "hauteur_sous_plafond"])
    assert out.loc["id3", "hauteur_sous_plafond"] == 2.5
    assert np.isnan(out.loc["id2", "nombre_niveau_logement"])
    assert out.loc["id3", "nombre_niveau_logement"] == 1


def test_corrects_solar_input_unit():
    df = make_raw(4)
    df.loc[0, ["besoin_chauffage", "apport_solaire_saison_chauffe"]] = [1000.0, 6000.0]
    df.loc[1, ["besoin_chauffage", "apport_solaire_saison_chauffe"]] = [1000.0, 4000.0]
    out = clean(df).set_index("numero_dpe")
    assert out.loc["id0", "apport_solaire_saison_chauffe"] == pytest.approx(6.0)
    assert out.loc["id1", "apport_solaire_saison_chauffe"] == pytest.approx(4000.0)


def test_coerces_numeric_columns_and_converts_text_to_string(no_parquet):
    df = make_raw(5)
    df["surface_habitable_logement"] = df["surface_habitable_logement"].astype(str)
    out = clean(df)
    assert pd.api.types.is_numeric_dtype(out["surface_habitable_logement"])
    assert str(out["type_batiment"].dtype) == "string"
    assert out.index.tolist() == list(range(len(out)))
    no_parquet.assert_called_once()
    assert no_parquet.call_args.args[0] == C.PROC / "clean.parquet"


def test_does_not_mutate_input():
    df = make_raw(5)
    before = df.copy()
    clean(df)
    pd.testing.assert_frame_equal(df, before)
