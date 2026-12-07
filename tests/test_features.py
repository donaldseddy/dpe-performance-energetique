from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

import config as C
from src import features as F
from tests.helpers import make_clean


@pytest.mark.parametrize("raw,expected", [
    (np.nan, "Non renseigné"),
    ("PAC air/eau", "Pompe à chaleur"),
    ("Pompe à chaleur géothermique", "Pompe à chaleur"),
    ("Réseau de chaleur urbain", "Réseau de chaleur"),
    ("Installation multi bâtiment", "Réseau de chaleur"),
    ("Chaudière gaz condensation", "Chaudière gaz condensation"),
    ("Chaudière gaz basse température", "Chaudière gaz basse température"),
    ("Chaudière GPL standard", "Chaudière gaz standard/classique"),
    ("Chaudière fioul", "Chaudière/poêle fioul-charbon"),
    ("Poêle charbon", "Chaudière/poêle fioul-charbon"),
    ("Chaudière bois", "Chaudière bois"),
    ("Poêle à bois", "Poêle/insert bois"),
    ("Insert", "Poêle/insert bois"),
    ("Radiateur à accumulation", "Électrique à accumulation"),
    ("Convecteur électrique", "Effet Joule direct"),
    ("Radiateur gaz", "Chauffage gaz autonome"),
    ("xyz", "Autre"),
])
def test_famille_generateur(raw, expected):
    assert F.famille_generateur(raw) == expected


def test_transform_maison_gets_individual_installation():
    df = make_clean(4)  # lignes paires = maison, impaires = appartement
    out = F.transform(df)
    assert out.loc[out["type_batiment"] == "maison", "type_installation_chauffage"].eq("individuel").all()
    assert out.loc[out["type_batiment"] == "appartement", "type_installation_chauffage"].eq("collectif").all()


def test_transform_flags_building_scale_apartments_and_masks_m2():
    df = make_clean(4)
    df["surface_habitable_logement"] = 50.0
    df["besoin_ecs"] = [100.0, 100.0, 100.0, 5000.0]  # idx 3 = appartement, 100 kWh/m² > 60
    out = F.transform(df)
    assert out["echelle_immeuble"].tolist() == [0, 0, 0, 1]
    assert out.loc[3, "besoin_ecs_m2"] != out.loc[3, "besoin_ecs_m2"]  # NaN
    assert out.loc[0, "besoin_ecs_m2"] == pytest.approx(2.0)
    assert out.loc[0, "besoin_chauffage_m2"] == pytest.approx(df.loc[0, "besoin_chauffage"] / 50)


def test_transform_house_never_flagged_building_scale():
    df = make_clean(2)
    df["besoin_ecs"] = 10 ** 6
    assert F.transform(df).loc[0, "echelle_immeuble"] == 0  # idx 0 = maison


def test_transform_loss_shares_and_ratios():
    df = make_clean(2)
    out = F.transform(df)
    assert out.loc[0, "part_dep_murs"] == pytest.approx(0.4)
    assert out.loc[0, "part_dep_baies"] == pytest.approx(0.2)
    assert out.loc[0, "part_dep_air"] == pytest.approx(0.25)
    assert out.loc[0, "ratio_besoin_ch_ecs"] == pytest.approx(df.loc[0, "besoin_chauffage"] / df.loc[0, "besoin_ecs"])
    assert out.loc[0, "besoin_ch_par_dep"] == pytest.approx(df.loc[0, "besoin_chauffage"] / df.loc[0, "deperditions_enveloppe"])
    assert out.loc[0, "ratio_apport_besoin"] == pytest.approx(0.1)


def test_transform_division_by_zero_becomes_nan_not_inf():
    df = make_clean(2)
    df.loc[0, ["besoin_ecs", "deperditions_enveloppe", "besoin_chauffage"]] = 0.0
    df.loc[1, "surface_habitable_logement"] = 0.0
    out = F.transform(df)
    derived = [c for c in out.columns if c.endswith("_m2") or c.startswith(("part_dep", "ratio_", "besoin_ch_par"))]
    assert not np.isinf(out[derived].to_numpy(dtype=float)).any()
    assert np.isnan(out.loc[0, "ratio_besoin_ch_ecs"])
    assert np.isnan(out.loc[0, "part_dep_murs"])
    assert np.isnan(out.loc[1, "besoin_chauffage_m2"])


def test_transform_zone_principale_and_family():
    df = make_clean(2)
    df["zone_climatique"] = ["H1a", "H3"]
    df["type_generateur_chauffage_principal"] = ["PAC air/eau", np.nan]
    out = F.transform(df)
    assert out["zone_principale"].tolist() == ["H1", "H3"]
    assert out["famille_generateur"].tolist() == ["Pompe à chaleur", "Non renseigné"]


def test_transform_drops_unused_columns_but_keeps_target():
    out = F.transform(make_clean(3))
    assert not set(C.A_SUPPRIMER) & set(out.columns)
    assert not set(C.FUITE) & set(out.columns)
    assert C.TARGET in out.columns


def test_transform_converts_string_dtype_to_object_with_nan():
    df = make_clean(3)
    df["indicateur_confort_ete"] = pd.array(["bon", None, "moyen"], dtype="string")
    out = F.transform(df)
    assert out["indicateur_confort_ete"].dtype == object
    assert out["indicateur_confort_ete"].isna().tolist() == [False, True, False]


def test_transform_does_not_mutate_input():
    df = make_clean(3)
    before = df.copy()
    F.transform(df)
    pd.testing.assert_frame_equal(df, before)


def test_transform_works_without_target_column():
    out = F.transform(make_clean(3).drop(columns=[C.TARGET]))
    assert C.TARGET not in out.columns


@pytest.mark.parametrize("name,expected", [
    ("nom__type_batiment_maison", "type_batiment"),
    ("nom__zone_climatique_H1a", "zone_climatique"),
    ("nom__famille_generateur_Pompe à chaleur", "famille_generateur"),
    ("num__besoin_chauffage_m2", "besoin_chauffage_m2"),
    ("num__missingindicator_hauteur_sous_plafond", "hauteur_sous_plafond"),
    ("ord__periode_construction", "periode_construction"),
    ("sans_prefixe", "sans_prefixe"),
])
def test_orig_col(name, expected):
    assert F.orig_col(name) == expected


def test_run_transform_writes_features_parquet():
    sentinel = pd.DataFrame({"a": [1, 2]})
    with patch.object(F, "transform", return_value=sentinel) as t, \
         patch.object(pd.DataFrame, "to_parquet") as wp:
        out = F.run_transform(make_clean(2))
    t.assert_called_once()
    assert out is sentinel
    assert wp.call_args.args[0] == C.PROC / "features.parquet"
