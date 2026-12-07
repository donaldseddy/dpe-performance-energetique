import json
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

import config as C
from src import inference as I

SCHEMA = {"input_features": ["a", "b"], "best_model": "m"}


def _model(features=("x", "y")):
    m = MagicMock()
    m.named_steps = {"prep": SimpleNamespace(feature_names_in_=list(features))}
    return m


@pytest.mark.parametrize("value,expected", [
    (10, "A"), (70, "A"), (70.1, "B"), (110, "B"), (111, "C"), (180, "C"), (181, "D"),
    (250, "D"), (251, "E"), (330, "E"), (331, "F"), (420, "F"), (421, "G"), (900, "G"),
])
def test_energy_class(value, expected):
    assert I.energy_class(value) == expected


def test_load_reads_model_and_schema():
    (C.MODELS / "schema.json").write_text(json.dumps(SCHEMA))
    with patch.object(I.joblib, "load", return_value="MODEL") as jl:
        model, schema = I.load()
    jl.assert_called_once_with(C.MODELS / "best_model.joblib")
    assert model == "MODEL" and schema == SCHEMA


def test_load_raises_when_schema_missing():
    with patch.object(I.joblib, "load", return_value="MODEL"):
        with pytest.raises(FileNotFoundError):
            I.load()


def test_prepare_reindexes_inputs_then_selects_model_features():
    captured = {}

    def fake_transform(df):
        captured["cols"] = list(df.columns)
        return df.assign(x=1.0, y=2.0, z=3.0)  # 'z' doit être écartée

    with patch.object(I, "transform", side_effect=fake_transform):
        X = I._prepare([{"a": 1}], _model(("y", "x")), SCHEMA)
    assert captured["cols"] == ["a", "b"]          # colonnes manquantes ajoutées (NaN)
    assert list(X.columns) == ["y", "x"]            # ordre = feature_names_in_ du modèle


def test_predict_with_given_model():
    model = _model()
    model.predict.return_value = np.array([55.04, 400.0])
    with patch.object(I, "_prepare", return_value="X"):
        out = I.predict([{"a": 1}, {"a": 2}], model, SCHEMA)
    model.predict.assert_called_once_with("X")
    assert out["conso_kwh_m2_an"].tolist() == [55.0, 400.0]
    assert out["classe"].tolist() == ["A", "F"]


def test_predict_loads_model_when_not_given():
    model = _model()
    model.predict.return_value = np.array([200.0])
    with patch.object(I, "load", return_value=(model, SCHEMA)) as ld, \
         patch.object(I, "_prepare", return_value="X"):
        out = I.predict([{"a": 1}])
    ld.assert_called_once()
    assert out["classe"].tolist() == ["D"]


def _explain_model():
    m = MagicMock()
    prep = MagicMock()
    prep.get_feature_names_out.return_value = np.array(
        ["num__besoin_chauffage_m2", "nom__type_batiment_maison", "nom__type_batiment_appartement"])
    prep.transform.return_value = np.zeros((1, 3))
    m.named_steps = {"prep": prep, "model": MagicMock()}
    return m


def test_explain_one_groups_shap_by_original_column_and_sorts():
    explanation = SimpleNamespace(values=np.array([[2.0, -10.0, 4.0]]), base_values=np.array([150.0]))
    explainer = MagicMock(return_value=explanation)
    with patch.object(I.joblib, "load", return_value=np.zeros((5, 3))), \
         patch.object(I.shap, "Explainer", return_value=explainer) as ex, \
         patch.object(I, "_prepare", return_value="X"):
        contrib, base = I.explain_one({"a": 1}, _explain_model(), SCHEMA)
    ex.assert_called_once()
    assert base == 150.0
    assert contrib.to_dict() == {"type_batiment": -6.0, "besoin_chauffage_m2": 2.0}
    assert list(contrib.index) == ["type_batiment", "besoin_chauffage_m2"]  # tri par |valeur| décroissant


def test_explain_one_loads_model_when_not_given():
    explanation = SimpleNamespace(values=np.array([[1.0, 1.0, 1.0]]), base_values=np.array([0.0]))
    with patch.object(I, "load", return_value=(_explain_model(), SCHEMA)) as ld, \
         patch.object(I.joblib, "load", return_value=np.zeros((5, 3))), \
         patch.object(I.shap, "Explainer", return_value=MagicMock(return_value=explanation)), \
         patch.object(I, "_prepare", return_value="X"):
        contrib, _ = I.explain_one({"a": 1})
    ld.assert_called_once()
    assert len(contrib) == 2
