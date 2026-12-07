import json

import joblib
import numpy as np
import pandas as pd
import shap

import config as C
from src.features import orig_col, transform


def load():
    return joblib.load(C.MODELS / "best_model.joblib"), json.loads((C.MODELS / "schema.json").read_text())


def energy_class(v):
    return "ABCDEFG"[int(np.digitize(v, C.CLASS_BINS, right=True))]


def _prepare(records, model, schema):
    """records : liste de dicts de colonnes brutes (schema['input_features'])."""
    df = pd.DataFrame(records).reindex(columns=schema["input_features"])
    X = transform(df)
    return X[[c for c in model.named_steps["prep"].feature_names_in_]]


def predict(records, model=None, schema=None):
    if model is None:
        model, schema = load()
    pred = model.predict(_prepare(records, model, schema))
    return pd.DataFrame({"conso_kwh_m2_an": np.round(pred, 1), "classe": [energy_class(p) for p in pred]})


def explain_one(record, model=None, schema=None):
    """Contribution SHAP (kWh/m²/an) de chaque variable pour UNE prédiction."""
    if model is None:
        model, schema = load()
    prep, mdl = model.named_steps["prep"], model.named_steps["model"]
    names = prep.get_feature_names_out()
    bg = joblib.load(C.MODELS / "background.joblib")
    ex = shap.Explainer(mdl.predict, bg, feature_names=names)(prep.transform(_prepare([record], model, schema)))
    s = pd.Series(ex.values[0], index=names)
    s = s.groupby([orig_col(n) for n in s.index]).sum()
    return s.reindex(s.abs().sort_values(ascending=False).index), float(ex.base_values[0])
