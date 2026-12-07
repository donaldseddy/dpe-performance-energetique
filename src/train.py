import json
import logging

import joblib
import matplotlib
import mlflow
import numpy as np
import pandas as pd
import shap
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import (mean_absolute_error, mean_absolute_percentage_error,
                             mean_squared_error, median_absolute_error, r2_score)
from sklearn.model_selection import (GridSearchCV, KFold, RandomizedSearchCV,
                                     cross_validate, train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

import config as C
from src.features import orig_col

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

log = logging.getLogger(__name__)
CV_SCORING = {"mae": "neg_mean_absolute_error", "rmse": "neg_root_mean_squared_error", "r2": "r2"}


def class_idx(v):
    return np.digitize(np.asarray(v, dtype=float), C.CLASS_BINS, right=True)  # 0=A ... 6=G


def scores(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    ct, cp = class_idx(y), class_idx(p)
    pt, pp = ct >= 5, cp >= 5  # passoires F/G
    rel = np.abs(p - y) / y
    tp = (pt & pp).sum()
    return {"mae": mean_absolute_error(y, p), "rmse": mean_squared_error(y, p) ** 0.5,
            "medae": median_absolute_error(y, p), "mape_pct": mean_absolute_percentage_error(y, p) * 100,
            "r2": r2_score(y, p), "same_class": float(np.mean(ct == cp)),
            "within_1_class": float(np.mean(np.abs(ct - cp) <= 1)),
            "passoire_recall": float(tp / max(pt.sum(), 1)), "passoire_precision": float(tp / max(pp.sum(), 1)),
            "rel_err_lt10": float(np.mean(rel < .1)), "rel_err_lt20": float(np.mean(rel < .2))}


def preprocessor(num):
    return ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median", add_indicator=True)),
                          ("sc", StandardScaler())]), num),
        ("ord", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("enc", OrdinalEncoder(categories=list(C.ORDINALES.values()),
                                                 handle_unknown="use_encoded_value", unknown_value=-1)),
                          ("sc", StandardScaler())]), list(C.ORDINALES)),
        ("nom", Pipeline([("imp", SimpleImputer(strategy="constant", fill_value="inconnu")),
                          ("ohe", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=30,
                                                sparse_output=False))]), C.NOMINALES),
    ])


def make_pipe(est, num, log_y=False):
    if log_y:
        est = TransformedTargetRegressor(est, func=np.log, inverse_func=np.exp)
    return Pipeline([("prep", preprocessor(num)), ("model", est)])


def six_models():
    return {
        "dummy": (DummyRegressor(), False),
        "lineaire": (LinearRegression(), False),
        "ridge_logy": (Ridge(alpha=1.0), True),
        "random_forest": (RandomForestRegressor(n_estimators=200, min_samples_leaf=2, n_jobs=-1,
                                                random_state=C.SEED), False),
        "histgb": (HistGradientBoostingRegressor(random_state=C.SEED), False),
        "histgb_logy": (HistGradientBoostingRegressor(random_state=C.SEED), True),
    }


def explain(best, Xtr, Xte):
    prep, mdl = best.named_steps["prep"], best.named_steps["model"]
    names = prep.get_feature_names_out()
    bg = prep.transform(Xtr.sample(min(100, len(Xtr)), random_state=1))
    joblib.dump(bg, C.MODELS / "background.joblib")
    Xs = prep.transform(Xte.sample(min(C.SHAP_SAMPLE, len(Xte)), random_state=C.SEED))
    sv = shap.Explainer(mdl.predict, bg, feature_names=names)(Xs).values  # en kWh/m²/an
    plt.figure()
    shap.summary_plot(sv, Xs, feature_names=names, show=False, max_display=20)
    plt.tight_layout(); plt.savefig(C.REPORTS / "shap_summary.png", dpi=130); plt.close()
    imp = pd.Series(np.abs(sv).mean(0), index=names).sort_values(ascending=False)
    imp.to_csv(C.REPORTS / "shap_importance_features.csv", header=["mean_abs_shap"])
    grp = imp.groupby([orig_col(n) for n in imp.index]).sum().sort_values(ascending=False)
    grp.to_csv(C.REPORTS / "shap_importance.csv", header=["mean_abs_shap"])
    return grp


def report_best(best, Xte, yte):
    p = best.predict(Xte)
    res = yte.values - p
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    ax[0].scatter(yte, p, s=5, alpha=.25); ax[0].plot([0, 900], [0, 900], "r--")
    ax[0].set(xlim=(0, 900), ylim=(0, 900), xlabel="réel", ylabel="prédit", title="Prédit vs réel")
    ax[1].scatter(p, res, s=5, alpha=.25); ax[1].axhline(0, color="r")
    ax[1].set(xlabel="prédit", ylabel="résidu", title="Résidus", ylim=(-400, 400))
    plt.tight_layout(); plt.savefig(C.REPORTS / "residus.png", dpi=120); plt.close()
    cls = pd.Series(class_idx(yte)).map(dict(enumerate("ABCDEFG")))
    t = pd.DataFrame({"classe": cls.values, "res": res, "abs": np.abs(res), "rel": np.abs(res) / yte.values})
    by = t.groupby("classe").agg(n=("res", "size"), biais_moyen=("res", "mean"), mae=("abs", "mean"),
                                 mae_rel_pct=("rel", lambda s: s.mean() * 100)).round(1)
    by.to_csv(C.REPORTS / "par_classe.csv")
    return by


def build_schema(clean_df, num, best_name):
    inputs = [c for c in clean_df.columns if c not in C.NON_INPUTS]
    d = clean_df[inputs]
    num_in = [c for c in inputs if pd.api.types.is_numeric_dtype(d[c])]
    schema = {
        "best_model": best_name, "input_features": inputs, "numeric_model_features": num,
        "num": {c: {"min": float(d[c].min()), "median": float(d[c].median()), "max": float(d[c].max())}
                for c in num_in},
        "cat": {c: d[c].dropna().astype(str).value_counts().head(40).index.tolist()
                for c in inputs if c not in num_in},
    }
    (C.MODELS / "schema.json").write_text(json.dumps(schema, ensure_ascii=False, indent=2))
    return schema


def train(tune=True, n_iter=C.N_ITER_TUNE):
    raw = pd.read_csv(C.RAW / "dpe_raw.csv", low_memory=False)
    clean_df = pd.read_parquet(C.PROC / "clean.parquet")
    feat = pd.read_parquet(C.PROC / "features.parquet")
    for c in feat.select_dtypes(exclude="number"):
        feat[c] = feat[c].astype("object").where(feat[c].notna(), np.nan)

    y, X = feat[C.TARGET], feat.drop(columns=[C.TARGET])
    num = [c for c in X.columns if c not in C.ORDINALES and c not in C.NOMINALES]
    strat = pd.qcut(y, 10, labels=False)  # stratification par déciles de la cible
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=C.TEST_SIZE, random_state=C.SEED, stratify=strat)
    cv = KFold(C.CV_FOLDS, shuffle=True, random_state=C.SEED)

    mlflow.set_tracking_uri(C.MLFLOW_URI)
    mlflow.set_experiment(C.EXPERIMENT)
    rows, fitted = {}, {}

    with mlflow.start_run(run_name="training") as parent:
        mlflow.log_params({"n_train": len(Xtr), "n_test": len(Xte), "n_features": X.shape[1], "tune": tune})

        # --- baseline : données brutes (sans nettoyage), numériques non fuyantes, Ridge ---
        r = raw[raw["type_batiment"].astype(str).str.lower().isin(["maison", "appartement"])].copy()
        r[C.TARGET] = pd.to_numeric(r[C.TARGET], errors="coerce")
        r = r[r[C.TARGET] > 0]  # seul retrait : une cible valide est indispensable (NaN écarté aussi)
        Xr = r.select_dtypes("number").drop(columns=[C.TARGET] + C.FUITE, errors="ignore")
        Xr_tr, Xr_te, yr_tr, yr_te = train_test_split(Xr, r[C.TARGET], test_size=C.TEST_SIZE, random_state=C.SEED)
        for name, est in {"baseline_dummy_brut": DummyRegressor(), "baseline_ridge_brut": Ridge()}.items():
            with mlflow.start_run(run_name=name, nested=True):
                m = scores(yr_te, Pipeline([("imp", SimpleImputer(strategy="median")), ("m", est)])
                           .fit(Xr_tr, yr_tr).predict(Xr_te))
                mlflow.log_metrics({f"test_{k}": v for k, v in m.items()})
                rows[name] = {"cv_mae": np.nan, **{f"test_{k}": v for k, v in m.items()}}

        # --- 6 modèles avec préprocessing (CV 5 plis sur le train + test) ---
        def run_model(name, pipe, cvm=None, params=None):
            with mlflow.start_run(run_name=name, nested=True):
                if cvm is None:
                    s = cross_validate(pipe, Xtr, ytr, cv=cv, scoring=CV_SCORING)
                    cvm = {"cv_mae": -s["test_mae"].mean(), "cv_mae_std": s["test_mae"].std(),
                           "cv_rmse": -s["test_rmse"].mean(), "cv_r2": s["test_r2"].mean()}
                    pipe.fit(Xtr, ytr)
                m = scores(yte, pipe.predict(Xte))
                mlflow.log_params(params or {})
                mlflow.log_metrics({**cvm, **{f"test_{k}": v for k, v in m.items()}})
                rows[name] = {**cvm, **{f"test_{k}": v for k, v in m.items()}}
                fitted[name] = pipe
                log.info("%-16s CV MAE %.2f | test MAE %.2f | R² %.3f", name, cvm["cv_mae"], m["mae"], m["r2"])

        for name, (est, logy) in six_models().items():
            run_model(name, make_pipe(est, num, logy), params={"log_y": logy})

        # --- optimisation (Ridge grid, HistGB randomized) ---
        if tune:
            gs = GridSearchCV(make_pipe(Ridge(), num, True),
                              {"model__regressor__alpha": [0.01, 0.1, 1, 10, 100, 1000]},
                              scoring=CV_SCORING["mae"], cv=cv, n_jobs=-1).fit(Xtr, ytr)
            run_model("ridge_opt", gs.best_estimator_, {"cv_mae": -gs.best_score_},
                      {k.split("__")[-1]: v for k, v in gs.best_params_.items()})
            dist = {"model__regressor__learning_rate": [0.03, 0.05, 0.08, 0.1, 0.15],
                    "model__regressor__max_iter": [300, 500, 800, 1200],
                    "model__regressor__max_leaf_nodes": [15, 31, 63, 127],
                    "model__regressor__min_samples_leaf": [10, 20, 40, 80],
                    "model__regressor__l2_regularization": [0.0, 0.1, 1.0, 5.0],
                    "model__regressor__max_features": [0.5, 0.8, 1.0]}
            rs = RandomizedSearchCV(make_pipe(HistGradientBoostingRegressor(random_state=C.SEED), num, True),
                                    dist, n_iter=n_iter, scoring=CV_SCORING["mae"], cv=cv,
                                    random_state=C.SEED, n_jobs=-1).fit(Xtr, ytr)
            run_model("histgb_opt", rs.best_estimator_, {"cv_mae": -rs.best_score_},
                      {k.split("__")[-1]: v for k, v in rs.best_params_.items()})

        # --- meilleur modèle (sélection sur la CV, pas sur le test) ---
        best_name = min(fitted, key=lambda k: rows[k]["cv_mae"])
        best = fitted[best_name]
        mlflow.set_tag("best_model", best_name)
        mlflow.log_metrics({f"final_{k}": v for k, v in rows[best_name].items() if k.startswith("test_")})
        grp = explain(best, Xtr, Xte)
        by = report_best(best, Xte, yte)
        table = pd.DataFrame(rows).T.sort_values("test_mae")
        table.to_csv(C.REPORTS / "metrics.csv")
        for f in ["shap_summary.png", "shap_importance.csv", "residus.png", "par_classe.csv", "metrics.csv"]:
            mlflow.log_artifact(str(C.REPORTS / f))
        mlflow.sklearn.log_model(best, artifact_path="model", serialization_format="cloudpickle")

    joblib.dump(best, C.MODELS / "best_model.joblib")
    build_schema(clean_df, num, best_name)
    log.info("Meilleur modèle : %s | top SHAP : %s", best_name, list(grp.index[:5]))
    return table