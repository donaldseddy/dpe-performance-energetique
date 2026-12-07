import json
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import Ridge

import config as C
from src import train as T
from tests.helpers import make_clean, make_features, make_raw

NUM = ["surface_habitable_logement", "besoin_chauffage_m2", "ubat_w_par_m2_k"]


# ---------------- fonctions pures ----------------
def test_class_idx_boundaries():
    assert T.class_idx([70, 71, 110, 330, 331, 420, 421]).tolist() == [0, 1, 1, 4, 5, 5, 6]


def test_scores_known_values():
    s = T.scores([50, 200, 400], [52, 190, 300])
    assert s["mae"] == pytest.approx(112 / 3)
    assert s["rmse"] == pytest.approx(np.sqrt(10104 / 3))
    assert s["medae"] == pytest.approx(10)
    assert s["mape_pct"] == pytest.approx(100 * (0.04 + 0.05 + 0.25) / 3)
    assert s["same_class"] == pytest.approx(2 / 3)
    assert s["within_1_class"] == pytest.approx(1.0)
    assert s["passoire_recall"] == 0 and s["passoire_precision"] == 0
    assert s["rel_err_lt10"] == pytest.approx(2 / 3) and s["rel_err_lt20"] == pytest.approx(2 / 3)


def test_scores_perfect_prediction():
    y = [50, 200, 400, 450]
    s = T.scores(y, y)
    assert s["mae"] == 0 and s["r2"] == 1
    assert s["same_class"] == 1 and s["passoire_recall"] == 1 and s["passoire_precision"] == 1
    assert s["rel_err_lt10"] == 1


def test_scores_without_any_passoire_does_not_divide_by_zero():
    s = T.scores([50, 60], [55, 65])
    assert s["passoire_recall"] == 0 and s["passoire_precision"] == 0


def test_scores_accepts_pandas_series():
    assert T.scores(pd.Series([100.0, 200.0]), pd.Series([110.0, 190.0]))["mae"] == pytest.approx(10)


# ---------------- construction des pipelines ----------------
def test_preprocessor_structure_and_robustness():
    df = make_features().drop(columns=[C.TARGET])
    prep = T.preprocessor(NUM)
    assert isinstance(prep, ColumnTransformer)
    assert [name for name, *_ in prep.transformers] == ["num", "ord", "nom"]
    Xt = prep.fit_transform(df)
    assert not np.isnan(Xt).any()  # NaN imputés
    assert "num__missingindicator_besoin_chauffage_m2" in prep.get_feature_names_out()
    new = df.iloc[[0]].copy()
    new["type_batiment"], new["periode_construction"] = "inconnu", "jamais"
    assert prep.transform(new).shape[0] == 1  # modalités inconnues tolérées


@pytest.mark.parametrize("log_y", [True, False])
def test_make_pipe_wraps_target_only_when_log_y(log_y):
    pipe = T.make_pipe(Ridge(), NUM, log_y)
    assert list(pipe.named_steps) == ["prep", "model"]
    assert isinstance(pipe.named_steps["model"], TransformedTargetRegressor) is log_y


def test_six_models_catalogue():
    models = T.six_models()
    assert list(models) == ["dummy", "lineaire", "ridge_logy", "random_forest", "histgb", "histgb_logy"]
    assert {k for k, (_, log_y) in models.items() if log_y} == {"ridge_logy", "histgb_logy"}


# ---------------- explain ----------------
def _fitted_like(n_features=2):
    best = MagicMock()
    prep = MagicMock()
    prep.get_feature_names_out.return_value = np.array(["num__a", "nom__type_batiment_maison"][:n_features])
    prep.transform.side_effect = lambda X: np.ones((len(X), n_features))
    best.named_steps = {"prep": prep, "model": MagicMock()}
    return best


def test_explain_saves_outputs_and_ranks_columns():
    Xtr = pd.DataFrame({"a": range(10)})
    Xte = pd.DataFrame({"a": range(5)})
    vals = np.array([[1.0, -3.0]] * 5)
    shap_mock = MagicMock()
    shap_mock.Explainer.return_value = MagicMock(return_value=SimpleNamespace(values=vals))
    with patch.object(T, "shap", shap_mock), patch.object(T, "plt") as plt, \
         patch.object(T.joblib, "dump") as dump:
        grp = T.explain(_fitted_like(), Xtr, Xte)
    assert grp.to_dict() == {"type_batiment": 3.0, "a": 1.0}
    assert list(grp.index) == ["type_batiment", "a"]
    assert dump.call_args.args[1] == C.MODELS / "background.joblib"
    shap_mock.summary_plot.assert_called_once()
    assert plt.savefig.call_args.args[0] == C.REPORTS / "shap_summary.png"
    assert (C.REPORTS / "shap_importance.csv").exists()
    assert (C.REPORTS / "shap_importance_features.csv").exists()


# ---------------- report_best ----------------
def test_report_best_error_by_class():
    yte = pd.Series([50.0, 60.0, 200.0, 400.0])
    best = MagicMock()
    best.predict.return_value = np.array([55.0, 65.0, 190.0, 380.0])
    plt_mock = MagicMock()
    plt_mock.subplots.return_value = (MagicMock(), [MagicMock(), MagicMock()])
    with patch.object(T, "plt", plt_mock):
        by = T.report_best(best, pd.DataFrame({"a": range(4)}), yte)
    assert by.index.tolist() == ["A", "D", "F"]
    assert by.loc["A", "n"] == 2 and by.loc["A", "mae"] == 5.0
    assert by.loc["F", "biais_moyen"] == 20.0
    assert plt_mock.savefig.call_args.args[0] == C.REPORTS / "residus.png"
    assert (C.REPORTS / "par_classe.csv").exists()


# ---------------- build_schema ----------------
def test_build_schema_describes_inputs_and_writes_json():
    clean_df = make_clean(10)
    schema = T.build_schema(clean_df, NUM, "histgb_opt")
    assert schema["best_model"] == "histgb_opt"
    assert schema["numeric_model_features"] == NUM
    assert not set(C.NON_INPUTS) & set(schema["input_features"])
    s = schema["num"]["surface_habitable_logement"]
    assert s["min"] <= s["median"] <= s["max"]
    assert set(schema["cat"]["type_batiment"]) == {"maison", "appartement"}
    assert "surface_habitable_logement" not in schema["cat"]
    assert json.loads((C.MODELS / "schema.json").read_text()) == schema


# ---------------- train (orchestration, tout le lourd est mocké) ----------------
CV_RESULTS = [
    {"test_mae": -np.array([76.0, 77.0]), "test_rmse": -np.array([99.0, 98.0]), "test_r2": np.array([0.0, 0.0])},
    {"test_mae": -np.array([26.0, 27.0]), "test_rmse": -np.array([39.0, 40.0]), "test_r2": np.array([0.8, 0.8])},
]


def _search(best_score):
    est = MagicMock()
    est.predict.side_effect = lambda X: np.full(len(X), 150.0)
    search = MagicMock()
    search.fit.return_value = SimpleNamespace(best_estimator_=est, best_score_=best_score,
                                              best_params_={"model__regressor__alpha": 1})
    return MagicMock(return_value=search)


@pytest.fixture
def env():
    raw = make_raw(120, seed=1)
    raw.loc[:3, C.TARGET] = np.nan  # régression : cibles NaN dans le brut
    clean_df, feat = make_clean(30), make_features(120)
    light = {"dummy": (DummyRegressor(), False), "ridge_logy": (Ridge(), True)}
    with patch.object(T.pd, "read_csv", return_value=raw), \
         patch.object(T.pd, "read_parquet", side_effect=[clean_df, feat]), \
         patch.object(T, "mlflow") as ml, \
         patch.object(T, "cross_validate", side_effect=CV_RESULTS), \
         patch.object(T, "six_models", return_value=light), \
         patch.object(T, "GridSearchCV", _search(-26.5)) as gs, \
         patch.object(T, "RandomizedSearchCV", _search(-18.1)) as rs, \
         patch.object(T, "explain", return_value=pd.Series([1.0], index=["f"])) as ex, \
         patch.object(T, "report_best") as rb, \
         patch.object(T, "build_schema") as bs, \
         patch.object(T.joblib, "dump") as dump:
        yield SimpleNamespace(ml=ml, gs=gs, rs=rs, explain=ex, report=rb, schema=bs, dump=dump, clean=clean_df)


def test_train_with_tuning_selects_best_on_cv(env):
    table = T.train(tune=True, n_iter=4)
    assert set(table.index) == {"baseline_dummy_brut", "baseline_ridge_brut", "dummy", "ridge_logy",
                                "ridge_opt", "histgb_opt"}
    assert table["test_mae"].is_monotonic_increasing  # trié par MAE test
    env.ml.set_tag.assert_called_once_with("best_model", "histgb_opt")
    assert env.rs.call_args.kwargs["n_iter"] == 4
    env.gs.assert_called_once()
    env.explain.assert_called_once()
    env.report.assert_called_once()
    env.ml.sklearn.log_model.assert_called_once()
    assert env.ml.log_artifact.call_count == 5
    assert env.dump.call_args.args[1] == C.MODELS / "best_model.joblib"
    assert (C.REPORTS / "metrics.csv").exists()


def test_train_passes_schema_the_numeric_features_and_best_name(env):
    T.train(tune=True)
    clean_df, num, best_name = env.schema.call_args.args
    assert clean_df is env.clean
    assert best_name == "histgb_opt"
    assert C.TARGET not in num and "besoin_chauffage_m2" in num
    assert not set(num) & (set(C.ORDINALES) | set(C.NOMINALES))


def test_train_without_tuning_skips_searches(env):
    table = T.train(tune=False)
    env.gs.assert_not_called()
    env.rs.assert_not_called()
    assert {"ridge_opt", "histgb_opt"}.isdisjoint(table.index)
    env.ml.set_tag.assert_called_once_with("best_model", "ridge_logy")  # meilleure MAE CV (26 < 76)


def test_train_configures_mlflow_and_nested_runs(env):
    T.train(tune=False)
    env.ml.set_tracking_uri.assert_called_once_with(C.MLFLOW_URI)
    env.ml.set_experiment.assert_called_once_with(C.EXPERIMENT)
    nested = [c for c in env.ml.start_run.call_args_list if c.kwargs.get("nested")]
    assert len(nested) == 4  # 2 baselines brutes + 2 modèles


def test_train_raw_baseline_ignores_missing_target(env):
    """Régression : la cible brute contient des NaN, le baseline ne doit pas planter."""
    table = T.train(tune=False)
    assert np.isfinite(table.loc["baseline_ridge_brut", "test_mae"])
    assert np.isnan(table.loc["baseline_ridge_brut", "cv_mae"])
