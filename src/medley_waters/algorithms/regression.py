"""Built-in regression algorithms."""
from __future__ import annotations

from ..core import AlgorithmSpec, GpuSupport, Paradigm, register
from ._helpers import scaled_loss, sklearn_style

R = Paradigm.REGRESSION


def _tune():
    from ray import tune

    return tune


register(AlgorithmSpec(
    name="ridge", paradigm=R, family="linear",
    description="L2-regularised linear regression. Fast, interpretable baseline.",
    builder=sklearn_style("sklearn.linear_model.Ridge"),
    default_params={"alpha": 1.0},
    search_space=lambda: {"alpha": _tune().loguniform(1e-3, 1e2)},
    requires=("sklearn",), tags=("baseline", "interpretable"), loss="squared_error",
    needs_scaling=True, accepts_sparse=True,
    gpu=GpuSupport(factory="cuml.linear_model.Ridge", requires=("cuml",)),
))

register(AlgorithmSpec(
    name="elastic_net", paradigm=R, family="linear",
    description="Linear regression with L1+L2 penalties; does feature selection.",
    builder=sklearn_style("sklearn.linear_model.ElasticNet"),
    default_params={"alpha": 0.1, "l1_ratio": 0.5, "max_iter": 5000},
    search_space=lambda: {
        "alpha": _tune().loguniform(1e-4, 10),
        "l1_ratio": _tune().uniform(0.05, 0.95),
    },
    requires=("sklearn",), tags=("sparse", "interpretable"), loss="squared_error",
    needs_scaling=True, accepts_sparse=True,
    gpu=GpuSupport(factory="cuml.linear_model.ElasticNet", requires=("cuml",)),
))

register(AlgorithmSpec(
    name="random_forest", paradigm=R, family="tree-ensemble",
    description="Bagged decision trees. Robust default with little tuning.",
    builder=sklearn_style("sklearn.ensemble.RandomForestRegressor"),
    default_params={"n_estimators": 300, "n_jobs": -1, "random_state": 0},
    search_space=lambda: {
        "max_depth": _tune().choice([None, 8, 16, 32]),
        "min_samples_leaf": _tune().randint(1, 10),
        "max_features": _tune().choice([1.0, "sqrt", 0.5]),
    },
    requires=("sklearn",), loss="squared_error",
    accepts_sparse=True,
    gpu=GpuSupport(factory="cuml.ensemble.RandomForestRegressor", requires=("cuml",)),
))

register(AlgorithmSpec(
    name="hist_gradient_boosting", paradigm=R, family="boosting",
    description="scikit-learn histogram gradient boosting (LightGBM-style), handles NaNs natively.",
    builder=sklearn_style("sklearn.ensemble.HistGradientBoostingRegressor"),
    default_params={"random_state": 0},
    search_space=lambda: {
        "learning_rate": _tune().loguniform(0.01, 0.3),
        "max_leaf_nodes": _tune().randint(15, 127),
        "l2_regularization": _tune().loguniform(1e-6, 1.0),
    },
    requires=("sklearn",), tags=("missing-values",), loss="squared_error",
))

register(AlgorithmSpec(
    name="xgboost", paradigm=R, family="boosting",
    description="XGBoost gradient-boosted trees. Strong tabular performance.",
    builder=sklearn_style("xgboost.XGBRegressor"),
    default_params={"n_estimators": 400, "learning_rate": 0.05, "max_depth": 6,
                    "subsample": 1.0, "colsample_bytree": 1.0, "reg_lambda": 1.0,
                    "tree_method": "hist"},
    search_space=lambda: {
        "learning_rate": _tune().loguniform(0.01, 0.3),
        "max_depth": _tune().randint(3, 10),
        "subsample": _tune().uniform(0.6, 1.0),
        "colsample_bytree": _tune().uniform(0.6, 1.0),
        "reg_lambda": _tune().loguniform(1e-3, 10),
    },
    requires=("xgboost",), early_stopping="xgboost", threads_param="n_jobs", tags=("missing-values", "gpu"), loss="squared_error",
    accepts_sparse=True, distributed=True,
    gpu=GpuSupport(params={"device": "cuda"}),
))

register(AlgorithmSpec(
    name="lightgbm", paradigm=R, family="boosting",
    description="LightGBM leaf-wise boosting. Fast on large tabular data.",
    builder=sklearn_style("lightgbm.LGBMRegressor"),
    default_params={"n_estimators": 400, "learning_rate": 0.05, "num_leaves": 31,
                    "min_child_samples": 20, "subsample": 1.0, "subsample_freq": 1,
                    "colsample_bytree": 1.0, "verbose": -1},
    search_space=lambda: {
        "learning_rate": _tune().loguniform(0.01, 0.3),
        "num_leaves": _tune().randint(15, 255),
        "min_child_samples": _tune().randint(5, 100),
        "subsample": _tune().uniform(0.6, 1.0),
        "colsample_bytree": _tune().uniform(0.6, 1.0),
    },
    requires=("lightgbm",), early_stopping="lightgbm", threads_param="n_jobs", tags=("missing-values", "large-data"), loss="squared_error",
    accepts_sparse=True,
    gpu=GpuSupport(params={"device_type": "gpu"}),  # needs a GPU build; falls back to CPU (H-4)
))

register(AlgorithmSpec(
    name="catboost", paradigm=R, family="boosting",
    description="CatBoost ordered boosting. Best native handling of categorical features.",
    builder=sklearn_style("catboost.CatBoostRegressor"),
    default_params={"iterations": 500, "learning_rate": 0.05, "depth": 6, "l2_leaf_reg": 3.0,
                    "verbose": False, "allow_writing_files": False},
    search_space=lambda: {
        "learning_rate": _tune().loguniform(0.01, 0.3),
        "depth": _tune().randint(4, 10),
        "l2_leaf_reg": _tune().loguniform(1, 10),
    },
    requires=("catboost",), early_stopping="catboost", threads_param="thread_count",
    native_categorical=True, tags=("categorical",), loss="squared_error",
    gpu=GpuSupport(params={"task_type": "GPU"}),
))

register(AlgorithmSpec(
    name="svr", paradigm=R, family="kernel",
    description="Support vector regression (RBF kernel). Good on small, smooth problems.",
    builder=sklearn_style("sklearn.svm.SVR"),
    default_params={"C": 1.0},
    search_space=lambda: {"C": _tune().loguniform(1e-2, 1e3), "epsilon": _tune().loguniform(1e-3, 1)},
    requires=("sklearn",), loss="epsilon_insensitive",
    needs_scaling=True, accepts_sparse=True,
    gpu=GpuSupport(factory="cuml.svm.SVR", requires=("cuml",)),
))

register(AlgorithmSpec(
    name="mlp", paradigm=R, family="neural",
    description="Feed-forward neural net (scikit-learn). Placeholder until the torch tabular models land.",
    builder=sklearn_style("sklearn.neural_network.MLPRegressor"),
    default_params={"hidden_layer_sizes": (128, 64), "max_iter": 500, "early_stopping": True,
                    "random_state": 0},
    search_space=lambda: {
        "alpha": _tune().loguniform(1e-6, 1e-2),
        "learning_rate_init": _tune().loguniform(1e-4, 1e-2),
    },
    requires=("sklearn",), loss="squared_error",
    needs_scaling=True, accepts_sparse=True,
))


# ---- loss variants (SPEC G) --------------------------------------------------
# Same models, other losses. `auto_train` adds them to the comparison only when the
# target's shape calls for them (G-1); anyone can pick them by name.

def _xgb_space():
    return {
        "learning_rate": _tune().loguniform(0.01, 0.3),
        "max_depth": _tune().randint(3, 10),
        "subsample": _tune().uniform(0.6, 1.0),
        "colsample_bytree": _tune().uniform(0.6, 1.0),
        "reg_lambda": _tune().loguniform(1e-3, 10),
    }


def _lgbm_space():
    return {
        "learning_rate": _tune().loguniform(0.01, 0.3),
        "num_leaves": _tune().randint(15, 255),
        "min_child_samples": _tune().randint(5, 100),
        "subsample": _tune().uniform(0.6, 1.0),
        "colsample_bytree": _tune().uniform(0.6, 1.0),
    }


_XGB = {"n_estimators": 400, "learning_rate": 0.05, "max_depth": 6, "subsample": 1.0,
        "colsample_bytree": 1.0, "reg_lambda": 1.0, "tree_method": "hist"}
_LGBM = {"n_estimators": 400, "learning_rate": 0.05, "num_leaves": 31, "min_child_samples": 20,
         "subsample": 1.0, "subsample_freq": 1, "colsample_bytree": 1.0, "verbose": -1}

register(AlgorithmSpec(
    name="lightgbm_tweedie", paradigm=R, family="boosting",
    description="LightGBM with Tweedie loss (log link). For non-negative targets with many "
                "zeros: claims, clicks, sales. Never predicts below 0. Needs targets >= 0.",
    builder=sklearn_style("lightgbm.LGBMRegressor"),
    default_params={**_LGBM, "objective": "tweedie", "tweedie_variance_power": 1.5},
    search_space=lambda: {**_lgbm_space(), "tweedie_variance_power": _tune().uniform(1.1, 1.9)},
    requires=("lightgbm",), early_stopping="lightgbm", threads_param="n_jobs", tags=("missing-values", "zero-inflated", "non-negative"), loss="tweedie",
    accepts_sparse=True,
    gpu=GpuSupport(params={"device_type": "gpu"}),
))

register(AlgorithmSpec(
    name="xgboost_tweedie", paradigm=R, family="boosting",
    description="XGBoost with Tweedie loss (log link). For non-negative targets with many "
                "zeros. Never predicts below 0. Needs targets >= 0.",
    builder=sklearn_style("xgboost.XGBRegressor"),
    default_params={**_XGB, "objective": "reg:tweedie", "tweedie_variance_power": 1.5},
    search_space=lambda: {**_xgb_space(), "tweedie_variance_power": _tune().uniform(1.1, 1.9)},
    requires=("xgboost",), early_stopping="xgboost", threads_param="n_jobs", tags=("missing-values", "zero-inflated", "non-negative", "gpu"),
    loss="tweedie", accepts_sparse=True,
    gpu=GpuSupport(params={"device": "cuda"}),
))

register(AlgorithmSpec(
    name="lightgbm_huber", paradigm=R, family="boosting",
    description="LightGBM with Huber loss: squared error for the bulk, absolute error for "
                "outliers, so a few extreme rows cannot drag the fit. Delta set from the data.",
    builder=scaled_loss("lightgbm.LGBMRegressor", "alpha"),
    default_params={**_LGBM, "objective": "huber", "alpha": "auto"},
    search_space=_lgbm_space,
    requires=("lightgbm",), early_stopping="lightgbm", threads_param="n_jobs", tags=("missing-values", "robust", "outliers"), loss="huber",
    accepts_sparse=True,
    gpu=GpuSupport(params={"device_type": "gpu"}),
))

register(AlgorithmSpec(
    name="xgboost_huber", paradigm=R, family="boosting",
    description="XGBoost with pseudo-Huber loss: robust to a few extreme target values. "
                "Slope set from the data.",
    builder=scaled_loss("xgboost.XGBRegressor", "huber_slope"),
    default_params={**_XGB, "objective": "reg:pseudohubererror", "huber_slope": "auto"},
    search_space=_xgb_space,
    requires=("xgboost",), early_stopping="xgboost", threads_param="n_jobs", tags=("missing-values", "robust", "outliers", "gpu"), loss="huber",
    accepts_sparse=True,
    gpu=GpuSupport(params={"device": "cuda"}),
))
