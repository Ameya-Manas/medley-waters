"""Built-in regression algorithms."""
from __future__ import annotations

from ..core import AlgorithmSpec, GpuSupport, Paradigm, register
from ._helpers import sklearn_style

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
    requires=("sklearn",), tags=("baseline", "interpretable"),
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
    requires=("sklearn",), tags=("sparse", "interpretable"),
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
    requires=("sklearn",),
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
    requires=("sklearn",), tags=("missing-values",),
))

register(AlgorithmSpec(
    name="xgboost", paradigm=R, family="boosting",
    description="XGBoost gradient-boosted trees. Strong tabular performance.",
    builder=sklearn_style("xgboost.XGBRegressor"),
    default_params={"n_estimators": 400, "learning_rate": 0.05, "max_depth": 6,
                    "tree_method": "hist", "n_jobs": 1},
    search_space=lambda: {
        "learning_rate": _tune().loguniform(0.01, 0.3),
        "max_depth": _tune().randint(3, 10),
        "subsample": _tune().uniform(0.6, 1.0),
        "colsample_bytree": _tune().uniform(0.6, 1.0),
        "reg_lambda": _tune().loguniform(1e-3, 10),
    },
    requires=("xgboost",), tags=("missing-values", "gpu"),
    accepts_sparse=True, distributed=True,
    gpu=GpuSupport(params={"device": "cuda"}),
))

register(AlgorithmSpec(
    name="lightgbm", paradigm=R, family="boosting",
    description="LightGBM leaf-wise boosting. Fast on large tabular data.",
    builder=sklearn_style("lightgbm.LGBMRegressor"),
    default_params={"n_estimators": 400, "learning_rate": 0.05, "n_jobs": 1, "verbose": -1},
    search_space=lambda: {
        "learning_rate": _tune().loguniform(0.01, 0.3),
        "num_leaves": _tune().randint(15, 255),
        "min_child_samples": _tune().randint(5, 100),
        "subsample": _tune().uniform(0.6, 1.0),
        "colsample_bytree": _tune().uniform(0.6, 1.0),
    },
    requires=("lightgbm",), tags=("missing-values", "large-data"),
    accepts_sparse=True,
    gpu=GpuSupport(params={"device_type": "gpu"}),  # needs a GPU build; falls back to CPU (H-4)
))

register(AlgorithmSpec(
    name="catboost", paradigm=R, family="boosting",
    description="CatBoost ordered boosting. Best native handling of categorical features.",
    builder=sklearn_style("catboost.CatBoostRegressor"),
    default_params={"iterations": 500, "learning_rate": 0.05, "verbose": False, "thread_count": 1},
    search_space=lambda: {
        "learning_rate": _tune().loguniform(0.01, 0.3),
        "depth": _tune().randint(4, 10),
        "l2_leaf_reg": _tune().loguniform(1, 10),
    },
    requires=("catboost",), tags=("categorical",),
    gpu=GpuSupport(params={"task_type": "GPU"}),
))

register(AlgorithmSpec(
    name="svr", paradigm=R, family="kernel",
    description="Support vector regression (RBF kernel). Good on small, smooth problems.",
    builder=sklearn_style("sklearn.svm.SVR"),
    default_params={"C": 1.0},
    search_space=lambda: {"C": _tune().loguniform(1e-2, 1e3), "epsilon": _tune().loguniform(1e-3, 1)},
    requires=("sklearn",),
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
    requires=("sklearn",),
    needs_scaling=True, accepts_sparse=True,
))
