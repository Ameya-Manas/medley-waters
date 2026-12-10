"""Built-in classification algorithms."""
from __future__ import annotations

from ..core import AlgorithmSpec, GpuSupport, Paradigm, register
from ._helpers import sklearn_style

C = Paradigm.CLASSIFICATION


def _tune():
    from ray import tune

    return tune


register(AlgorithmSpec(
    name="logistic_regression", paradigm=C, family="linear",
    description="Regularised logistic regression. Calibrated, interpretable baseline.",
    builder=sklearn_style("sklearn.linear_model.LogisticRegression"),
    default_params={"C": 1.0, "max_iter": 2000},
    search_space=lambda: {"C": _tune().loguniform(1e-3, 1e2)},
    requires=("sklearn",), tags=("baseline", "interpretable"),
    needs_scaling=True, accepts_sparse=True,
    gpu=GpuSupport(factory="cuml.linear_model.LogisticRegression", requires=("cuml",)),
))

register(AlgorithmSpec(
    name="random_forest", paradigm=C, family="tree-ensemble",
    description="Bagged decision trees. Robust default with little tuning.",
    builder=sklearn_style("sklearn.ensemble.RandomForestClassifier"),
    default_params={"n_estimators": 300, "n_jobs": -1, "random_state": 0},
    search_space=lambda: {
        "max_depth": _tune().choice([None, 8, 16, 32]),
        "min_samples_leaf": _tune().randint(1, 10),
        "class_weight": _tune().choice([None, "balanced"]),
    },
    requires=("sklearn",),
    accepts_sparse=True,
    gpu=GpuSupport(factory="cuml.ensemble.RandomForestClassifier", requires=("cuml",)),
    native_multilabel=True,
))

register(AlgorithmSpec(
    name="hist_gradient_boosting", paradigm=C, family="boosting",
    description="scikit-learn histogram gradient boosting, handles NaNs natively.",
    builder=sklearn_style("sklearn.ensemble.HistGradientBoostingClassifier"),
    default_params={"random_state": 0},
    search_space=lambda: {
        "learning_rate": _tune().loguniform(0.01, 0.3),
        "max_leaf_nodes": _tune().randint(15, 127),
        "l2_regularization": _tune().loguniform(1e-6, 1.0),
    },
    requires=("sklearn",), tags=("missing-values",),
))

register(AlgorithmSpec(
    name="xgboost", paradigm=C, family="boosting",
    description="XGBoost gradient-boosted trees. Strong tabular performance.",
    builder=sklearn_style("xgboost.XGBClassifier"),
    default_params={"n_estimators": 400, "learning_rate": 0.05, "max_depth": 6,
                    "subsample": 1.0, "colsample_bytree": 1.0, "reg_lambda": 1.0,
                    "tree_method": "hist"},
    search_space=lambda: {
        "learning_rate": _tune().loguniform(0.01, 0.3),
        "max_depth": _tune().randint(3, 10),
        "subsample": _tune().uniform(0.6, 1.0),
        "colsample_bytree": _tune().uniform(0.6, 1.0),
    },
    requires=("xgboost",), early_stopping="xgboost", threads_param="n_jobs", tags=("missing-values", "gpu"),
    accepts_sparse=True, distributed=True,
    gpu=GpuSupport(params={"device": "cuda"}),
    native_multilabel=True,
))

register(AlgorithmSpec(
    name="lightgbm", paradigm=C, family="boosting",
    description="LightGBM leaf-wise boosting. Fast on large tabular data.",
    builder=sklearn_style("lightgbm.LGBMClassifier"),
    default_params={"n_estimators": 400, "learning_rate": 0.05, "num_leaves": 31,
                    "min_child_samples": 20, "subsample": 1.0, "subsample_freq": 1,
                    "colsample_bytree": 1.0, "verbose": -1},
    search_space=lambda: {
        "learning_rate": _tune().loguniform(0.01, 0.3),
        "num_leaves": _tune().randint(15, 255),
        "min_child_samples": _tune().randint(5, 100),
        "colsample_bytree": _tune().uniform(0.6, 1.0),
    },
    requires=("lightgbm",), early_stopping="lightgbm", threads_param="n_jobs", tags=("missing-values", "large-data"),
    accepts_sparse=True,
    gpu=GpuSupport(params={"device_type": "gpu"}),  # needs a GPU build; falls back to CPU (H-4)
))

register(AlgorithmSpec(
    name="catboost", paradigm=C, family="boosting",
    description="CatBoost ordered boosting. Best native handling of categorical features.",
    builder=sklearn_style("catboost.CatBoostClassifier"),
    default_params={"iterations": 500, "learning_rate": 0.05, "depth": 6, "l2_leaf_reg": 3.0,
                    "verbose": False, "allow_writing_files": False},
    search_space=lambda: {
        "learning_rate": _tune().loguniform(0.01, 0.3),
        "depth": _tune().randint(4, 10),
    },
    requires=("catboost",), early_stopping="catboost", threads_param="thread_count",
    native_categorical=True, tags=("categorical",),
    gpu=GpuSupport(params={"task_type": "GPU"}),
))

register(AlgorithmSpec(
    name="svc", paradigm=C, family="kernel",
    description="Support vector classifier (RBF kernel) with probability outputs.",
    builder=sklearn_style("sklearn.svm.SVC"),
    default_params={"C": 1.0, "probability": True, "random_state": 0},
    search_space=lambda: {"C": _tune().loguniform(1e-2, 1e3), "gamma": _tune().choice(["scale", "auto"])},
    requires=("sklearn",),
    needs_scaling=True, accepts_sparse=True,
    gpu=GpuSupport(factory="cuml.svm.SVC", requires=("cuml",)),
))

register(AlgorithmSpec(
    name="mlp", paradigm=C, family="neural",
    description="Feed-forward neural net (scikit-learn). Placeholder until the torch tabular models land.",
    builder=sklearn_style("sklearn.neural_network.MLPClassifier"),
    default_params={"hidden_layer_sizes": (128, 64), "max_iter": 500, "early_stopping": True,
                    "random_state": 0},
    search_space=lambda: {
        "alpha": _tune().loguniform(1e-6, 1e-2),
        "learning_rate_init": _tune().loguniform(1e-4, 1e-2),
    },
    requires=("sklearn",),
    needs_scaling=True, accepts_sparse=True,
    native_multilabel=True,
))
