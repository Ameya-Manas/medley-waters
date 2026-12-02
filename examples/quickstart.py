"""Medley-Waters quickstart: browse, compare, tune, save, and serve on Ray.

    pip install -e ".[boosting,dev]"
    python examples/quickstart.py
"""
import requests
from sklearn.datasets import load_breast_cancer, load_diabetes

import medley_waters as mw

# 1. Browse the catalogue.
for a in mw.list_algorithms("classification"):
    print(f"{a['name']:<24} {a['family']:<14} available={a['available']}")

# 2. Classification: compare algorithms on a holdout (each fit is a Ray Tune trial).
X, y = load_breast_cancer(return_X_y=True, as_frame=True)
board = mw.compare("classification", X, y,
                   algorithms=["logistic_regression", "random_forest", "xgboost", "lightgbm"])
print("\nClassification leaderboard\n", board[["algorithm", "f1_macro", "accuracy", "roc_auc"]])

# 3. Tune the winner with Ray Tune, then refit on all data.
winner = board.loc[0, "algorithm"]
clf = mw.train("classification", winner, X, y, tune_options=mw.TuneOptions(num_samples=8))
print(f"\nTuned {clf.key}: {clf.metrics}")
clf.save("artifacts/breast_cancer")

# 4. Regression: one tuned model.
Xr, yr = load_diabetes(return_X_y=True, as_frame=True)
reg = mw.train("regression", "lightgbm", Xr, yr, tune_options=mw.TuneOptions(num_samples=8))
print(f"Tuned {reg.key}: {reg.metrics}")

# 5. Serve the saved classifier with Ray Serve and call it over HTTP.
mw.serve("artifacts/breast_cancer", name="breast-cancer")
url = "http://127.0.0.1:8000/breast-cancer"
print("\nGET  ->", requests.get(url).json()["algorithm"])
rows = X.head(3).to_dict(orient="records")
print("POST ->", requests.post(url, json={"instances": rows, "return_proba": True}).json())
mw.shutdown()
