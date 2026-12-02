"""Mixed data (numbers, categories, dates, free text) with string labels.

No preprocessing code: column types are inferred, the pipeline is built per
algorithm, and the GPU is used automatically when present.

    python examples/mixed_data.py
"""
import numpy as np
import pandas as pd

import medley_waters as mw

rng = np.random.default_rng(0)
n = 1000
good = rng.random(n) < 0.5
df = pd.DataFrame({
    "price": rng.normal(50, 10, n).round(2),
    "city": rng.choice(["paris", "pune", "lima"], n),
    "signup": pd.date_range("2024-01-01", periods=n, freq="h").astype(str),
    "review": np.where(good, "fast delivery, works great, very happy",
                       "arrived broken and support was slow"),
    "label": np.where(good, "good", "bad"),
})

print(mw.hardware()["install_hint"])
board = mw.compare("classification", df, target="label",
                   algorithms=["logistic_regression", "lightgbm", "xgboost"])
print(board[["algorithm", "f1_macro", "device"]])

model = mw.train("classification", board.loc[0, "algorithm"], df, target="label")
print("schema:", model.info()["schema"])
print(model.predict([{"price": 40, "city": "lima", "signup": "2025-03-01 10:00",
                      "review": "works great, very happy"}]))

# Larger than memory? Point at files instead; the same call goes distributed:
# mw.train("classification", "xgboost", "s3://bucket/events/*.parquet", target="label")
