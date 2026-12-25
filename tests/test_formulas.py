"""New columns by formula (SPEC F-15)."""
import numpy as np
import pandas as pd
import pytest

import medley_waters as mw
from medley_waters.cli import main
from medley_waters.data.formulas import Formula, FormulaError, add_formulas, learn_formulas, split_formula

DF = pd.DataFrame({"a": [1.0, 2, 0, np.nan], "b": [4, 5, 6, 7], "Room Service": [1, 2, 3, 4], "log": [1, 1, 2, 2],
                   "city": ["Pune", "Delhi", None, "Pune"], "in": ["2024-01-01", "2024-01-05", "2024-02-01", None],
                   "out": ["2024-01-03", "2024-01-06", "2024-02-11", "2024-03-01"], "vip": [True, False, True, False],
                   "ab": [10, 20, 30, 40]})


def value(text):
    return Formula(text, list(DF.columns)).values(DF).tolist()


@pytest.mark.parametrize("text, expected", [
    ("a + b * 2", [9, 12, 12, np.nan]), ("b / a", [4, 2.5, np.nan, np.nan]), ("-(a - b)", [3, 3, 6, np.nan]),
    ("`Room Service` + ab", [11, 22, 33, 44]), ("Room Service + ab", [11, 22, 33, 44]),
    ("max(a, b, 5)", [5, 5, 6, np.nan]), ("b ** 2", [16, 25, 36, 49]), ("abs(a - 2)", [1, 0, 2, np.nan]),
    ("log(log)", [0, 0, np.log(2), np.log(2)]), ("a < 2", [1, 0, 1, np.nan]), ("a < 2 and b > 4", [0, 0, 1, np.nan]),
    ('city == "Pune"', [1, 0, np.nan, 1]), ("city != 'Pune'", [0, 1, np.nan, 0]),
    ("out - in", [2, 1, 10, np.nan]), ("vip * b", [4, 0, 6, 0]), ("log(a - 5)", [np.nan] * 4),
])
def test_f15_values(text, expected):
    np.testing.assert_allclose(value(text), expected)


@pytest.mark.parametrize("text", [
    "y + 1", "__import__('os').system('ls')", "a.b", "a[0]", "lambda: 1", "exec(a)", "a if b else 1", "5", "",
    "a ** b", "a ** 99", "min(a)", "log(a, b)", "[a for a in b]", "a == 'x' + b", "a; b", "'x'", "a // b", "`nope` + a",
    "a < b < 5", "log(a, base=2)", "f'{a}'", "+".join(["a"] * 150), "(" * 300 + "a" + ")" * 300, "city * 2",
])
def test_f15_everything_else_is_refused(text):
    with pytest.raises(FormulaError):
        value(text)


def test_f15_formulas_build_on_each_other_and_keep_their_meaning():
    learned = learn_formulas({"stay": "out - in", "long": "stay > 5"}, DF)
    assert add_formulas(learned, DF)["long"].tolist()[:3] == [0, 0, 1]
    new = add_formulas(learned, DF.drop(columns="in"))  # a column missing when predicting
    assert new["stay"].isna().all()
    with pytest.raises(FormulaError, match="already"):
        learn_formulas({"a": "b * 2"}, DF)
    assert split_formula("`x y` = a / b") == ("x y", "a / b")
    with pytest.raises(FormulaError):
        split_formula("a / b")


def test_f15_mw_train_predict(tmp_path, capsys):
    r = np.random.default_rng(0)
    df = pd.DataFrame({"km": r.uniform(1, 50, 400), "hours": r.uniform(.2, 3, 400)})
    df["y"] = 3 * df.km / df.hours + 10
    df.to_csv(tmp_path / "t.csv", index=False)
    base = ["train", str(tmp_path / "t.csv"), "-t", "y", "-a", "ridge", "--cv", "3", "--no-check", "--no-skew-fix"]
    assert main(base + ["-o", str(tmp_path / "plain")]) == 0
    assert main(base + ["-o", str(tmp_path / "m"), "--formula", "speed = km / hours"]) == 0
    assert "speed = km / hours" in capsys.readouterr().out
    m = mw.load(tmp_path / "m")
    assert m.metrics["r2"] > .99
    assert m.metrics["r2"] > mw.load(tmp_path / "plain").metrics["r2"] + .2
    assert len(m.predict(df.head(5)[["km", "hours"]])) == 5  # the table needs no new column
    assert main(base + ["--formula", "speed = km / y"]) == 1
    assert "no column 'y'" in capsys.readouterr().err
