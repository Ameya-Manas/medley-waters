"""The data check (SPEC DC): one planted problem per table, and tables without one."""
import json

import numpy as np
import pandas as pd
import pytest

import medley_waters as mw
from medley_waters.cli import main
from medley_waters.data.checks import train_flags


def of(result, kind, level="warning"):
    return [f for f in result["findings"] if f["kind"] == kind and f["level"] == level]


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


@pytest.fixture(scope="module")
def loans():
    """Fees are charged only after a loan went wrong."""
    r = np.random.default_rng(1)
    n = 2000
    income, score = r.lognormal(10.5, .5, n), r.normal(650, 70, n)
    bad = r.random(n) < sigmoid(-1.2 - (score - 650) / 60 + (income < 30000))
    return pd.DataFrame({"income": income.round(), "score": score.round(), "purpose": r.choice(list("abc"), n),
                         "fees": np.where(bad & (r.random(n) < .85), r.lognormal(5, .6, n).round(), 0),
                         "defaulted": np.where(bad, "yes", "no")})


@pytest.fixture(scope="module")
def scans():
    """Ten scans per patient; the patient can be recognised by age and pulse."""
    r = np.random.default_rng(1)
    who = np.repeat(np.arange(200), 10)
    base = r.normal(size=(200, 3))
    sick = (r.random(200) < sigmoid(1.2 * base[:, 0]))[who]
    df = pd.DataFrame({"patient_id": [f"P{i}" for i in who], "age": (55 + 12 * base[who, 1]).round(1),
                       "pulse": (70 + 8 * base[who, 2] + r.normal(0, .5, 2000)).round(1),
                       "pressure": (125 + 14 * base[who, 0] + r.normal(0, 9, 2000)).round(), "sick": sick.astype(int)})
    return df.sample(frac=1, random_state=0).reset_index(drop=True)


@pytest.fixture(scope="module")
def sales():
    """Demand drifts, so later dates look different."""
    r = np.random.default_rng(1)
    t = r.integers(0, 900, 2000)
    price = r.normal(10, 1.5, 2000).round(2)
    return pd.DataFrame({"date": (pd.Timestamp("2023-01-01") + pd.to_timedelta(t, "D")).strftime("%Y-%m-%d"),
                         "price": price, "promo": r.integers(0, 2, 2000),
                         "sold": (100 + .09 * t + 18 * np.sin(t / 45) - 4 * price + r.normal(0, 7, 2000)).round()})


@pytest.fixture(scope="module")
def clean():
    r = np.random.default_rng(1)
    years, hours = r.integers(0, 35, 2000), r.normal(38, 8, 2000).round(1)
    return pd.DataFrame({"hours": hours, "years": years, "team": r.choice(["it", "hr", "ops"], 2000),
                         "salary": (24000 + 900 * years + 350 * hours + r.normal(0, 6000, 2000)).round(-1)})


# ---- what it finds ---------------------------------------------------------------------------------
def test_dc2_a_column_known_only_later_is_a_leak(loans):
    r = mw.check_data(loans, "defaulted")
    (f,) = of(r, "leak")
    assert f["columns"] == ["fees"] and f["option"] == {"drop": ["fees"]} and "known" in f["question"]
    assert r["options"] == {"drop": ["fees"]} and r["task"] == "classification"


def test_dc2_filled_in_only_afterwards(loans):
    df = loans.drop(columns="fees")
    gone = np.random.default_rng(0).random(len(df)) < .1
    df["exit_note"] = np.where((df.defaulted == "yes") & ~gone, "called the customer about payment", None)
    (f,) = of(mw.check_data(df, "defaulted"), "leak")
    assert f["columns"] == ["exit_note"] and "filled in" in f["message"]


def test_dc2_several_leaks_side_by_side(clean):
    r = np.random.default_rng(0)
    df = clean.assign(tax=clean.salary * r.normal(.3, .004, len(clean)), pension=clean.salary * r.normal(.1, .002, 2000),
                      a=r.normal(size=2000), b=r.normal(size=2000), c=r.normal(size=2000))
    assert mw.check_data(df, "salary")["options"]["drop"] == ["pension", "tax"] or \
        mw.check_data(df, "salary")["options"]["drop"] == ["tax", "pension"]


@pytest.mark.parametrize("kind", ["sum", "product"])
def test_dc3_exact_formulas(kind):
    r = np.random.default_rng(0)
    df = pd.DataFrame({"a": r.integers(1, 90, 800), "b": r.integers(1, 90, 800), "c": r.normal(size=800)})
    df["y"] = df.a + df.b if kind == "sum" else df.a * df.b
    r = mw.check_data(df, "y")
    (f,) = of(r, "formula")
    assert set(f["columns"]) == {"a", "b"} and kind in f["message"]
    assert "drop" not in r["options"]  # either column alone may be fine: the user decides


def test_dc4_rows_of_one_patient(scans):
    r = mw.check_data(scans, "sick")
    (f,) = of(r, "groups")
    assert r["options"] == {"group_col": "patient_id"}
    assert f["evidence"]["usual"] > f["evidence"]["honest"] + .1


def test_dc5_rows_ordered_in_time(sales):
    r = mw.check_data(sales, "sold")
    assert r["options"] == {"time_col": "date"} and of(r, "time")
    as_number = sales.assign(date=sales.date.str.replace("-", "").astype(int))
    assert mw.check_data(as_number, "sold")["options"] == {"time_col": "date"}


def test_dc6_a_row_counter_and_copies(clean):
    r = mw.check_data(clean.assign(row_no=np.arange(len(clean))), "salary", id_columns=[])
    assert of(r, "row_number")[0]["columns"] == ["row_no"]
    twice = pd.concat([clean, clean.head(400)], ignore_index=True)
    assert of(mw.check_data(twice, "salary"), "copies")[0]["evidence"]["share"] == pytest.approx(400 / 2400, abs=.01)


# ---- what it leaves alone ----------------------------------------------------------------------------
def test_dc_a_clean_table_gets_no_warning(clean):
    r = mw.check_data(clean, "salary")
    assert not [f for f in r["findings"] if f["level"] == "warning"] and r["options"] == {}


def test_dc_a_group_that_teaches_nothing_is_no_warning(clean):
    who = np.random.default_rng(0).integers(0, 150, len(clean))
    assert not of(mw.check_data(clean.assign(client_id=who), "salary"), "groups")


def test_dc_describing_a_thing_is_not_naming_it(clean):
    from medley_waters.data.checks import _group_candidates
    from medley_waters.data.schema import infer_schema

    X = pd.DataFrame({"Age_of_Driver": np.arange(300) % 70, "driver_id": np.arange(300) % 90})
    assert _group_candidates(X, infer_schema(X), []) == ["driver_id"]


def test_dc_few_different_values_are_not_copies():
    r = np.random.default_rng(0)
    df = pd.DataFrame({"a": r.integers(0, 3, 900), "b": r.integers(0, 3, 900), "y": r.integers(0, 2, 900)})
    assert not of(mw.check_data(df, "y"), "copies")


# ---- a sample of the rows to predict --------------------------------------------------------------
def test_dc_new_data_answers_questions(loans, scans):
    new = loans.drop(columns=["defaulted", "purpose"]).assign(fees=np.nan)
    kinds = {c for f in of(mw.check_data(loans, "defaulted", new_data=new), "not_yet_known") for c in f["columns"]}
    assert kinds == {"purpose", "fees"}
    same = mw.check_data(scans, "sick", new_data=scans.head(100))
    assert same["options"] == {} and of(same, "groups", "note")
    others = scans.head(100).assign(patient_id="new")
    assert mw.check_data(scans, "sick", new_data=others)["options"] == {"group_col": "patient_id"}


# ---- options, errors, command line -----------------------------------------------------------------
def test_dc_a_chosen_way_to_validate_is_respected(scans, sales):
    assert mw.check_data(scans, "sick", group_col="patient_id")["options"] == {}
    r = mw.check_data(sales, "sold", choose_split=False)
    assert r["options"] == {} and of(r, "time", "note")


def test_dc_flags():
    assert train_flags({"drop": ["a", "b"], "time_col": "d"}) == ["--drop", "a,b", "--time-col", "d"]


def test_dc_clear_errors(clean):
    with pytest.raises(ValueError, match="not in the dataset"):
        mw.check_data(clean, "nope")
    with pytest.raises(ValueError, match="same answer"):
        mw.check_data(clean.assign(salary=1), "salary")
    with pytest.raises(TypeError):
        mw.check_data([[1, 2]], "a")
    small = mw.check_data(clean.head(20), "salary")
    assert of(small, "size", "note")


def test_dc7_mw_check(loans, scans, tmp_path, capsys):
    loans.to_csv(tmp_path / "loans.csv", index=False)
    assert main(["check", str(tmp_path / "loans.csv"), "-t", "defaulted"]) == 0
    out = capsys.readouterr().out
    assert "Warnings (1)" in out and "--drop fees" in out and "mw train" in out
    scans.to_csv(tmp_path / "scans.csv", index=False)
    scans.head(50).to_csv(tmp_path / "new.csv", index=False)
    assert main(["check", str(tmp_path / "scans.csv"), "-t", "sick", "--new-data", str(tmp_path / "new.csv"),
                 "--json"]) == 0
    r = json.loads(capsys.readouterr().out)
    assert r["options"] == {} and r["command"].endswith("--target sick")


def test_dc7_mw_train_warns_and_changes_nothing(loans, tmp_path, capsys):
    path = tmp_path / "loans.csv"
    loans.to_csv(path, index=False)
    base = ["train", str(path), "-t", "defaulted", "-a", "logistic_regression", "--cv", "0"]
    assert main(base + ["-o", str(tmp_path / "a")]) == 0
    out = capsys.readouterr().out
    assert "Data check: 1 thing" in out and "--drop fees" in out
    report = json.loads((tmp_path / "a" / "report.json").read_text())
    assert report["data_check"]["options"] == {"drop": ["fees"]}
    assert "fees" in mw.load(tmp_path / "a").estimator.feature_names_  # still a feature
    assert main(base + ["-o", str(tmp_path / "b"), "--no-check"]) == 0
    assert "Data check" not in capsys.readouterr().out
    assert "data_check" not in json.loads((tmp_path / "b" / "report.json").read_text())


def test_v7_time_col_on_the_command_line(sales, tmp_path, capsys):
    path = tmp_path / "sales.csv"
    sales.to_csv(path, index=False)
    base = ["train", str(path), "-t", "sold", "-a", "ridge", "--time-col", "date"]
    # A dropped column can still order the rows
    assert main(base + ["--drop", "date", "--cv", "3", "-o", str(tmp_path / "m")]) == 0
    out = capsys.readouterr().out
    assert "3 tests in time order by date" in out and "Data check" not in out
    assert "the latest test alone: rmse" in out
    model = mw.load(tmp_path / "m")
    assert model.validation["ordered_by"] == "date" and "date" not in model.estimator.feature_names_
    assert main(base + ["--group-col", "promo"]) == 1
    assert "cannot go together" in capsys.readouterr().err
    assert main(["train", str(path), "-t", "sold", "--time-col", "when"]) == 1
    assert "not a feature column" in capsys.readouterr().err
