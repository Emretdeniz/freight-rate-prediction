"""Time-based validation of the rate models.

Every test trains on the past and predicts a later period, which mimics the
real task (train Jan-Oct, predict Nov-Dec). Random splits are never used:
they leak the date-level price and the quote_signal pattern into training.

Run:  python -m src.validate            (backtests, unseen cities, baselines)
      python -m src.validate --tuning   (optional: hyperparameter / ensemble check)
      python -m src.validate --random-split   (optional: why a random split misleads)
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from src.data import load_train
from src.features import TREE_FEATURES, build_features, target
from src.model import TwoStageRateModel

OUTPUT_DIR = Path(__file__).resolve().parent.parent / "outputs"

# (training cut-off, end of test window). Test window = the 1-2 months after the cut.
BACKTESTS = [
    ("2025-07-01", "2025-09-01"),
    ("2025-08-01", "2025-10-01"),
    ("2025-09-01", "2025-11-01"),
    ("2025-10-01", "2025-11-01"),
]


# ---------- baselines ----------------------------------------------------------

class DistanceOnly:
    """Median rate per mile x distance."""
    def fit(self, df):
        self.rpm_ = (df["posted_rate"] / df["distance"]).median()
        return self

    def predict(self, df):
        return self.rpm_ * df["distance"].to_numpy()


class PlainGBM:
    """Single gradient-boosting model on log(rate per mile), no trend handling."""
    def __init__(self, extra_features=()):
        self.features = TREE_FEATURES + ["mi_day", *extra_features]

    def fit(self, df):
        X = build_features(df)
        self.model_ = HistGradientBoostingRegressor(
            loss="absolute_error", learning_rate=0.05, max_iter=400,
            min_samples_leaf=40, categorical_features=["equipment_code"], random_state=0,
        ).fit(X[self.features], target(df))
        return self

    def predict(self, df):
        X = build_features(df)
        return np.exp(self.model_.predict(X[self.features])) * df["distance"].to_numpy()


MODELS = {
    "distance_only": DistanceOnly,
    "plain_gbm": PlainGBM,
    "plain_gbm_with_quote_signal": lambda: PlainGBM(extra_features=["quote_signal"]),
    "linear_only": lambda: TwoStageRateModel(use_trees=False),
    "two_stage_no_trend": lambda: TwoStageRateModel(use_trend=False),
    "two_stage_half_trend": lambda: TwoStageRateModel(trend_damping=0.5),
    "two_stage": TwoStageRateModel,
}


# ---------- metrics ----------------------------------------------------------

def metrics(actual: pd.Series, predicted: np.ndarray) -> dict:
    error = predicted - actual.to_numpy()
    pct = np.abs(error) / actual.to_numpy()
    return {
        "MAE": np.abs(error).mean(),
        "RMSE": np.sqrt((error ** 2).mean()),
        "MAPE": pct.mean(),
        "MdAPE": np.median(pct),
    }


def evaluate(model, train: pd.DataFrame, test: pd.DataFrame) -> dict:
    """Fit on clean training rows; score on clean test rows and on all test rows."""
    model.fit(train[~train["is_corrupted"]])
    pred = pd.Series(model.predict(test), index=test.index)
    clean = ~test["is_corrupted"]
    result = {f"{k}_clean": v for k, v in metrics(test.loc[clean, "posted_rate"], pred[clean]).items()}
    result.update({f"{k}_all": v for k, v in metrics(test["posted_rate"], pred).items()})
    return result


# ---------- tests ------------------------------------------------------------

def run_backtests(data: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for cut, end in BACKTESTS:
        train = data[data["date"] < cut]
        test = data[(data["date"] >= cut) & (data["date"] < end)]
        for name, make in MODELS.items():
            rows.append({"test": f"train<{cut} test<{end}", "model": name,
                         **evaluate(make(), train, test)})
            print(f"  {cut} {name:30s} MdAPE {rows[-1]['MdAPE_clean']:.4f}")
    return pd.DataFrame(rows)


def run_unseen_city_test(data: pd.DataFrame, n_cities: int = 8, repeats: int = 3) -> pd.DataFrame:
    """Hide some cities from training entirely, then score loads that touch them.

    Mimics the 8 validation cities that never appear in train_test.csv.
    """
    cities = np.array(sorted(set(data["pickup"]) | set(data["delivery"])))
    rows = []
    for seed in range(repeats):
        hidden = set(np.random.default_rng(seed).choice(cities, n_cities, replace=False))
        touches = data["pickup"].isin(hidden) | data["delivery"].isin(hidden)
        train = data[(data["date"] < "2025-09-01") & ~touches]
        test = data[(data["date"] >= "2025-09-01") & touches]
        for name in ["plain_gbm", "two_stage"]:
            rows.append({"test": f"unseen cities, seed {seed}", "model": name,
                         **evaluate(MODELS[name](), train, test)})
            print(f"  seed {seed} {name:30s} MdAPE {rows[-1]['MdAPE_clean']:.4f}")
    return pd.DataFrame(rows)


class SeedEnsemble:
    """Average of several two-stage models that differ only in random seed."""
    def __init__(self, n_seeds: int = 5):
        self.models = [TwoStageRateModel(random_state=seed) for seed in range(n_seeds)]

    def fit(self, df):
        for model in self.models:
            model.fit(df)
        return self

    def predict(self, df):
        return np.mean([model.predict(df) for model in self.models], axis=0)


TUNING_VARIANTS = {
    "final (defaults)": TwoStageRateModel,
    "more trees": lambda: TwoStageRateModel(tree_params={"max_iter": 800}),
    "slower, deeper": lambda: TwoStageRateModel(tree_params={
        "learning_rate": 0.03, "max_iter": 1500, "min_samples_leaf": 20, "max_leaf_nodes": 63}),
    "faster, shallower": lambda: TwoStageRateModel(tree_params={
        "learning_rate": 0.1, "min_samples_leaf": 80, "max_leaf_nodes": 15}),
    "large leaves": lambda: TwoStageRateModel(tree_params={"min_samples_leaf": 200}),
    "very deep": lambda: TwoStageRateModel(tree_params={
        "max_iter": 1000, "min_samples_leaf": 20, "max_leaf_nodes": 127}),
    "squared-error loss": lambda: TwoStageRateModel(tree_params={"loss": "squared_error"}),
    "5-seed ensemble": SeedEnsemble,
    "linear only (reference)": lambda: TwoStageRateModel(use_trees=False),
}


def run_tuning_check(data: pd.DataFrame) -> pd.DataFrame:
    """Does tuning or ensembling the tree stage improve the backtests?

    Besides the normal median error, we report the "per-load" error: the error
    left after removing each test day's average error. That part is what better
    trees could improve; the day-level part comes from the price level/trend.
    """
    rows = []
    for cut, end in BACKTESTS[1:]:   # the Jul 1 cut-off is not identifiable (see report)
        train = data[(data["date"] < cut) & ~data["is_corrupted"]]
        test = data[(data["date"] >= cut) & (data["date"] < end) & ~data["is_corrupted"]]
        for name, make in TUNING_VARIANTS.items():
            log_error = np.log(test["posted_rate"] / make().fit(train).predict(test))
            per_load = log_error - log_error.groupby(test["date"]).transform("mean")
            rows.append({"cut": cut, "variant": name,
                         "MdAPE": np.median(np.abs(np.expm1(log_error))),
                         "MdAPE_per_load": np.median(np.abs(np.expm1(per_load)))})
            print(f"  {cut} {name:25s} MdAPE {rows[-1]['MdAPE']:.4f}")
    return pd.DataFrame(rows)


def run_random_split_check(data: pd.DataFrame) -> pd.DataFrame:
    """Why not a random split? Compare it with the honest time split.

    A shuffled 80/20 split puts loads from the same days in train and test, so
    the model already knows each test day's price level, and quote_signal acts
    like the label on both sides. It makes the leakage model look best.
    """
    clean = data[~data["is_corrupted"]]
    in_train = np.random.default_rng(0).random(len(clean)) < 0.8
    splits = {
        "random 80/20": (clean[in_train], clean[~in_train]),
        "time, cut Sep 1": (clean[clean["date"] < "2025-09-01"], clean[clean["date"] >= "2025-09-01"]),
    }
    rows = []
    for split, (train, test) in splits.items():
        for name in ["plain_gbm_with_quote_signal", "plain_gbm", "two_stage"]:
            predicted = MODELS[name]().fit(train).predict(test)
            rows.append({"split": split, "model": name,
                         **metrics(test["posted_rate"], predicted)})
            print(f"  {split:16s} {name:30s} MdAPE {rows[-1]['MdAPE']:.4f}")
    return pd.DataFrame(rows)


def main() -> None:
    data = load_train()
    OUTPUT_DIR.mkdir(exist_ok=True)

    if "--random-split" in sys.argv:
        print("Random vs time split:")
        comparison = run_random_split_check(data)
        comparison.to_csv(OUTPUT_DIR / "random_split_check.csv", index=False)
        table = comparison.pivot(index="model", columns="split", values="MdAPE")
        print((table * 100).round(2).rename(columns=lambda c: c + " (MdAPE %)"))
        return

    if "--tuning" in sys.argv:
        print("Tuning check:")
        tuning = run_tuning_check(data)
        tuning.to_csv(OUTPUT_DIR / "tuning_check.csv", index=False)
        summary = tuning.groupby("variant", sort=False)[["MdAPE", "MdAPE_per_load"]].mean()
        print((summary * 100).round(3).rename(columns=lambda c: c + " %"))
        return

    print("Backtests:")
    backtests = run_backtests(data)
    print("Unseen-city test:")
    cities = run_unseen_city_test(data)

    results = pd.concat([backtests, cities], ignore_index=True)
    results.to_csv(OUTPUT_DIR / "validation_results.csv", index=False)

    columns = ["MAE_clean", "MAPE_clean", "MdAPE_clean", "RMSE_clean", "MAE_all"]
    summary = results.groupby(["test", "model"], sort=False)[columns].mean()
    with pd.option_context("display.width", 200, "display.float_format", "{:.4f}".format):
        print(summary)


if __name__ == "__main__":
    main()
