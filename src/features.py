from __future__ import annotations

import numpy as np
import pandas as pd

TIME_ORIGIN = pd.Timestamp("2025-01-01")
DAYS_PER_MONTH = 30.44

EQUIPMENT_CODES = {"Dry Van": 0, "Flatbed": 1, "Reefer": 2}

LINEAR_FEATURES = [
    "is_flatbed", "is_reefer",
    "log_distance", "inv_distance",
    "weight_10k",
    "log_market_index", "log_mi_day",
    "months",
    "ramp_dry_van", "ramp_flatbed", "ramp_reefer",
    "mean_lat", "mean_lon",
    "dow_1", "dow_2", "dow_3", "dow_4", "dow_5", "dow_6",
]

TREE_FEATURES = [
    "distance", "equipment_code", "weight", "market_index", "day_of_week",
    "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon",
]


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["equipment_code"] = out["equipment"].map(EQUIPMENT_CODES)
    out["is_flatbed"] = (out["equipment"] == "Flatbed").astype(float)
    out["is_reefer"] = (out["equipment"] == "Reefer").astype(float)

    out["log_distance"] = np.log(out["distance"])
    out["inv_distance"] = 1.0 / out["distance"]
    out["weight_10k"] = out["weight"] / 10_000

    out["log_market_index"] = np.log(out["market_index"])
    out["log_mi_day"] = np.log(out["mi_day"])

    out["months"] = (out["date"] - TIME_ORIGIN).dt.days / DAYS_PER_MONTH
    is_quarter_end = out["date"].dt.month.isin([3, 6, 9, 12])
    progress = (out["date"].dt.day - 1) / (out["date"].dt.days_in_month - 1)
    out["quarter_end_ramp"] = np.where(is_quarter_end, progress, 0.0)
    out["ramp_dry_van"] = out["quarter_end_ramp"] * (out["equipment"] == "Dry Van")
    out["ramp_flatbed"] = out["quarter_end_ramp"] * out["is_flatbed"]
    out["ramp_reefer"] = out["quarter_end_ramp"] * out["is_reefer"]
    out["day_of_week"] = out["date"].dt.day_of_week
    for day in range(1, 7):
        out[f"dow_{day}"] = (out["day_of_week"] == day).astype(float)

    out["mean_lat"] = (out["pickup_lat"] + out["delivery_lat"]) / 2
    out["mean_lon"] = (out["pickup_lon"] + out["delivery_lon"]) / 2
    return out


def target(df: pd.DataFrame) -> pd.Series:
    return np.log(df["posted_rate"] / df["distance"])
