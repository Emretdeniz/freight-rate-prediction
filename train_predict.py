"""Train the final model on all labelled data and write both prediction files.

Run:  python train_predict.py
Then: python score.py --predictions validation_predictions.csv \
          --december-predictions data/december_chart_inputs.csv
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.data import DATA_DIR, load, load_train, load_validation
from src.model import TwoStageRateModel

ROOT = Path(__file__).resolve().parent


def city_coordinates(frames: list[pd.DataFrame]) -> pd.DataFrame:
    """Each city has one fixed (lat, lon) pair in the data; collect them."""
    parts = []
    for df in frames:
        for end in ("pickup", "delivery"):
            parts.append(df[[end, f"{end}_lat", f"{end}_lon"]]
                         .set_axis(["city", "lat", "lon"], axis=1))
    return pd.concat(parts).drop_duplicates("city").set_index("city")


def december_features(chart: pd.DataFrame, validation: pd.DataFrame,
                      coords: pd.DataFrame) -> pd.DataFrame:
    """Add the columns the model needs to the 31 fixed December chart rows.

    The chart file has no market_index, so we use the average market_index of
    all validation loads picked up on the same day (validation covers December).
    """
    rows = chart.copy()
    rows["date"] = pd.to_datetime(rows["date"])
    daily_market = validation.groupby("date")["market_index"].mean()
    rows["market_index"] = rows["date"].map(daily_market)
    rows["mi_day"] = rows["market_index"]
    for end, city_col in (("pickup", "pickup"), ("delivery", "delivery")):
        rows[f"{end}_lat"] = rows[city_col].map(coords["lat"])
        rows[f"{end}_lon"] = rows[city_col].map(coords["lon"])
    assert rows.notna().drop(columns="predicted_rate").all().all(), "missing December inputs"
    return rows


def main() -> None:
    train = load_train()
    validation = load_validation()

    model = TwoStageRateModel().fit(train[~train["is_corrupted"]])
    print("Linear-stage effects:\n", model.linear_effects().round(4))

    # 1) Validation predictions, in the template's order.
    template = pd.read_csv(DATA_DIR / "validation_predictions_template.csv")
    predicted = pd.Series(model.predict(validation), index=validation["load_id"])
    template["predicted_rate"] = template["load_id"].map(predicted).round(2)
    assert template["predicted_rate"].notna().all() and (template["predicted_rate"] > 0).all()
    template.to_csv(ROOT / "validation_predictions.csv", index=False)
    print(f"Wrote validation_predictions.csv ({len(template):,} rows)")

    # 2) December chart: fill predicted_rate, keep the original 7 columns and order.
    chart_path = DATA_DIR / "december_chart_inputs.csv"
    chart = pd.read_csv(chart_path)
    coords = city_coordinates([load("train_test.csv"), load("validation.csv")])
    december = december_features(chart, validation, coords)
    chart["predicted_rate"] = model.predict(december).round(2)
    chart.to_csv(chart_path, index=False)
    print(f"Wrote {chart_path.relative_to(ROOT)}")
    print(chart[["date", "predicted_rate"]].to_string(index=False))


if __name__ == "__main__":
    main()
