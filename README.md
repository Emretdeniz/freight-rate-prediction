# Freight Rate Prediction

Predicts `posted_rate` for 12,000 freight loads (Nov-Dec 2025) and a fixed December lane,
trained on 48,000 labelled loads from Jan-Oct 2025.

**Result:** 1.4% median absolute percentage error in time-based backtests (1.15-1.7% per cut-off),
vs 3.6% for a plain gradient-boosting model and 7.8% for a distance-only baseline.

## Quick start

Requires Python 3.10+. Place the four provided CSV files in `data/`
(they are not committed to this repository):

```
data/train_test.csv
data/validation.csv
data/validation_predictions_template.csv
data/december_chart_inputs.csv
```

Then:

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt

python -m src.validate        # backtests and baselines -> outputs/validation_results.csv (~5 min)
python -m src.validate --tuning   # optional: tuning/ensemble check -> outputs/tuning_check.csv
python -m src.validate --random-split   # optional: random vs time split -> outputs/random_split_check.csv
python train_predict.py       # final model -> validation_predictions.csv + fills data/december_chart_inputs.csv
python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
```

`score.py` checks both files and writes `scorer_results/candidate_december.png`.

## Approach

**Key findings**

- `quote_signal` is a leakage trap: it tracks the label (or its mirror, `4.15 - rate/mile`) in
  9 of 10 training months, but is pure noise on every validation day. It is excluded.
- Prices drift up ~0.61%/month on top of `market_index`, and ramp up through the last month
  of every quarter (Mar, Jun, Sep; December too): ~2% for Dry Van, ~5% Reefer, ~8% Flatbed.
  Tree models cannot extrapolate either effect.
- 8 validation cities never appear in training. City price effects follow latitude, so
  coordinates are used to price them.

**Cleaning** (`src/data.py`)

| Issue | Fix |
|---|---|
| 292 negative weights (sign errors) | `abs()` |
| Missing weight / `market_index` | Equipment median / same-day average |
| 677 corrupted prices (<0.5x or >2x a robust baseline) | Excluded from training, kept in evaluation |

**Model** (`src/model.py`): target `log(rate / distance)`.

1. Linear regression for effects that must extrapolate: time trend, quarter-end ramp per equipment, market index,
   distance, equipment, weight, latitude/longitude, weekday.
2. `HistGradientBoostingRegressor` (absolute-error loss) on the residuals, with no time feature.

**Validation** (`src/validate.py`): time-based only, never random.
Rolling-origin backtests (cut-offs Jul 1, Aug 1, Sep 1, Oct 1), an unseen-city test
(8 cities hidden from training, 3 seeds), baselines and ablations, reported as MAE, RMSE,
MAPE and median APE on clean and all rows.

## Repository layout

```
src/data.py        loading, cleaning, corrupted-label flag
src/features.py    feature engineering
src/model.py       two-stage model (fit / predict)
src/validate.py    backtests, unseen-city test, baselines
train_predict.py   final training and output files
score.py           provided scorer (unchanged)
validation_predictions.csv   submitted predictions
```

## Limitations

Ten months of data cannot separate a lasting trend from yearly seasonality; if Nov-Dec prices
dip seasonally, the model will overpredict slightly. `TwoStageRateModel(trend_damping=0.5)`
is a more conservative variant. No holiday effect is modelled because none is visible in training.
