# round1_pipeline.py - Price Elasticity Round 1 Pipeline

## How to Run

- Install dependencies: `pip install -r requirements.txt`
- Ensure input files are under `Data Files/` (or set `data_dir=...`).
- Run: `python src/round1_pipeline.py`
- Outputs written to `outputs/`:
  - `volume_predictions.csv`
  - `qa_report.md`
  - `elasticity_matrix.csv` (only if the template file is present)

Optional overrides (e.g., custom data/output paths):
`python src/round1_pipeline.py data_dir="Data Files" out_dir=outputs ridge_alpha=0.5`

This script trains a simple demand model and produces two deliverables:

- Predicted sell-out volumes for the provided test set
- A price elasticity matrix (own and cross) when a template is supplied

It also produces a lightweight QA report with coverage and sanity checks.

## What It Does

- Builds a closed-form Ridge regression on log(volume) using price, distribution, inventory, and simple seasonality.
- Trains models at three levels: global, brand, and SKU (thresholded by observation counts).
- Scores the test rows using the most specific available model (SKU -> brand -> global).
- Estimates own-price elasticities from SKU-level price coefficients; derives cross-elasticities using a similarity heuristic and bounds.
- Writes outputs to the `outputs/` folder and prints a JSON summary with file paths on completion.

## Expected Inputs

Default input directory is `Data Files` (falls back to `Data` if not found). Expected filenames:

- `Sellout_Train.csv` - training data with target `sales_hectoliters`
- `Sellout_Test_Predict.csv` - test rows to predict
- `Sellout_Prediction_Support_Data.csv` - support features to enrich the test set
- `sku_elasticity_matrix.csv` (optional) - template pairs for elasticity output with columns like `Target SKU`, `Other SKU`, `Manufacturer`, `Elasticity`

Required columns (case-sensitive) used by the pipeline:

- Keys: `date`, `market`, `manufacturer`, `brand`, `sub_brand`, `package`, `package_type`, `capacity_number`
- Features: `avg_price_per_liter`, `numeric_distribution_stores_handling`, `weighted_distribution_tdp_reach`, `inventory_hectoliters`
- Target (train only): `sales_hectoliters`

Derived fields created by the script:

- `ym` (YYYY-MM from `date`)
- `sku_str` (formatted string of brand/sub-brand/package/type/capacity)

## How To Run

From the repository root:

```
python src/round1_pipeline.py
```

With overrides (quoted if paths contain spaces):

```
python src/round1_pipeline.py data_dir="Data Files" out_dir=outputs ridge_alpha=0.5 min_obs_sku=6 min_obs_brand=20
```

### Environment

- Python 3.8+
- `pandas`, `numpy`

Install via pip if needed:

```
pip install pandas numpy
```

## Outputs

All outputs are written to `outputs/` (created if missing):

- `volume_predictions.csv` - identical columns to `Sellout_Test_Predict.csv`; `sales_hectoliters` contains predictions (non-negative)
- `elasticity_matrix.csv` - filled template with `Elasticity` values (only if template file provided)
- `qa_report.md` - coverage, validation stats, and elasticity sanity checks

The script prints a JSON object with these file paths upon success.

## Modeling Details

- Features: log(price), log1p(distribution and inventory), and month seasonality (`sin`, `cos`).
- Model: closed-form Ridge regression with an unregularized intercept.
- Hierarchy: trains global, brand (>= `min_obs_brand`), and SKU (>= `min_obs_sku`) models; prediction uses the most specific available.
- Target transform: fits on log(`sales_hectoliters`); predictions are exponentiated and floored at 0.
- Missing features: imputed in scoring using training-set medians.
- Validation: last month holdout; reports wMAPE and correlation when feasible.

## Elasticity Construction

- Own-price elasticity per SKU: coefficient on `log_price` from the SKU model, bounded to [`own_min`, `own_max`] and forced negative.
- Cross-elasticity: scaled by the magnitude of the target SKU's own elasticity and a token-based SKU similarity score; bounded to [`cross_min`, `cross_max`] and forced positive.
- If a SKU lacks a trained own elasticity, the global median (bounded) is used as a fallback.

## Configuration

These can be overridden via CLI `key=value` pairs:

- Paths/files: `data_dir`, `out_dir`, `train_file`, `test_file`, `test_support_file`, `elasticity_template_file`
- Hyperparameters: `ridge_alpha`, `min_obs_sku`, `min_obs_brand`
- Elasticity bounds: `own_min`, `own_max`, `cross_min`, `cross_max`
- Numerical stability: `eps`

See `src/round1_pipeline.py` for defaults and implementation details.

## Troubleshooting

- File not found: ensure the input directory name and filenames match exactly; use `data_dir=...` to point elsewhere.
- Column errors: verify the datasets include the required columns listed above.
- Empty outputs: if the elasticity template is missing, only predictions and the QA report are produced.
- Insufficient history: if the train set lacks >= 2 months, validation metrics are reported as not computed.

