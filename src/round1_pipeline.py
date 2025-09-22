import os
import sys
import math
import json
from dataclasses import dataclass
from typing import Dict, Tuple, List, Optional

import pandas as pd
import numpy as np


# -----------------------------
# Config and constants
# -----------------------------

@dataclass
class Config:
    data_dir: str = "Data Files"
    out_dir: str = "outputs"
    test_file: str = "Sellout_Test_Predict.csv"
    test_support_file: str = "Sellout_Prediction_Support_Data.csv"
    train_file: str = "Sellout_Train.csv"
    elasticity_template_file: str = "sku_elasticity_matrix.csv"

    # Modeling hyperparameters
    ridge_alpha: float = 1.0  # legacy single alpha (kept for backward compatibility)
    # Per-level alphas (when None, fall back to ridge_alpha)
    alpha_sku: Optional[float] = None
    alpha_brand: Optional[float] = None
    alpha_global: Optional[float] = None
    min_obs_sku: int = 6
    min_obs_brand: int = 20

    # Elasticity bounds
    own_min: float = -5.0
    own_max: float = -0.1
    cross_min: float = 0.01
    cross_max: float = 2.0

    # Numerical stability
    eps: float = 1e-6


# -----------------------------
# Utilities
# -----------------------------

SKU_FIELDS = ["brand", "sub_brand", "package", "package_type", "capacity_number"]
KEY_FIELDS = [
    "date",
    "market",
    "manufacturer",
    "brand",
    "sub_brand",
    "package",
    "package_type",
    "capacity_number",
]


def ensure_out_dir(path: str):
    os.makedirs(path, exist_ok=True)


def parse_date_to_month(s: str) -> Optional[str]:
    try:
        d = pd.to_datetime(s, errors="coerce")
        if pd.isna(d):
            return None
        return f"{d.year:04d}-{d.month:02d}"
    except Exception:
        return None


def make_sku_str(row: pd.Series) -> str:
    # Format capacity with one decimal to match template e.g., 330.0
    try:
        cap = float(row.get("capacity_number", np.nan))
    except Exception:
        cap = np.nan
    cap_str = f"{cap:.1f}" if not np.isnan(cap) else ""
    parts = [
        str(row.get("brand", "")).strip(),
        str(row.get("sub_brand", "")).strip(),
        str(row.get("package", "")).strip(),
        str(row.get("package_type", "")).strip(),
        cap_str,
    ]
    return " ".join([p for p in parts if p != ""]).strip()


def add_derived_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["ym"] = df["date"].astype(str).apply(parse_date_to_month)
    df["sku_str"] = df.apply(make_sku_str, axis=1)
    return df


def safe_log1p(x: pd.Series) -> pd.Series:
    return np.log1p(np.clip(x.astype(float), a_min=0, a_max=None))


def safe_log(x: pd.Series, eps: float) -> pd.Series:
    return np.log(np.clip(x.astype(float), a_min=eps, a_max=None))


def wmape(y_true: np.ndarray, y_pred: np.ndarray, eps: float = 1e-9) -> float:
    denom = np.sum(np.abs(y_true))
    if denom < eps:
        return np.nan
    return float(np.sum(np.abs(y_true - y_pred)) / (denom + eps))


# -----------------------------
# Data loading
# -----------------------------

def find_data_dir(preferred: str) -> str:
    # Prefer the configured path if it exists; fallback to 'Data'
    if os.path.isdir(preferred):
        return preferred
    if os.path.isdir("Data"):
        return "Data"
    return preferred  # return preferred anyway; will error later if missing


def load_train(cfg: Config) -> pd.DataFrame:
    path = os.path.join(cfg.data_dir, cfg.train_file)
    df = pd.read_csv(path)
    df = add_derived_columns(df)
    return df


def load_test_and_support(cfg: Config) -> Tuple[pd.DataFrame, pd.DataFrame]:
    test_path = os.path.join(cfg.data_dir, cfg.test_file)
    supp_path = os.path.join(cfg.data_dir, cfg.test_support_file)
    test_df = pd.read_csv(test_path)
    supp_df = pd.read_csv(supp_path)
    test_df = add_derived_columns(test_df)
    supp_df = add_derived_columns(supp_df)
    return test_df, supp_df


def load_elasticity_template(cfg: Config) -> Optional[pd.DataFrame]:
    path = os.path.join(cfg.data_dir, cfg.elasticity_template_file)
    if os.path.isfile(path):
        try:
            return pd.read_csv(path)
        except Exception:
            return None
    return None


# -----------------------------
# Modeling
# -----------------------------

class RidgeClosedForm:
    """
    Simple L2-regularized linear regression solved via closed form:
      beta = (X'X + alpha*I)^-1 X'y
    with intercept term handled by augmenting X with a column of ones that is NOT regularized.
    """

    def __init__(self, alpha: float = 1.0):
        self.alpha = float(alpha)
        self.coef_: Optional[np.ndarray] = None  # shape (n_features,)
        self.intercept_: float = 0.0

    def fit(self, X: np.ndarray, y: np.ndarray, sample_weight: Optional[np.ndarray] = None):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).reshape(-1)
        n, p = X.shape
        # Add intercept column
        X_ext = np.hstack([np.ones((n, 1)), X])
        # Regularization matrix: do not regularize intercept
        I = np.eye(p + 1)
        I[0, 0] = 0.0
        if sample_weight is not None:
            w = np.asarray(sample_weight, dtype=float).reshape(-1)
            w = np.sqrt(np.clip(w, 1e-8, None))
            Xw = X_ext * w[:, None]
            yw = y * w
            A = Xw.T @ Xw + self.alpha * I
            b = Xw.T @ yw
        else:
            A = X_ext.T @ X_ext + self.alpha * I
            b = X_ext.T @ y
        try:
            beta = np.linalg.solve(A, b)
        except np.linalg.LinAlgError:
            beta = np.linalg.pinv(A) @ b
        self.intercept_ = float(beta[0])
        self.coef_ = beta[1:]
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        return self.intercept_ + X @ self.coef_


FEATURES = [
    "avg_price_per_liter",
    "numeric_distribution_stores_handling",
    "weighted_distribution_tdp_reach",
    "inventory_hectoliters",
]


def build_feature_frame(df: pd.DataFrame, eps: float) -> pd.DataFrame:
    f = pd.DataFrame(index=df.index)
    f["log_price"] = safe_log(df["avg_price_per_liter"], eps)
    f["log_nd"] = safe_log1p(df["numeric_distribution_stores_handling"])
    f["log_wd"] = safe_log1p(df["weighted_distribution_tdp_reach"])
    f["log_inv"] = safe_log1p(df["inventory_hectoliters"])
    # Add simple seasonality via month number scaled
    mo = pd.to_datetime(df["date"], errors="coerce").dt.month.fillna(0).astype(int)
    f["month_sin"] = np.sin(2 * np.pi * mo / 12.0)
    f["month_cos"] = np.cos(2 * np.pi * mo / 12.0)
    # Keep baseline feature set only (no trend or relative price indices)
    return f


def group_min_count(df: pd.DataFrame, key: List[str]) -> int:
    return int(df.groupby(key).size().min() if not df.empty else 0)


def train_hierarchical_models(train_df: pd.DataFrame, cfg: Config) -> Dict[str, Dict]:
    models: Dict[str, Dict] = {}

    # Prepare global fallback model
    y = safe_log(train_df["sales_hectoliters"], cfg.eps)
    Xf = build_feature_frame(train_df, cfg.eps)
    X = Xf.values
    w = np.clip(train_df["sales_hectoliters"].astype(float).values, 1e-6, None)
    a_global = float(cfg.alpha_global) if cfg.alpha_global is not None else float(cfg.ridge_alpha)
    global_model = RidgeClosedForm(alpha=a_global).fit(X, y, sample_weight=w)
    models["__GLOBAL__"] = {
        "model": global_model,
        "coef_names": list(Xf.columns),
    }

    # Brand-level models
    for brand, df_b in train_df.groupby("brand"):
        if len(df_b) < cfg.min_obs_brand:
            continue
        yb = safe_log(df_b["sales_hectoliters"], cfg.eps)
        Xbf = build_feature_frame(df_b, cfg.eps)
        Xb = Xbf.values
        wb = np.clip(df_b["sales_hectoliters"].astype(float).values, 1e-6, None)
        a_brand = float(cfg.alpha_brand) if cfg.alpha_brand is not None else float(cfg.ridge_alpha)
        m = RidgeClosedForm(alpha=a_brand).fit(Xb, yb, sample_weight=wb)
        models[f"BRAND::{brand}"] = {"model": m, "coef_names": list(Xbf.columns)}

    # SKU-level models
    for sku, df_s in train_df.groupby("sku_str"):
        if len(df_s) < cfg.min_obs_sku:
            continue
        ys = safe_log(df_s["sales_hectoliters"], cfg.eps)
        Xsf = build_feature_frame(df_s, cfg.eps)
        Xs = Xsf.values
        ws = np.clip(df_s["sales_hectoliters"].astype(float).values, 1e-6, None)
        a_sku = float(cfg.alpha_sku) if cfg.alpha_sku is not None else float(cfg.ridge_alpha)
        m = RidgeClosedForm(alpha=a_sku).fit(Xs, ys, sample_weight=ws)
        models[f"SKU::{sku}"] = {"model": m, "coef_names": list(Xsf.columns)}

    return models


def predict_with_hierarchy(row: pd.Series, feature_row: np.ndarray, models: Dict[str, Dict]) -> float:
    sku_key = f"SKU::{row['sku_str']}"
    brand_key = f"BRAND::{row['brand']}"
    if sku_key in models:
        m = models[sku_key]["model"]
    elif brand_key in models:
        m = models[brand_key]["model"]
    else:
        m = models["__GLOBAL__"]["model"]
    log_pred = float(m.predict(feature_row.reshape(1, -1))[0])
    pred = max(math.exp(log_pred), 0.0)
    return pred


def time_split_validation(train_df: pd.DataFrame, cfg: Config) -> Tuple[float, float]:
    # Use last calendar month in train as validation
    # Compute ym from date
    # Already added in add_derived_columns
    valid_ym = [ym for ym in train_df["ym"].unique() if isinstance(ym, str) and ym]
    if len(valid_ym) < 2:
        return (np.nan, np.nan)
    last_ym = sorted(valid_ym)[-1]
    mask_valid = train_df["ym"] == last_ym
    mask_train = train_df["ym"].apply(lambda x: isinstance(x, str) and x < last_ym)
    train_part = train_df[mask_train].copy()
    valid_part = train_df[mask_valid].copy()
    if train_part.empty or valid_part.empty:
        return (np.nan, np.nan)

    models = train_hierarchical_models(train_part, cfg)
    Xv = build_feature_frame(valid_part, cfg.eps)
    preds = []
    for i, row in valid_part.iterrows():
        fv = Xv.loc[i].values
        preds.append(predict_with_hierarchy(row, fv, models))
    y_true = valid_part["sales_hectoliters"].values.astype(float)
    y_pred = np.array(preds)
    return wmape(y_true, y_pred), float(np.corrcoef(y_true, y_pred)[0, 1]) if len(y_true) > 1 else (np.nan)


def _adj_r2(y_true: np.ndarray, y_pred: np.ndarray, p: int) -> float:
    n = len(y_true)
    if n <= p + 1:
        return np.nan
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2)) + 1e-12
    r2 = 1.0 - ss_res / ss_tot
    return float(1.0 - ((1.0 - r2) * (n - 1)) / max(1, (n - p - 1)))


def tune_level_alphas(train_df: pd.DataFrame, cfg: Config) -> Tuple[float, float, float, Dict[str, float]]:
    """Tune separate alphas for SKU, brand, and global levels using last-month validation inside train.
    Returns (alpha_sku, alpha_brand, alpha_global, metrics_dict).
    Primary objective: minimize wMAPE; tie-break with higher adj R^2.
    """
    valid_ym = [ym for ym in train_df["ym"].unique() if isinstance(ym, str) and ym]
    if len(valid_ym) < 2:
        a = float(cfg.ridge_alpha)
        return a, a, a, {"wmape": np.nan, "adj_r2": np.nan}
    last_ym = sorted(valid_ym)[-1]
    mask_valid = train_df["ym"] == last_ym
    mask_train = train_df["ym"].apply(lambda x: isinstance(x, str) and x < last_ym)
    tr = train_df[mask_train].copy()
    va = train_df[mask_valid].copy()
    if tr.empty or va.empty:
        a = float(cfg.ridge_alpha)
        return a, a, a, {"wmape": np.nan, "adj_r2": np.nan}

    # Prepare features and weights
    Fv = build_feature_frame(va, cfg.eps)
    p = Fv.shape[1]

    # Expanded grids per level
    grid_sku = [0.05, 0.08, 0.1, 0.2, 0.5, 1.0]
    grid_brand = [0.3, 0.5, 0.7, 1.0, 2.0, 5.0]
    grid_global = [0.5, 1.0, 2.0, 5.0, 10.0, 20.0]

    best = (float(cfg.ridge_alpha), float(cfg.ridge_alpha), float(cfg.ridge_alpha))
    best_wmape = 1e18
    best_adj = -1e18

    # Iterate combinations (<= 216 combos)
    for a_sku in grid_sku:
        for a_brand in grid_brand:
            for a_glob in grid_global:
                cfg_tmp = Config(**{**cfg.__dict__, "alpha_sku": a_sku, "alpha_brand": a_brand, "alpha_global": a_glob})
                models = train_hierarchical_models(tr, cfg_tmp)
                preds = []
                for i, row in va.iterrows():
                    fv = Fv.loc[i].values
                    preds.append(predict_with_hierarchy(row, fv, models))
                y_true = va["sales_hectoliters"].astype(float).values
                y_pred = np.array(preds)
                s = wmape(y_true, y_pred)
                adj = _adj_r2(y_true, y_pred, p)
                if np.isnan(s):
                    continue
                # Primary: wMAPE strictly smaller; tie-breaker: higher adj R^2
                if (s + 1e-9) < best_wmape or (abs(s - best_wmape) <= 1e-9 and adj > best_adj):
                    best_wmape = s
                    best_adj = adj
                    best = (float(a_sku), float(a_brand), float(a_glob))

    return best[0], best[1], best[2], {"wmape": float(best_wmape if best_wmape < 1e18 else np.nan), "adj_r2": float(best_adj if best_adj > -1e17 else np.nan)}


def compute_bias_map(train_df: pd.DataFrame, cfg: Config) -> Dict[str, float]:
    """Compute per-SKU bias correction factor using last-month validation.
    Returns a map sku_str -> multiplicative factor on volume (linear scale).
    """
    valid_ym = [ym for ym in train_df["ym"].unique() if isinstance(ym, str) and ym]
    if len(valid_ym) < 2:
        return {}
    last_ym = sorted(valid_ym)[-1]
    mask_valid = train_df["ym"] == last_ym
    mask_train = train_df["ym"].apply(lambda x: isinstance(x, str) and x < last_ym)
    train_part = train_df[mask_train].copy()
    valid_part = train_df[mask_valid].copy()
    if train_part.empty or valid_part.empty:
        return {}
    models = train_hierarchical_models(train_part, cfg)
    Xv = build_feature_frame(valid_part, cfg.eps)
    preds = []
    for i, row in valid_part.iterrows():
        fv = Xv.loc[i].values
        preds.append(predict_with_hierarchy(row, fv, models))
    y_true = valid_part["sales_hectoliters"].astype(float).values
    y_pred = np.clip(np.array(preds), 1e-6, None)
    ratio = y_true / y_pred
    # Compute per-SKU ratios and shrink to brand/global for stability
    df_b = pd.DataFrame({
        "sku_str": valid_part["sku_str"].values,
        "brand": valid_part["brand"].values,
        "ratio": ratio,
    })
    sku_stats = df_b.groupby("sku_str").agg(ratio=("ratio","median"), n=("ratio","size")).reset_index()
    brand_stats = df_b.groupby("brand").agg(ratio=("ratio","median")).reset_index()
    brand_map = brand_stats.set_index("brand")["ratio"].to_dict()
    global_ratio = float(np.median(ratio)) if len(ratio) else 1.0
    lam = 3.0
    out: Dict[str, float] = {}
    for _, r in sku_stats.iterrows():
        sku = r["sku_str"]
        r_sku = float(r["ratio"]) if not pd.isna(r["ratio"]) else 1.0
        n = int(r["n"]) if not pd.isna(r["n"]) else 0
        brand = df_b.loc[df_b["sku_str"] == sku, "brand"].iloc[0] if (df_b["sku_str"] == sku).any() else None
        r_brand = float(brand_map.get(brand, global_ratio))
        w = n / (n + lam)
        out[sku] = max(0.1, min(10.0, w * r_sku + (1 - w) * r_brand))
    out["__BRAND__"] = brand_map
    out["__GLOBAL__"] = global_ratio
    return out


def tune_alpha(train_df: pd.DataFrame, cfg: Config, grid: Optional[List[float]] = None) -> float:
    if grid is None:
        grid = [0.1, 0.3, 0.7, 1.0, 2.0, 5.0]
    valid_ym = [ym for ym in train_df["ym"].unique() if isinstance(ym, str) and ym]
    if len(valid_ym) < 2:
        return cfg.ridge_alpha
    last_ym = sorted(valid_ym)[-1]
    mask_valid = train_df["ym"] == last_ym
    mask_train = train_df["ym"].apply(lambda x: isinstance(x, str) and x < last_ym)
    train_part = train_df[mask_train].copy()
    valid_part = train_df[mask_valid].copy()
    best = cfg.ridge_alpha
    best_score = 1e18
    for a in grid:
        cfg_tmp = Config(**{**cfg.__dict__, "ridge_alpha": a})
        models = train_hierarchical_models(train_part, cfg_tmp)
        Xv = build_feature_frame(valid_part, cfg.eps)
        preds = []
        for i, row in valid_part.iterrows():
            fv = Xv.loc[i].values
            preds.append(predict_with_hierarchy(row, fv, models))
        y_true = valid_part["sales_hectoliters"].astype(float).values
        y_pred = np.array(preds)
        score = wmape(y_true, y_pred)
        if not np.isnan(score) and score < best_score:
            best_score = score
            best = a
    return best


# -----------------------------
# Elasticities
# -----------------------------

def extract_own_elasticities(train_df: pd.DataFrame, cfg: Config) -> Dict[str, float]:
    """
    Estimate own-price elasticity per SKU as the coefficient on log_price
    from an SKU-level ridge model (with controls). Bounds enforced.
    """
    own: Dict[str, float] = {}
    for sku, df_s in train_df.groupby("sku_str"):
        if len(df_s) < cfg.min_obs_sku:
            continue
        y = safe_log(df_s["sales_hectoliters"], cfg.eps)
        Xf = build_feature_frame(df_s, cfg.eps)
        a_sku = float(cfg.alpha_sku) if cfg.alpha_sku is not None else float(cfg.ridge_alpha)
        m = RidgeClosedForm(alpha=a_sku).fit(Xf.values, y.values)
        # Coef order matches Xf columns
        coef_map = dict(zip(Xf.columns.tolist(), m.coef_.tolist()))
        e = float(coef_map.get("log_price", 0.0))
        # Enforce bounds and sign
        e = max(min(e, cfg.own_max), cfg.own_min)
        # Ensure negative
        if e >= 0:
            e = min(-0.1, cfg.own_max)
        own[sku] = e
    # Global fallback: median own elasticity
    if own:
        med = float(np.median(list(own.values())))
    else:
        med = -1.0
    own["__FALLBACK__"] = max(min(med, cfg.own_max), cfg.own_min)
    return own


def similarity_score(target: str, other: str) -> float:
    # Simple heuristic based on token overlap and capacity closeness
    t_tokens = target.split()
    o_tokens = other.split()
    overlap = len(set(t_tokens[:2]) & set(o_tokens[:2]))  # brand & sub_brand overlap
    score = 0.0
    if overlap == 2:
        score += 0.6
    elif overlap == 1:
        score += 0.35

    # Package + type
    if len(t_tokens) >= 4 and len(o_tokens) >= 4:
        if t_tokens[2] == o_tokens[2]:
            score += 0.15
        if t_tokens[3] == o_tokens[3]:
            score += 0.1

    # Capacity closeness
    try:
        t_cap = float(t_tokens[-1])
        o_cap = float(o_tokens[-1])
        rel_diff = abs(t_cap - o_cap) / max(t_cap, o_cap, 1.0)
        score += max(0.0, 0.2 - 0.2 * rel_diff)  # up to +0.2 if identical
    except Exception:
        pass

    return float(min(score, 1.0))


def build_elasticity_matrix(template_df: pd.DataFrame, own_map: Dict[str, float], cfg: Config) -> pd.DataFrame:
    df = template_df.copy()
    if "Elasticity" not in df.columns:
        df["Elasticity"] = np.nan

    # Normalize column names likely are:
    # Target SKU, Other SKU, Manufacturer, Elasticity
    tcol = "Target SKU" if "Target SKU" in df.columns else df.columns[0]
    ocol = "Other SKU" if "Other SKU" in df.columns else df.columns[1]
    ecol = "Elasticity"

    out_vals: List[float] = []
    for _, row in df.iterrows():
        t_sku = str(row[tcol]).strip()
        o_sku = str(row[ocol]).strip()
        if t_sku == o_sku:
            # Own
            e = own_map.get(t_sku, own_map.get("__FALLBACK__", -1.0))
            e = max(min(e, cfg.own_max), cfg.own_min)
            if e >= 0:
                e = cfg.own_max
            out_vals.append(e)
        else:
            # Cross: proportional to similarity and own magnitude
            base = abs(own_map.get(t_sku, own_map.get("__FALLBACK__", -1.0)))
            sim = similarity_score(t_sku, o_sku)
            e = 0.3 * base * sim  # scale down vs own
            # Enforce bounds and positivity
            e = max(min(e, cfg.cross_max), cfg.cross_min)
            out_vals.append(e)
    df[ecol] = out_vals
    # Final guardrail: fill any remaining NaNs with bounded defaults
    elast = pd.to_numeric(df[ecol], errors="coerce")
    own_mask = df[tcol] == df[ocol]
    cross_mask = ~own_mask
    df.loc[own_mask & elast.isna(), ecol] = max(min(-0.1, cfg.own_max), cfg.own_min)
    df.loc[cross_mask & elast.isna(), ecol] = max(min(0.05, cfg.cross_max), cfg.cross_min)
    return df


# -----------------------------
# Orchestration
# -----------------------------

def run(cfg: Config):
    cfg.data_dir = find_data_dir(cfg.data_dir)
    ensure_out_dir(cfg.out_dir)

    # Load data
    train_df = load_train(cfg)
    test_df, supp_df = load_test_and_support(cfg)

    # 1) Deduplicate test by composite key to ensure <= 2804 rows
    test_unique = test_df.drop_duplicates(KEY_FIELDS, keep="first").copy()

    # 2) Aggregate messy support rows on the same key (mean features)
    supp_cols = [c for c in supp_df.columns if c in (KEY_FIELDS + FEATURES)]
    supp_dedup = (
        supp_df[supp_cols]
        .groupby(KEY_FIELDS, as_index=False)
        .agg({
            "numeric_distribution_stores_handling": "mean",
            "avg_price_per_liter": "mean",
            "inventory_hectoliters": "mean",
            "weighted_distribution_tdp_reach": "mean",
        })
    )

    # 3) Merge features to deduped test
    base_df = pd.merge(
        test_unique,
        supp_dedup,
        on=KEY_FIELDS,
        how="left",
        suffixes=("", "_supp"),
    )
    # 4) Drop rows with no supporting feature info at all (messy data guardrail)
    feat_cols = [
        "numeric_distribution_stores_handling",
        "avg_price_per_liter",
        "inventory_hectoliters",
        "weighted_distribution_tdp_reach",
    ]
    if base_df.shape[0] > 2804:
        n_excess = base_df.shape[0] - 2804
        mask_all_nan = base_df[feat_cols].isna().all(axis=1)
        drop_idx: List[int] = []
        if n_excess > 0:
            nan_idx = list(base_df[mask_all_nan].index)
            take = min(n_excess, len(nan_idx))
            drop_idx.extend(nan_idx[:take])
            n_excess -= take
        if n_excess > 0:
            # Drop additional rows with weakest feature coverage
            coverage = base_df[feat_cols].notna().sum(axis=1)
            # Stable sort to keep determinism
            for idx in coverage.sort_values(kind="mergesort").index:
                if idx in drop_idx:
                    continue
                drop_idx.append(idx)
                n_excess -= 1
                if n_excess == 0:
                    break
        if drop_idx:
            base_df = base_df.drop(index=drop_idx).copy()

    # Hyperparameter tuning: per-level alphas using last-month validation
    try:
        a_sku, a_brand, a_glob, met = tune_level_alphas(train_df, cfg)
        cfg.alpha_sku, cfg.alpha_brand, cfg.alpha_global = a_sku, a_brand, a_glob
    except Exception:
        # Fallback to legacy single alpha tuning
        try:
            best_alpha = tune_alpha(train_df, cfg)
            cfg.ridge_alpha = best_alpha
        except Exception:
            pass
    # Train models using full train for final fit
    models = train_hierarchical_models(train_df, cfg)

    # Predict for deduped test rows
    Xtest = build_feature_frame(base_df, cfg.eps)
    # Impute missing features using training medians
    Xtrain = build_feature_frame(train_df, cfg.eps)
    medians = Xtrain.median(numeric_only=True)
    Xtest = Xtest.fillna(medians)
    preds: List[float] = []
    for i, row in base_df.iterrows():
        fv = Xtest.loc[i].values
        preds.append(predict_with_hierarchy(row, fv, models))

    # Replace NaN preds with 0.0 as conservative fallback
    # Apply per-SKU bias correction from validation (multiplicative on linear scale)
    bias_map = {}
    try:
        bias_map = compute_bias_map(train_df, cfg)
    except Exception:
        bias_map = {}
    preds_bc: List[float] = []
    for i, row in base_df.iterrows():
        sku = row.get("sku_str", "")
        brand = row.get("brand", "")
        factor = 1.0
        if sku in bias_map:
            factor = float(bias_map[sku])
        elif "__BRAND__" in bias_map and brand in bias_map["__BRAND__"]:
            factor = float(bias_map["__BRAND__"][brand])
        elif "__GLOBAL__" in bias_map:
            factor = float(bias_map["__GLOBAL__"])
        preds_bc.append((preds[i] if preds[i] is not None else 0.0) * max(factor, 0.01))

    preds_clean = [0.0 if (p is None or (isinstance(p, float) and (np.isnan(p) or np.isinf(p)))) else float(p) for p in preds_bc]

    # Build a key-to-pred mapping using a numeric capacity join to avoid string format drift
    key_df = base_df[KEY_FIELDS].copy()
    key_df["__cap_num__"] = pd.to_numeric(key_df["capacity_number"], errors="coerce")
    key_df["__pred__"] = preds_clean

    # Sanity: ensure uniqueness by key
    assert key_df.duplicated([
        "date","market","manufacturer","brand","sub_brand","package","package_type","__cap_num__"
    ]).sum() == 0, "Duplicate keys in predictions"
    assert len(key_df) <= 2804, f"Too many rows: {len(key_df)} (>2804)"

    # Read the original test file as strings to preserve exact formatting
    test_path = os.path.join(cfg.data_dir, cfg.test_file)
    orig_test_str = pd.read_csv(test_path, dtype=str)
    orig_unique = orig_test_str.drop_duplicates(KEY_FIELDS, keep="first").copy()
    orig_unique["__cap_num__"] = pd.to_numeric(orig_unique["capacity_number"], errors="coerce")

    # Inner-join to keep only selected 2804 keys while preserving original string fields
    merged = orig_unique.merge(
        key_df[["date","market","manufacturer","brand","sub_brand","package","package_type","__cap_num__","__pred__"]],
        on=["date","market","manufacturer","brand","sub_brand","package","package_type","__cap_num__"],
        how="inner",
        sort=False,
        suffixes=("",""),
    )
    # Assign predictions into the original sales_hectoliters column without touching other fields
    merged["sales_hectoliters"] = merged["__pred__"]
    merged = merged.drop(columns=["__pred__","__cap_num__"], errors="ignore")

    # Save predictions CSV with exactly the original test columns and preserved formatting
    orig_cols = list(pd.read_csv(test_path, nrows=0).columns)
    pred_out_path = os.path.join(cfg.out_dir, "volume_predictions.csv")
    merged[orig_cols].to_csv(pred_out_path, index=False)

    # Elasticity matrix
    template_df = load_elasticity_template(cfg)
    elasticity_out_path = None
    own_map = extract_own_elasticities(train_df, cfg)
    if template_df is not None:
        emat = build_elasticity_matrix(template_df, own_map, cfg)
        elasticity_out_path = os.path.join(cfg.out_dir, "elasticity_matrix.csv")
        emat.to_csv(elasticity_out_path, index=False)

    # QA report
    ym_sorted = sorted([ym for ym in train_df["ym"].dropna().unique() if isinstance(ym, str) and ym])
    date_span = f"{ym_sorted[0]} to {ym_sorted[-1]}" if ym_sorted else ""
    n_rows = len(train_df)
    n_skus = train_df["sku_str"].nunique()
    wmape_val, corr_val = time_split_validation(train_df, cfg)

    # Elasticity sanity ranges
    own_vals = [v for k, v in own_map.items() if k != "__FALLBACK__"]
    own_min = min(own_vals) if own_vals else np.nan
    own_max = max(own_vals) if own_vals else np.nan

    report_lines = []
    report_lines.append("# Round 1 – Price Elasticity QA Report")
    report_lines.append("")
    report_lines.append("## Data Coverage")
    report_lines.append(f"- Train rows: {n_rows}")
    report_lines.append(f"- Unique SKUs: {n_skus}")
    report_lines.append(f"- Date span (monthly): {date_span}")
    report_lines.append("")
    report_lines.append("## Basic Accuracy")
    if not (np.isnan(wmape_val) or np.isnan(corr_val)):
        report_lines.append(f"- Validation wMAPE (last month): {wmape_val:.3f}")
        report_lines.append(f"- Fit indicator (corr y, yhat): {corr_val:.3f}")
    else:
        report_lines.append("- Validation not computed (insufficient time coverage)")
    report_lines.append("")
    report_lines.append("## Elasticity Sanity Checks")
    report_lines.append(f"- Own elasticity count: {len(own_vals)}")
    if own_vals:
        report_lines.append(f"- Own elasticity range: [{own_min:.3f}, {own_max:.3f}] (bounds: [{cfg.own_min}, {cfg.own_max}])")
    if template_df is not None:
        emat = build_elasticity_matrix(template_df.head(100).copy(), own_map, cfg)  # sample to compute ranges fast
        if "Elasticity" in emat.columns and len(emat) > 0:
            e_vals = emat["Elasticity"].values
            cross_vals = e_vals[emat.iloc[:, 0] != emat.iloc[:, 1]]
            if len(cross_vals) > 0:
                report_lines.append(f"- Cross elasticity sample range: [{np.min(cross_vals):.3f}, {np.max(cross_vals):.3f}] (bounds: [{cfg.cross_min}, {cfg.cross_max}])")
    report_lines.append("- Signs enforced: own < 0, cross > 0")
    report_lines.append("- Coverage: one own per SKU present in training; cross per provided template")
    report_lines.append("")
    report_lines.append("## Imputations/Capping")
    report_lines.append("- Logs use eps=1e-6; log1p for distribution/inventory to handle zeros")
    report_lines.append("- Predictions floor at 0.0 (no negative volumes)")
    report_lines.append("- Elasticities clipped to specified bounds")

    qa_out_path = os.path.join(cfg.out_dir, "qa_report.md")
    with open(qa_out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(report_lines))

    print(json.dumps({
        "predictions_csv": pred_out_path,
        "elasticities_csv": elasticity_out_path,
        "qa_report": qa_out_path,
    }, indent=2))


if __name__ == "__main__":
    cfg = Config()
    # Allow basic CLI overrides
    if len(sys.argv) > 1:
        # Accept key=value pairs
        for arg in sys.argv[1:]:
            if "=" in arg:
                k, v = arg.split("=", 1)
                if hasattr(cfg, k):
                    setattr(cfg, k, v)
    run(cfg)
