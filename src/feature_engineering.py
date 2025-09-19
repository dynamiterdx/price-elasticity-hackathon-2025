import numpy as np
import pandas as pd
from typing import Dict, Tuple, List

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

FEATURE_SOURCE = [
    "avg_price_per_liter",
    "numeric_distribution_stores_handling",
    "weighted_distribution_tdp_reach",
    "inventory_hectoliters",
]


def parse_ym(s: str) -> str:
    d = pd.to_datetime(s, errors="coerce")
    if pd.isna(d):
        return ""
    return f"{d.year:04d}-{d.month:02d}"


def add_time_keys(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["ym"] = df["date"].astype(str).apply(parse_ym)
    # Trend index per market
    df["ym_ord"] = (
        df.groupby("market")["ym"].transform(lambda s: pd.factorize(s)[0]).astype(float)
    )
    # Seasonality
    mo = pd.to_datetime(df["date"], errors="coerce").dt.month.fillna(0).astype(int)
    df["month_sin"] = np.sin(2 * np.pi * mo / 12.0)
    df["month_cos"] = np.cos(2 * np.pi * mo / 12.0)
    return df


def add_sku_str(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    def mk(row):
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
    df["sku_str"] = df.apply(mk, axis=1)
    return df


def attach_macros(df: pd.DataFrame, macros: pd.DataFrame | None) -> pd.DataFrame:
    if macros is None or macros.empty:
        df = df.copy()
        df["macro_index"] = 0.0
        return df
    # Expect macros with columns: ym, market, macro_index (fallback to simple index)
    m = macros.copy()
    # Try to parse a reasonable index from IHS or other columns
    if "date" in m.columns and "market" in m.columns:
        m["ym"] = m["date"].astype(str).apply(parse_ym)
    elif "ym" not in m.columns:
        return df.assign(macro_index=0.0)
    if "macro_index" not in m.columns:
        # Build an index placeholder by normalizing any numeric column
        num_cols = m.select_dtypes(include=[np.number]).columns.tolist()
        if num_cols:
            col = num_cols[0]
            mi = m[col].astype(float)
            mi = (mi - mi.mean()) / (mi.std() + 1e-6)
            m["macro_index"] = mi
        else:
            m["macro_index"] = 0.0
    keep = [c for c in ["market", "ym", "macro_index"] if c in m.columns]
    m = m[keep].drop_duplicates([c for c in keep if c != "macro_index"], keep="last")
    out = df.merge(m, on=[c for c in ["market", "ym"] if c in df.columns and c in m.columns], how="left")
    out["macro_index"] = out["macro_index"].fillna(0.0)
    return out


def segment_keys(df: pd.DataFrame) -> pd.Series:
    # Segment by market + package_type for simplicity
    return df["market"].astype(str) + "|" + df["package_type"].astype(str)


def compute_segment_price(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["segment"] = segment_keys(df)
    df["seg_avg_price"] = (
        df.groupby(["ym", "segment"]) ["avg_price_per_liter"].transform("mean")
    )
    df["price_rel_seg"] = df["avg_price_per_liter"] / (df["seg_avg_price"] + 1e-6)
    return df


def compute_competitor_price(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["segment"] = segment_keys(df)
    # ABI group vs non-ABI competitor group within segment
    is_abi = df["manufacturer"].astype(str).str.upper().eq("ABI")
    df["comp_price_abi"] = (
        df.groupby(["ym", "segment"]) ["avg_price_per_liter"].transform("mean")
    )  # placeholder overall
    # Compute ABI and non-ABI segment means separately
    seg_abi = (
        df.assign(__is_abi__=is_abi)
          .groupby(["ym", "segment", "__is_abi__"]) ["avg_price_per_liter"].mean().rename("seg_price").reset_index()
    )
    seg_wide = seg_abi.pivot(index=["ym", "segment"], columns="__is_abi__", values="seg_price").rename(columns={True: "abi", False: "nonabi"}).reset_index()
    out = df.merge(seg_wide, on=["ym", "segment"], how="left")
    out["seg_price_abi"] = out["abi"].fillna(out["avg_price_per_liter"])  # fallback
    out["seg_price_nonabi"] = out["nonabi"].fillna(out["avg_price_per_liter"])  # fallback
    out["price_vs_comp_abi"] = out["avg_price_per_liter"] / (out["seg_price_abi"] + 1e-6)
    out["price_vs_comp_nonabi"] = out["avg_price_per_liter"] / (out["seg_price_nonabi"] + 1e-6)
    return out


def build_lags(train: pd.DataFrame, cols: List[str], lags: List[int]) -> pd.DataFrame:
    df = train.copy()
    df = df.sort_values(["sku_str", "ym"]).reset_index(drop=True)
    for c in cols:
        for L in lags:
            df[f"{c}_lag{L}"] = df.groupby("sku_str")[c].shift(L)
        # rolling mean over 3 periods
        df[f"{c}_roll3"] = df.groupby("sku_str")[c].shift(1).rolling(3, min_periods=1).mean().reset_index(level=0, drop=True)
    return df


def build_cover(train: pd.DataFrame) -> pd.DataFrame:
    df = train.copy()
    df["cover_ratio"] = df["inventory_hectoliters"] / (df["sales_hectoliters"] + 1e-6)
    return df


def fit_feature_space(train: pd.DataFrame, macros: pd.DataFrame | None) -> Tuple[pd.DataFrame, pd.Series, pd.Series, Dict]:
    # Preprocess
    df = add_time_keys(add_sku_str(train))
    df = compute_segment_price(df)
    df = compute_competitor_price(df)
    df = build_cover(df)
    df = build_lags(df, ["sales_hectoliters", "numeric_distribution_stores_handling", "weighted_distribution_tdp_reach"], lags=[1, 3])
    df = attach_macros(df, macros)
    # Feature matrix
    feats = [
        "avg_price_per_liter",
        "price_rel_seg",
        "price_vs_comp_abi",
        "price_vs_comp_nonabi",
        "numeric_distribution_stores_handling",
        "weighted_distribution_tdp_reach",
        "inventory_hectoliters",
        "cover_ratio",
        "sales_hectoliters_lag1",
        "sales_hectoliters_lag3",
        "numeric_distribution_stores_handling_lag1",
        "weighted_distribution_tdp_reach_lag1",
        "sales_hectoliters_roll3",
        "month_sin","month_cos","ym_ord","macro_index",
    ]
    X = df[feats].copy()
    # Target and weights
    y = np.log(np.clip(df["sales_hectoliters"].astype(float).values, a_min=1e-6, a_max=None))
    w = np.clip(df["sales_hectoliters"].astype(float).values, a_min=1e-6, a_max=None)
    meta = {
        "features": feats,
        "df": df[["ym","sku_str","brand","manufacturer","market"]],
    }
    return X, pd.Series(y), pd.Series(w), meta


def build_scoring_space(base_df: pd.DataFrame, train_hist: pd.DataFrame, macros: pd.DataFrame | None, feature_list: List[str]) -> pd.DataFrame:
    # base_df includes KEY_FIELDS + support features
    df = add_time_keys(add_sku_str(base_df))
    df = compute_segment_price(df)
    df = compute_competitor_price(df)
    # Lags from last observed train values per SKU (carry forward)
    hist = add_time_keys(add_sku_str(train_hist))
    hist = hist.sort_values(["sku_str", "ym"]).reset_index(drop=True)
    last = hist.groupby("sku_str").tail(3).copy()
    # Compute lag1, lag3, roll3 based on last entries
    lag1 = last.groupby("sku_str")["sales_hectoliters"].nth(-1)
    lag2 = last.groupby("sku_str")["sales_hectoliters"].nth(-2)
    lag3 = last.groupby("sku_str")["sales_hectoliters"].nth(-3)
    roll3 = last.groupby("sku_str")["sales_hectoliters"].apply(lambda s: s.shift(1).rolling(3, min_periods=1).mean().iloc[-1] if len(s) else np.nan)
    nd_lag1 = last.groupby("sku_str")["numeric_distribution_stores_handling"].nth(-1)
    wd_lag1 = last.groupby("sku_str")["weighted_distribution_tdp_reach"].nth(-1)
    lag_df = pd.DataFrame({
        "sales_hectoliters_lag1": lag1,
        "sales_hectoliters_lag3": lag3,
        "sales_hectoliters_roll3": roll3,
        "numeric_distribution_stores_handling_lag1": nd_lag1,
        "weighted_distribution_tdp_reach_lag1": wd_lag1,
    }).reset_index()
    df = df.merge(lag_df, on="sku_str", how="left")
    df["cover_ratio"] = df["inventory_hectoliters"] / (1e-6 + df.get("sales_hectoliters_lag1", 0).fillna(0) + 1e-6)
    df = attach_macros(df, macros)
    # Ensure all required features exist
    for c in feature_list:
        if c not in df.columns:
            df[c] = 0.0
    X = df[feature_list].copy()
    return X

