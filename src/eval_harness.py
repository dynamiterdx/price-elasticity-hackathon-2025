import os
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd

# Reuse the baseline components without changing their behavior
from round1_pipeline import (
    Config as BaseConfig,
    load_train,
    add_derived_columns,
    RidgeClosedForm,
    train_hierarchical_models,
    build_feature_frame,
    tune_level_alphas,
    predict_with_hierarchy as predict_with_hierarchy_live,
)


KEY_FIELDS = [
    "date","market","manufacturer","brand","sub_brand","package","package_type","capacity_number"
]


@dataclass
class EvalConfig:
    n_valid_months: int = 1
    ridge_alpha: float = 1.0


def chronological_mask(df: pd.DataFrame, n_valid: int) -> Tuple[pd.Series, pd.Series]:
    # Strict per-market last-N-months mask
    df = df.copy()
    assert "ym" in df.columns, "ym column missing; run add_derived_columns"
    train_mask = pd.Series(False, index=df.index)
    valid_mask = pd.Series(False, index=df.index)
    for mkt, g in df.groupby("market"):
        yms = [y for y in sorted(g["ym"].dropna().unique()) if isinstance(y, str) and y]
        if not yms:
            continue
        vset = set(yms[-n_valid:])
        vi = g[g["ym"].isin(vset)].index
        ti = g[~g["ym"].isin(vset)].index
        valid_mask.loc[vi] = True
        train_mask.loc[ti] = True
    return train_mask, valid_mask


def build_features(df: pd.DataFrame, include_trend: bool, include_relprice: bool) -> Tuple[pd.DataFrame, List[str]]:
    # Recreate the baseline features, then optionally add trend and relative price indices
    f = pd.DataFrame(index=df.index)
    eps = 1e-6
    f["log_price"] = np.log(np.clip(df["avg_price_per_liter"].astype(float), eps, None))
    f["log_nd"] = np.log1p(np.clip(df["numeric_distribution_stores_handling"].astype(float), 0, None))
    f["log_wd"] = np.log1p(np.clip(df["weighted_distribution_tdp_reach"].astype(float), 0, None))
    f["log_inv"] = np.log1p(np.clip(df["inventory_hectoliters"].astype(float), 0, None))
    mo = pd.to_datetime(df["date"], errors="coerce").dt.month.fillna(0).astype(int)
    f["month_sin"] = np.sin(2 * np.pi * mo / 12.0)
    f["month_cos"] = np.cos(2 * np.pi * mo / 12.0)

    if include_trend:
        # Per-market ordinal month index
        ord_map: Dict[str, Dict[str, int]] = {}
        for mkt, g in df.groupby("market"):
            yms = [y for y in sorted(g["ym"].astype(str).unique()) if y]
            ord_map[mkt] = {ym: i for i, ym in enumerate(yms)}
        f["trend"] = [ord_map.get(m, {}).get(ym, 0) for m, ym in zip(df.get("market", ""), df.get("ym", ""))]

    if include_relprice:
        # Segment: (ym, market, package_type)
        seg_mean = df.groupby(["ym", "market", "package_type"]) ["avg_price_per_liter"].transform("mean")
        f["price_rel_seg"] = df["avg_price_per_liter"].astype(float) / (seg_mean.astype(float) + 1e-6)
        # ABI / non-ABI competitor segment means
        manu = df.get("manufacturer", "").astype(str).str.upper()
        is_abi = manu.eq("ABI")
        seg = df["ym"].astype(str) + "|" + df["market"].astype(str) + "|" + df["package_type"].astype(str)
        tmp = pd.DataFrame({"seg": seg, "avg": df["avg_price_per_liter"].astype(float), "is_abi": is_abi})
        seg_stats = tmp.groupby(["seg", "is_abi"]) ["avg"].transform("mean")
        abi_mean = seg_stats.where(is_abi, np.nan)
        nonabi_mean = seg_stats.where(~is_abi, np.nan)
        seg_all = seg_mean.astype(float)
        f["price_vs_comp_abi"] = df["avg_price_per_liter"].astype(float) / (abi_mean.fillna(seg_all) + 1e-6)
        f["price_vs_comp_nonabi"] = df["avg_price_per_liter"].astype(float) / (nonabi_mean.fillna(seg_all) + 1e-6)

    feature_list = list(f.columns)
    return f, feature_list


def fit_hierarchical_ridge(train_df: pd.DataFrame, alpha: float, use_weights: bool, feature_flags: Dict[str, bool], med: Optional[pd.Series] = None):
    # Train per SKU -> per brand -> global weighted ridge on log target
    eps = 1e-6
    def fit_block(df: pd.DataFrame) -> RidgeClosedForm:
        Xf, feats = build_features(df, feature_flags.get("trend", False), feature_flags.get("relprice", False))
        if med is not None:
            Xf = Xf.fillna(med)
        y = np.log(np.clip(df["sales_hectoliters"].astype(float).values, eps, None))
        w = np.clip(df["sales_hectoliters"].astype(float).values, eps, None) if use_weights else None
        model = RidgeClosedForm(alpha=alpha).fit(Xf.values, y, sample_weight=w)
        model._feature_names = feats  # attach for reference
        return model

    models: Dict[str, Dict] = {}
    # Global
    models["__GLOBAL__"] = {"model": fit_block(train_df)}
    # Brand
    for brand, df_b in train_df.groupby("brand"):
        if len(df_b) >= 20:
            models[f"BRAND::{brand}"] = {"model": fit_block(df_b)}
    # SKU
    for sku, df_s in train_df.groupby("sku_str"):
        if len(df_s) >= 6:
            models[f"SKU::{sku}"] = {"model": fit_block(df_s)}
    return models


def predict_with_hierarchy(row: pd.Series, models: Dict[str, Dict], feature_flags: Dict[str, bool], med: Optional[pd.Series] = None) -> float:
    eps = 1e-6
    Xf, feats = build_features(pd.DataFrame([row]), feature_flags.get("trend", False), feature_flags.get("relprice", False))
    if med is not None:
        Xf = Xf.fillna(med)
    key_sku = f"SKU::{row['sku_str']}"
    key_brand = f"BRAND::{row['brand']}"
    if key_sku in models:
        m = models[key_sku]["model"]
    elif key_brand in models:
        m = models[key_brand]["model"]
    else:
        m = models["__GLOBAL__"]["model"]
    yhat_log = float(m.predict(Xf.values)[0])
    return float(np.exp(yhat_log))


def wmape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true, float)
    y_pred = np.asarray(y_pred, float)
    denom = np.sum(np.abs(y_true)) + 1e-9
    return float(np.sum(np.abs(y_true - y_pred)) / denom)


def adj_r2(y_true: np.ndarray, y_pred: np.ndarray, p: int) -> float:
    y_true = np.asarray(y_true, float)
    y_pred = np.asarray(y_pred, float)
    n = len(y_true)
    if n <= p + 1:
        return np.nan
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2)) + 1e-12
    r2 = 1.0 - ss_res / ss_tot
    return float(1.0 - ((1.0 - r2) * (n - 1)) / max(1, (n - p - 1)))


def per_group_wmape(df_val: pd.DataFrame, y_pred: np.ndarray, group_col: str) -> pd.DataFrame:
    out = df_val.copy()
    out["yhat"] = y_pred
    out["abs_err"] = np.abs(out["sales_hectoliters"].astype(float) - out["yhat"].astype(float))
    grp = out.groupby(group_col).agg(
        vol=("sales_hectoliters", "sum"),
        abs_err=("abs_err", "sum"),
        n=("sales_hectoliters", "size"),
        mean_resid_sign=("abs_err", lambda s: float(np.sign(out.loc[s.index, "yhat"] - out.loc[s.index, "sales_hectoliters"]).mean())),
    )
    grp["wMAPE"] = grp["abs_err"] / (grp["vol"] + 1e-9)
    return grp.sort_values("vol", ascending=False)


def decile_wmape(df_val: pd.DataFrame, y_pred: np.ndarray) -> pd.DataFrame:
    tmp = df_val.copy()
    tmp["yhat"] = y_pred
    sku_vol = tmp.groupby("sku_str")["sales_hectoliters"].sum().sort_values(ascending=False)
    cum = sku_vol.cumsum() / sku_vol.sum()
    # Assign deciles by cumulative volume thresholds
    edges = np.linspace(0, 1, 11)
    labels = [f"D{i}" for i in range(1, 11)]
    assign = pd.Series(index=sku_vol.index, dtype=object)
    for i in range(10):
        lo, hi = edges[i], edges[i+1]
        mask = (cum > lo) & (cum <= hi) if i > 0 else (cum >= lo) & (cum <= hi)
        assign.loc[mask[mask].index] = labels[i]
    tmp = tmp.merge(assign.rename("decile").reset_index().rename(columns={"index": "sku_str"}), on="sku_str", how="left")
    tmp["abs_err"] = np.abs(tmp["sales_hectoliters"].astype(float) - tmp["yhat"].astype(float))
    grp = tmp.groupby("decile").agg(vol=("sales_hectoliters", "sum"), abs_err=("abs_err", "sum"))
    grp["wMAPE"] = grp["abs_err"] / (grp["vol"] + 1e-9)
    return grp


def _wls(P: np.ndarray, y: np.ndarray, w: Optional[np.ndarray]) -> np.ndarray:
    # Weighted least squares with intercept column
    n = P.shape[0]
    X = np.column_stack([np.ones(n), P])
    if w is None:
        A = X.T @ X
        b = X.T @ y
    else:
        W = np.sqrt(np.clip(w.reshape(-1, 1), 1e-8, None))
        Xw = W * X
        yw = W.reshape(-1) * y
        A = Xw.T @ Xw
        b = Xw.T @ yw
    try:
        beta = np.linalg.solve(A, b)
    except np.linalg.LinAlgError:
        beta = np.linalg.pinv(A) @ b
    return beta


def _predict_wls(P: np.ndarray, beta: np.ndarray) -> np.ndarray:
    n = P.shape[0]
    X = np.column_stack([np.ones(n), P])
    return X @ beta


def _months_sorted(df: pd.DataFrame) -> List[str]:
    yms = [y for y in sorted(df["ym"].dropna().astype(str).unique()) if y]
    return yms


def _oof_stack_ridge_lgbm(train_df: pd.DataFrame, feature_flags: Dict[str, bool]) -> Dict:
    """Rolling monthly OOF for hierarchical ridge + LightGBM on baseline features."""
    try:
        import lightgbm as lgb
    except Exception as e:
        raise RuntimeError("LightGBM not installed") from e

    eps = 1e-6
    months = _months_sorted(train_df)
    if len(months) < 3:
        raise RuntimeError("Not enough months for OOF stacking")

    oof_idx: List[int] = []
    oof_ridge: List[float] = []
    oof_lgbm: List[float] = []
    y_true: List[float] = []
    w_true: List[float] = []

    # Precompute features and medians once; fill consistently
    F_all, feat_list = build_features(train_df, feature_flags.get("trend", False), feature_flags.get("relprice", False))
    med_all = F_all.median(numeric_only=True)
    F_all = F_all.fillna(med_all)

    params = dict(objective="regression", learning_rate=0.05, num_leaves=64, feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, min_data_in_leaf=20, verbose=-1)

    for m in months[1:]:
        tr_mask = train_df["ym"] < m
        te_mask = train_df["ym"] == m
        tr = train_df[tr_mask]
        te = train_df[te_mask]
        if tr.empty or te.empty:
            continue
        # Ridge on tr
        models = fit_hierarchical_ridge(tr, alpha=1.0, use_weights=True, feature_flags=feature_flags, med=med_all)
        for i, r in te.iterrows():
            oof_idx.append(i)
            oof_ridge.append(float(predict_with_hierarchy(r, models, feature_flags, med=med_all)))
            y_true.append(float(r["sales_hectoliters"]))
            w_true.append(float(max(eps, r["sales_hectoliters"])))
        # LightGBM on tr
        X_tr = F_all.loc[tr.index].values
        y_tr = np.log(np.clip(tr["sales_hectoliters"].astype(float).values, eps, None))
        w_tr = np.clip(tr["sales_hectoliters"].astype(float).values, eps, None)
        X_te = F_all.loc[te.index].values
        dtrain = lgb.Dataset(X_tr, label=y_tr, weight=w_tr)
        booster = lgb.train(params, dtrain, num_boost_round=800)
        pred_te_lin = np.exp(booster.predict(X_te))
        oof_lgbm.extend(pred_te_lin.tolist())

    # Fit meta on OOF
    P = np.column_stack([np.array(oof_ridge), np.array(oof_lgbm)])
    y_arr = np.array(y_true)
    w_arr = np.array(w_true)
    beta = _wls(P, y_arr, w_arr)

    # Fit full models for validation scoring
    models_full = fit_hierarchical_ridge(train_df, alpha=1.0, use_weights=True, feature_flags=feature_flags, med=med_all)
    dtrain_full = lgb.Dataset(F_all.values, label=np.log(np.clip(train_df["sales_hectoliters"].astype(float).values, eps, None)), weight=np.clip(train_df["sales_hectoliters"].astype(float).values, eps, None))
    booster_full = lgb.train(params, dtrain_full, num_boost_round=800)

    return {
        "beta": beta,
        "models_full": models_full,
        "booster_full": booster_full,
        "feat_median": med_all,
    }


def run_harness(n_valid_months: int = 1, skip_stack: bool = False) -> Dict:
    cfg = BaseConfig()
    train_df = load_train(cfg)
    # Basic data checks
    assert not train_df.empty, "Training data is empty"
    train_df = add_derived_columns(train_df)

    tr_mask, va_mask = chronological_mask(train_df, n_valid_months)
    tr = train_df[tr_mask].copy()
    va = train_df[va_mask].copy()

    def eval_step(use_weights: bool, include_trend: bool, include_relprice: bool, name: str) -> Dict:
        feats_tr, _ = build_features(tr, include_trend, include_relprice)
        med = feats_tr.median(numeric_only=True)
        models = fit_hierarchical_ridge(tr, cfg.ridge_alpha, use_weights, {"trend": include_trend, "relprice": include_relprice}, med=med)
        va2 = va[va["sales_hectoliters"].notna()].copy()
        yhat = []
        for _, r in va2.iterrows():
            yhat.append(predict_with_hierarchy(r, models, {"trend": include_trend, "relprice": include_relprice}, med=med))
        y_true = va2["sales_hectoliters"].astype(float).values
        y_pred = np.array(yhat)
        # Metrics
        feats, _ = build_features(va2, include_trend, include_relprice)
        p = feats.shape[1]
        return {
            "name": name,
            "wmape": wmape(y_true, y_pred),
            "adj_r2": adj_r2(y_true, y_pred, p),
            "per_sku": per_group_wmape(va2, y_pred, "sku_str").reset_index().to_dict("records"),
            "per_segment": per_group_wmape(va2.assign(segment=va2["market"].astype(str) + "|" + va2["package_type"].astype(str)), y_pred, "segment").reset_index().to_dict("records"),
            "deciles": decile_wmape(va2, y_pred).reset_index().to_dict("records"),
        }

    baseline = eval_step(False, False, False, "baseline_ridge")
    step_weights = eval_step(True, False, False, "+weights")

    # Evaluate per-level alpha tuning (tuned on train only, scored on validation)
    try:
        cfg0 = BaseConfig()
        # Ensure derived columns present
        if "ym" not in tr.columns:
            tr2 = add_derived_columns(tr)
        else:
            tr2 = tr.copy()
        if "ym" not in va.columns:
            va2 = add_derived_columns(va)
        else:
            va2 = va.copy()
        a_sku, a_brand, a_glob, _ = tune_level_alphas(tr2, cfg0)
        cfg_per = BaseConfig()
        cfg_per.alpha_sku = a_sku
        cfg_per.alpha_brand = a_brand
        cfg_per.alpha_global = a_glob
        models_per = train_hierarchical_models(tr2, cfg_per)
        F_va = build_feature_frame(va2, cfg_per.eps)
        yhat_per = [predict_with_hierarchy_live(r, F_va.loc[idx].values, models_per) for idx, r in va2.iterrows()]
        y_true_per = va2["sales_hectoliters"].astype(float).values
        feats_va = build_feature_frame(va2, cfg_per.eps)
        p_per = feats_va.shape[1]
        perlevel = {
            "name": "+per_level_alpha",
            "wmape": wmape(y_true_per, np.array(yhat_per)),
            "adj_r2": adj_r2(y_true_per, np.array(yhat_per), p_per),
            "per_sku": per_group_wmape(va2, np.array(yhat_per), "sku_str").reset_index().to_dict("records"),
            "per_segment": per_group_wmape(va2.assign(segment=va2["market"].astype(str) + "|" + va2["package_type"].astype(str)), np.array(yhat_per), "segment").reset_index().to_dict("records"),
            "deciles": decile_wmape(va2, np.array(yhat_per)).reset_index().to_dict("records"),
        }
    except Exception as e:
        perlevel = {"name": "+per_level_alpha", "wmape": np.nan, "adj_r2": np.nan, "error": str(e), "per_sku": [], "per_segment": [], "deciles": []}
    step_rel_only = eval_step(True, False, True, "+relprice_only")
    step_rel_trend = eval_step(True, True, True, "+relprice+trend")

    # Stacked ridge + LightGBM on baseline features
    if not skip_stack:
        try:
            stack = _oof_stack_ridge_lgbm(tr, {"trend": False, "relprice": False})
            F_va, _ = build_features(va, False, False)
            F_va = F_va.fillna(stack["feat_median"]).values
            # Ridge preds on validation
            ridge_va = np.array([predict_with_hierarchy(r, stack["models_full"], {"trend": False, "relprice": False}, med=stack["feat_median"]) for _, r in va.iterrows()]).reshape(-1, 1)
            # LGBM preds on validation
            lgbm_va = np.exp(stack["booster_full"].predict(F_va)).reshape(-1, 1)
            P_va = np.hstack([ridge_va, lgbm_va])
            y_pred_va = _predict_wls(P_va, stack["beta"]) 
            y_true_va = va["sales_hectoliters"].astype(float).values
            step_stack = {
                "name": "+stack_ridge_lgbm",
                "wmape": wmape(y_true_va, y_pred_va),
                "adj_r2": adj_r2(y_true_va, y_pred_va, P_va.shape[1]+1),
                "per_sku": per_group_wmape(va, y_pred_va, "sku_str").reset_index().to_dict("records"),
                "per_segment": per_group_wmape(va.assign(segment=va["market"].astype(str) + "|" + va["package_type"].astype(str)), y_pred_va, "segment").reset_index().to_dict("records"),
                "deciles": decile_wmape(va, y_pred_va).reset_index().to_dict("records"),
            }
        except Exception as e:
            step_stack = {"name": "+stack_ridge_lgbm", "wmape": np.nan, "adj_r2": np.nan, "error": str(e), "per_sku": [], "per_segment": [], "deciles": []}
    else:
        step_stack = {"name": "+stack_ridge_lgbm", "wmape": np.nan, "adj_r2": np.nan, "error": "skipped", "per_sku": [], "per_segment": [], "deciles": []}

    out = {
        "split": {
            "n_valid_months": n_valid_months,
            "train_rows": int(len(tr)),
            "valid_rows": int(len(va)),
            "train_months": int(tr["ym"].nunique()),
            "valid_months": int(va["ym"].nunique()),
        },
        "results": [baseline, step_weights, perlevel, step_rel_only, step_rel_trend, step_stack],
    }
    return out


def write_report(res: Dict, out_path: str):
    lines: List[str] = []
    lines.append("# Evaluation Report – Chronological Split per Market")
    lines.append("")
    s = res["split"]
    lines.append(f"- Train rows: {s['train_rows']}; Valid rows: {s['valid_rows']}; n_valid_months: {s['n_valid_months']}")
    lines.append(f"- Train months: {s['train_months']}; Valid months: {s['valid_months']}")
    lines.append("")
    lines.append("## Metrics by Step")
    lines.append("name, wMAPE, adjR2")
    for r in res["results"]:
        lines.append(f"{r['name']}, {r['wmape']:.4f}, {r['adj_r2']:.4f}")
    lines.append("")
    # Top 20 SKUs by volume – from the last step
    last = res["results"][-1]
    per_sku = pd.DataFrame(last["per_sku"]).sort_values("vol", ascending=False).head(20)
    lines.append("## Top 20 SKUs by Volume (validation)")
    lines.append("sku_str, vol, wMAPE, mean_resid_sign, n")
    for _, row in per_sku.iterrows():
        lines.append(f"{row['sku_str']}, {row['vol']:.2f}, {row['wMAPE']:.4f}, {row['mean_resid_sign']:.3f}, {int(row['n'])}")
    lines.append("")
    # Deciles
    lines.append("## Volume-weighted Deciles (validation)")
    lines.append("decile, vol, wMAPE")
    dec = pd.DataFrame(last["deciles"]).sort_values("decile")
    for _, r in dec.iterrows():
        lines.append(f"{r['decile']}, {r['vol']:.2f}, {r['wMAPE']:.4f}")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


if __name__ == "__main__":
    import sys
    cfg = BaseConfig()
    # Simple CLI: key=value
    args = {k: v for k, v in (arg.split("=", 1) for arg in sys.argv[1:] if "=" in arg)}
    n_valid = int(args.get("n_valid_months", 1))
    skip_stack = args.get("skip_stack", "0") in ("1", "true", "True")
    res = run_harness(n_valid_months=n_valid, skip_stack=skip_stack)
    os.makedirs(cfg.out_dir, exist_ok=True)
    write_report(res, os.path.join(cfg.out_dir, "qa_report.md"))
    print(res)
