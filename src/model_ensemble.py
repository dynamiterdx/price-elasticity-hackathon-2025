from typing import List, Dict, Tuple
import numpy as np
import pandas as pd


def try_import_models():
    mods = {}
    try:
        import xgboost as xgb
        mods["xgb"] = xgb
    except Exception:
        pass
    try:
        import lightgbm as lgb
        mods["lgb"] = lgb
    except Exception:
        pass
    try:
        import catboost as cb
        mods["cb"] = cb
    except Exception:
        pass
    return mods


def fit_xgb(X_tr, y_tr, w_tr, X_va, y_va, w_va, params=None, rounds=500):
    xgb = try_import_models().get("xgb")
    if xgb is None:
        return None
    dtr = xgb.DMatrix(X_tr, label=y_tr, weight=w_tr)
    dva = xgb.DMatrix(X_va, label=y_va, weight=w_va)
    p = {
        "objective": "reg:squarederror",
        "max_depth": 7,
        "eta": 0.05,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "min_child_weight": 1.0,
        "eval_metric": "rmse",
    }
    if params:
        p.update(params)
    watch = [(dtr, "train"), (dva, "valid")]
    bst = xgb.train(p, dtr, num_boost_round=rounds, evals=watch, early_stopping_rounds=50, verbose_eval=False)
    return bst


def predict_xgb(model, X):
    if model is None:
        return None
    import xgboost as xgb
    d = xgb.DMatrix(X)
    return model.predict(d)


def fit_meta_linear(P_tr: np.ndarray, y_tr: np.ndarray, w_tr: np.ndarray) -> np.ndarray:
    # Weighted least squares: min ||W^(1/2)(P b - y)||
    W = np.sqrt(np.clip(w_tr.reshape(-1, 1), 1e-6, None))
    A = W * P_tr
    b = W.reshape(-1) * y_tr.reshape(-1)
    try:
        beta, *_ = np.linalg.lstsq(A, b, rcond=None)
    except Exception:
        beta = np.ones(P_tr.shape[1]) / max(1, P_tr.shape[1])
    return beta


def blend_predictions(preds: List[np.ndarray], beta: np.ndarray) -> np.ndarray:
    if not preds:
        return np.zeros(0)
    P = np.column_stack(preds)
    return P @ beta


def per_sku_bias_correction(df_keys: pd.DataFrame, y_true: np.ndarray, y_hat: np.ndarray) -> Dict[str, float]:
    # Compute mean error per SKU on validation (log-space additive bias)
    corr: Dict[str, float] = {}
    if len(y_true) == 0:
        return corr
    err = y_true - y_hat
    tmp = pd.DataFrame({"sku_str": df_keys["sku_str"].values, "err": err})
    gr = tmp.groupby("sku_str")["err"].mean()
    corr.update(gr.to_dict())
    return corr

