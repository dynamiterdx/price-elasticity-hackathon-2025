import os
import json
import pandas as pd
import numpy as np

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

DATA_DIR = os.environ.get("DATA_DIR", "Data Files")
OUT_DIR = os.environ.get("OUT_DIR", "outputs")

TEST_FILE = os.path.join(DATA_DIR, "Sellout_Test_Predict.csv")
ELT_TMPL = os.path.join(DATA_DIR, "sku_elasticity_matrix.csv")

OWN_MIN, OWN_MAX = -5.0, -0.1
CROSS_MIN, CROSS_MAX = 0.01, 2.0


def header_equals(fp1: str, fp2: str) -> bool:
    h1 = pd.read_csv(fp1, nrows=0)
    h2 = pd.read_csv(fp2, nrows=0)
    return list(h1.columns) == list(h2.columns)


def line_count(path: str) -> int:
    with open(path, "r", encoding="utf-8") as f:
        return sum(1 for _ in f)


def find_candidate_output(pred: bool):
    """Find an output CSV in OUT_DIR matching the expected header.
    If pred=True, match test header; else match elasticity template header.
    Prefer files with populated numeric prediction/elasticity column.
    """
    target_header = pd.read_csv(TEST_FILE, nrows=0).columns.tolist() if pred else pd.read_csv(ELT_TMPL, nrows=0).columns.tolist()
    candidates = []
    for name in os.listdir(OUT_DIR):
        if not name.lower().endswith(".csv"):
            continue
        path = os.path.join(OUT_DIR, name)
        try:
            header = pd.read_csv(path, nrows=0).columns.tolist()
        except Exception:
            continue
        if header == target_header:
            candidates.append(path)
    # Rank candidates by presence of populated numeric column
    best = None
    best_score = -1
    for path in candidates:
        try:
            df = pd.read_csv(path, dtype=str)
            if pred:
                if "sales_hectoliters" in df.columns:
                    vals = pd.to_numeric(df["sales_hectoliters"], errors="coerce")
                    score = int((~vals.isna()).sum())
                else:
                    score = -1
            else:
                if "Elasticity" in df.columns:
                    vals = pd.to_numeric(df["Elasticity"], errors="coerce")
                    score = int((~vals.isna()).sum())
                else:
                    score = -1
            if score > best_score:
                best = path
                best_score = score
        except Exception:
            continue
    return best


def validate_predictions():
    res = {"ok": True, "errors": []}
    pred_file = find_candidate_output(pred=True)
    if not pred_file or not os.path.isfile(pred_file):
        return {"ok": False, "errors": ["No prediction CSV in outputs matches the test header"], "file": pred_file}

    # Header equality
    if not header_equals(TEST_FILE, pred_file):
        res["ok"] = False
        res["errors"].append("Predictions header does not match test header exactly")

    test_df = pd.read_csv(TEST_FILE, dtype=str)
    pred_df = pd.read_csv(pred_file, dtype=str)

    # Row count constraint
    data_rows = len(pred_df)
    total_lines = line_count(pred_file)
    if data_rows != 2804:
        res["ok"] = False
        res["errors"].append(f"Predictions data rows != 2804 (got {data_rows})")
    if total_lines != 2805:
        res["ok"] = False
        res["errors"].append(f"Predictions total lines != 2805 (got {total_lines})")

    # No duplicate keys
    dup_count = pred_df.duplicated(KEY_FIELDS).sum()
    if dup_count != 0:
        res["ok"] = False
        res["errors"].append(f"Predictions contain duplicate keys (count={dup_count})")

    # Keys must be subset of test unique keys; and exact field strings preserved
    test_unique = test_df.drop_duplicates(KEY_FIELDS, keep="first").copy()
    # Left-anti join to find rows in pred that don't exist verbatim in test
    merged = pred_df.merge(test_unique.assign(__flag__=1), on=KEY_FIELDS, how="left")
    not_found = merged[merged["__flag__"].isna()]
    if len(not_found) > 0:
        res["ok"] = False
        res["errors"].append(f"{len(not_found)} prediction rows do not match any test row exactly on key fields (format drift)")

    # sales_hectoliters should be numeric
    try:
        pvals = pd.to_numeric(pred_df["sales_hectoliters"], errors="coerce")
        if pvals.isna().any():
            res["ok"] = False
            res["errors"].append("Some sales_hectoliters values are missing or non-numeric")
    except Exception:
        res["ok"] = False
        res["errors"].append("sales_hectoliters column not present or parse error")

    res["file"] = pred_file
    return res


def validate_elasticities():
    res = {"ok": True, "errors": []}
    elt_out = find_candidate_output(pred=False)
    if not elt_out or not os.path.isfile(elt_out):
        return {"ok": False, "errors": ["No elasticity CSV in outputs matches the template header"], "file": elt_out}

    # Header equality and row count match
    if not header_equals(ELT_TMPL, elt_out):
        res["ok"] = False
        res["errors"].append("Elasticity header does not match template header exactly")

    et = pd.read_csv(ELT_TMPL, dtype=str)
    eo = pd.read_csv(elt_out, dtype=str)
    if len(et) != len(eo):
        res["ok"] = False
        res["errors"].append(f"Elasticity row count mismatch (template {len(et)} vs output {len(eo)})")

    # Elasticity numeric and within sign bounds
    if "Elasticity" in eo.columns:
        elast = pd.to_numeric(eo["Elasticity"], errors="coerce")
        if elast.isna().any():
            res["ok"] = False
            res["errors"].append("Elasticity column contains missing/non-numeric values")
        # Signs
        tcol = eo.columns[0]
        ocol = eo.columns[1]
        own_mask = eo[tcol] == eo[ocol]
        cross_mask = ~own_mask
        if own_mask.any():
            own_vals = elast[own_mask]
            if not ((own_vals < 0).all() and (own_vals >= OWN_MIN).all() and (own_vals <= OWN_MAX + 1e-12).all()):
                res["ok"] = False
                res["errors"].append("Own elasticities outside bounds or wrong sign")
        if cross_mask.any():
            cross_vals = elast[cross_mask]
            if not ((cross_vals > 0).all() and (cross_vals >= CROSS_MIN - 1e-12).all() and (cross_vals <= CROSS_MAX + 1e-12).all()):
                res["ok"] = False
                res["errors"].append("Cross elasticities outside bounds or wrong sign")
    else:
        res["ok"] = False
        res["errors"].append("Elasticity column missing in output")

    res["file"] = elt_out
    return res


def main():
    pred_res = validate_predictions()
    elt_res = validate_elasticities()
    ok = pred_res["ok"] and elt_res["ok"]
    print(json.dumps({
        "ok": ok,
        "predictions": pred_res,
        "elasticities": elt_res,
    }, indent=2))
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
