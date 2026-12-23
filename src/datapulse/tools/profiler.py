"""Stage 1: Large-scale schema profiler and data quality auditor."""

from __future__ import annotations

import csv
import io
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


SENTINEL_TOKENS = {"unknown", "n/a", "na", "null", "none", "?", "-", "nan", ""}
COMMON_TARGET_NAMES = [
    "y",
    "target",
    "label",
    "churn",
    "default",
    "survived",
    "totalamount",
    "total_amount",
    "revenue",
    "sales",
    "price",
    "amount",
    "income",
    "fraud",
    "is_fraud",
    "converted",
    "subscription",
]


def _detect_delimiter(sample_lines: List[str], suffix: str = ".csv") -> str:
    """Infer field delimiter across ',', ';', '\\t', and '|' using row-width consistency."""
    default_sep = "\t" if suffix == ".tsv" else ","
    if not sample_lines:
        return default_sep

    sample_text = "".join(sample_lines)
    best_sep = default_sep
    best_score: Optional[Tuple[float, int, int]] = None

    for cand in (",", ";", "\t", "|"):
        try:
            rows = [r for r in csv.reader(io.StringIO(sample_text), delimiter=cand) if r]
        except csv.Error:
            continue
        if not rows:
            continue
        header_cols = len(rows[0])
        if header_cols < 2:
            continue
        if len(rows) == 1:
            consistency = 1.0
        else:
            body_lens = [len(r) for r in rows[1:]]
            consistency = sum(1 for n in body_lens if n == header_cols) / len(body_lens)
        tsv_bonus = 1 if (suffix == ".tsv" and cand == "\t") else 0
        score = (round(consistency, 4), tsv_bonus, header_cols)
        if best_score is None or score > best_score:
            best_score = score
            best_sep = cand

    return best_sep


def load_dataframe(path: str | Path) -> pd.DataFrame:
    """Load CSV, TSV, Parquet, or Excel file robustly with delimiter and encoding fallback."""
    file_path = Path(path)
    suffix = file_path.suffix.lower()
    if suffix == ".parquet":
        return pd.read_parquet(file_path)
    if suffix == ".xlsx":
        return pd.read_excel(file_path, engine="openpyxl")
    if suffix == ".xls":
        return pd.read_excel(file_path)

    # Delimited text (CSV/TSV): try CJK encodings (GB18030/GBK) before the lossless latin1 fallback
    last_sep = "\t" if suffix == ".tsv" else ","
    for enc in ("utf-8-sig", "utf-8", "gb18030", "gbk", "latin1"):
        try:
            sample_lines: List[str] = []
            chars_read = 0
            with open(file_path, "r", encoding=enc, errors="strict", newline="") as fh:
                while len(sample_lines) < 25 and chars_read < 65_536:
                    line = fh.readline()
                    if not line:
                        break
                    chars_read += len(line)
                    if line.strip():
                        sample_lines.append(line)
            sep = _detect_delimiter(sample_lines, suffix=suffix)
            last_sep = sep
            return pd.read_csv(file_path, sep=sep, encoding=enc, low_memory=False)
        except (UnicodeDecodeError, pd.errors.ParserError):
            continue
    return pd.read_csv(file_path, sep=last_sep, encoding="latin1", low_memory=False)


def _shannon_entropy(series: pd.Series) -> float:
    probs = series.value_counts(normalize=True, dropna=True).values
    if len(probs) == 0:
        return 0.0
    return float(-np.sum(probs * np.log2(np.clip(probs, 1e-12, 1.0))))


def _try_datetime_ratio(series: pd.Series) -> float:
    if pd.api.types.is_datetime64_any_dtype(series):
        return 1.0
    if not (pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series)):
        return 0.0
    sample = series.dropna().astype(str).str.strip().head(500)
    if sample.empty:
        return 0.0
    # Avoid misclassifying pure numeric strings or short month names (e.g. "may", "jun") as timestamps
    if sample.str.fullmatch(r"-?\d+(\.\d+)?").mean() > 0.5:
        return 0.0
    if sample.str.contains(r"\d", regex=True).mean() < 0.8:
        return 0.0
    parsed = pd.to_datetime(sample, errors="coerce", format="mixed")
    return float(parsed.notna().mean())


def detect_commerce_schema(df: pd.DataFrame) -> Dict[str, Optional[str]]:
    """Detect common transactional e-commerce columns (Invoice, Quantity, Price, Customer, Date)."""
    lower_map = {c.lower().replace(" ", "").replace("_", ""): c for c in df.columns}
    qty_col = next((lower_map[k] for k in ("quantity", "qty") if k in lower_map), None)
    price_col = next(
        (lower_map[k] for k in ("unitprice", "price", "itemprice") if k in lower_map), None
    )
    invoice_col = next(
        (lower_map[k] for k in ("invoiceno", "invoice", "orderid") if k in lower_map), None
    )
    customer_col = next(
        (lower_map[k] for k in ("customerid", "userid", "clientid") if k in lower_map), None
    )
    date_col = next(
        (lower_map[k] for k in ("invoicedate", "orderdate", "date", "timestamp") if k in lower_map),
        None,
    )
    country_col = next(
        (lower_map[k] for k in ("country", "region", "market") if k in lower_map), None
    )
    return {
        "quantity": qty_col,
        "unit_price": price_col,
        "invoice": invoice_col,
        "customer": customer_col,
        "date": date_col,
        "country": country_col,
    }


def compute_quality_score(
    n_rows: int,
    n_cols: int,
    missing_pct: float,
    duplicate_pct: float,
    anomaly_pct: float,
    sentinel_pct: float,
) -> Dict[str, float]:
    """Compute interpretable 0-100 Data Quality Score across 4 standard dimensions."""
    completeness = max(0.0, 100.0 * (1.0 - min(missing_pct * 1.5, 1.0)))
    uniqueness = max(0.0, 100.0 * (1.0 - min(duplicate_pct * 4.0, 1.0)))
    validity = max(0.0, 100.0 * (1.0 - min(anomaly_pct * 3.0, 1.0)))
    consistency = max(0.0, 100.0 * (1.0 - min(sentinel_pct * 3.0, 1.0)))
    overall = round(
        0.35 * completeness + 0.20 * uniqueness + 0.25 * validity + 0.20 * consistency, 2
    )
    return {
        "overall": overall,
        "completeness": round(completeness, 2),
        "uniqueness": round(uniqueness, 2),
        "validity": round(validity, 2),
        "consistency": round(consistency, 2),
    }


def infer_target_and_task(
    df: pd.DataFrame,
    user_target: Optional[str],
    column_profiles: Dict[str, Dict[str, Any]],
    commerce_schema: Dict[str, Optional[str]],
) -> Tuple[Optional[str], str, str]:
    """Infer analysis target column and ML task type cleanly."""
    target = user_target if (user_target and user_target in df.columns) else None
    reason = "User-specified target column."

    if target is None:
        # Check if transactional commerce dataset -> synthesize TotalAmount as target
        if commerce_schema["quantity"] and commerce_schema["unit_price"]:
            return (
                "TotalAmount",
                "regression",
                f"Detected e-commerce transaction schema ({commerce_schema['quantity']} × "
                f"{commerce_schema['unit_price']}); derived `TotalAmount` as primary revenue regression target.",
            )

        # Match well-known target names
        lower_cols = {c.lower(): c for c in df.columns}
        for name in COMMON_TARGET_NAMES:
            if name in lower_cols:
                target = lower_cols[name]
                reason = f"Matched standard target column name `{target}`."
                break

    if target is None:
        # Fallback: pick last non-ID numeric or low-cardinality categorical column
        for col in reversed(df.columns):
            sem = column_profiles[col]["semantic_type"]
            if sem in ("binary", "categorical", "numeric_continuous"):
                target = col
                reason = f"Selected trailing non-ID column `{target}` ({sem}) as default target."
                break

    if target is None or target not in df.columns:
        return None, "unsupervised", "No supervised target column detected; defaulting to clustering."

    s = df[target].dropna()
    nunique = int(s.nunique())
    if nunique <= 1:
        return None, "unsupervised", f"Column `{target}` has constant values; switching to unsupervised."
    if nunique == 2:
        return target, "binary_classification", reason
    if pd.api.types.is_numeric_dtype(s) and nunique > 15:
        return target, "regression", reason
    if nunique <= 15:
        return target, "multiclass_classification", reason
    return target, "regression", reason


def profile_dataset(
    df: pd.DataFrame,
    dataset_name: str,
    user_target: Optional[str] = None,
) -> Dict[str, Any]:
    """Generate a comprehensive statistical and structural profile of a large-scale DataFrame."""
    n_rows, n_cols = int(df.shape[0]), int(df.shape[1])
    mem_mb = round(float(df.memory_usage(deep=True).sum()) / (1024 * 1024), 2)
    dup_rows = int(df.duplicated().sum())
    dup_pct = dup_rows / max(n_rows, 1)

    total_cells = max(n_rows * n_cols, 1)
    total_missing = int(df.isna().sum().sum())
    missing_pct = total_missing / total_cells

    commerce_schema = detect_commerce_schema(df)

    col_profiles: Dict[str, Dict[str, Any]] = {}
    numeric_cols: List[str] = []
    categorical_cols: List[str] = []
    datetime_cols: List[str] = []
    id_cols: List[str] = []

    total_sentinel_cells = 0
    total_anomaly_cells = 0
    numeric_cell_count = 0

    for col in df.columns:
        s = df[col]
        miss_cnt = int(s.isna().sum())
        miss_rate = round(miss_cnt / max(n_rows, 1), 4)
        nunique = int(s.nunique(dropna=True))
        unique_ratio = round(nunique / max(n_rows - miss_cnt, 1), 4)
        dtype_str = str(s.dtype)

        entry: Dict[str, Any] = {
            "dtype": dtype_str,
            "missing_count": miss_cnt,
            "missing_pct": round(miss_rate * 100.0, 2),
            "nunique": nunique,
            "unique_ratio": unique_ratio,
        }

        is_num = pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s)
        dt_ratio = 0.0 if is_num else _try_datetime_ratio(s)

        if dt_ratio >= 0.85:
            sem_type = "datetime"
            datetime_cols.append(col)
            parsed = pd.to_datetime(s, errors="coerce", format="mixed")
            entry["min_date"] = str(parsed.min()) if parsed.notna().any() else None
            entry["max_date"] = str(parsed.max()) if parsed.notna().any() else None
            entry["span_days"] = (
                int((parsed.max() - parsed.min()).days) if parsed.notna().any() else 0
            )
        elif is_num:
            non_null = s.dropna().astype(float)
            numeric_cell_count += len(non_null)
            col_lower = col.lower()
            is_id_like = (
                any(tok in col_lower for tok in ("id", "code", "zip", "phone"))
                and unique_ratio > 0.01
                and nunique > 50
            )
            if is_id_like:
                sem_type = "id_or_text"
                id_cols.append(col)
            elif nunique == 2:
                sem_type = "binary"
                numeric_cols.append(col)
            elif nunique <= 15:
                sem_type = "numeric_discrete"
                numeric_cols.append(col)
            else:
                sem_type = "numeric_continuous"
                numeric_cols.append(col)

            if len(non_null) > 0:
                q01, q25, q50, q75, q99 = np.percentile(non_null, [1, 25, 50, 75, 99])
                iqr = float(q75 - q25)
                lower_fence = q25 - 3.0 * iqr
                upper_fence = q75 + 3.0 * iqr
                extreme_outliers = (
                    int(((non_null < lower_fence) | (non_null > upper_fence)).sum())
                    if iqr > 0
                    else 0
                )
                neg_cnt = int((non_null < 0).sum())
                zero_cnt = int((non_null == 0).sum())
                if not is_id_like:
                    total_anomaly_cells += extreme_outliers + (
                        neg_cnt if any(k in col_lower for k in ("price", "qty", "quantity", "age", "duration")) else 0
                    )
                skew_val = float(non_null.skew()) if len(non_null) > 2 else 0.0
                kurt_val = float(non_null.kurt()) if len(non_null) > 3 else 0.0
                entry.update(
                    {
                        "mean": round(float(non_null.mean()), 4),
                        "std": round(float(non_null.std()), 4) if len(non_null) > 1 else 0.0,
                        "min": round(float(non_null.min()), 4),
                        "p01": round(float(q01), 4),
                        "q25": round(float(q25), 4),
                        "median": round(float(q50), 4),
                        "q75": round(float(q75), 4),
                        "p99": round(float(q99), 4),
                        "max": round(float(non_null.max()), 4),
                        "iqr": round(iqr, 4),
                        "skewness": round(0.0 if math.isnan(skew_val) else skew_val, 3),
                        "kurtosis": round(0.0 if math.isnan(kurt_val) else kurt_val, 3),
                        "negative_count": neg_cnt,
                        "zero_count": zero_cnt,
                        "extreme_outlier_count": extreme_outliers,
                        "extreme_outlier_pct": round(extreme_outliers / len(non_null) * 100.0, 2),
                    }
                )
        else:
            # Categorical / text / ID
            str_s = s.dropna().astype(str).str.strip()
            sentinel_cnt = int(str_s.str.lower().isin(SENTINEL_TOKENS).sum())
            total_sentinel_cells += sentinel_cnt
            entry["sentinel_count"] = sentinel_cnt
            entry["sentinel_pct"] = round(sentinel_cnt / max(n_rows, 1) * 100.0, 2)

            if nunique == 2:
                sem_type = "binary"
                categorical_cols.append(col)
            elif unique_ratio > 0.35 and nunique > 100:
                sem_type = "id_or_text"
                id_cols.append(col)
            elif any(tok in col.lower() for tok in ("invoice", "stockcode", "description", "id")) and nunique > 100:
                sem_type = "id_or_text"
                id_cols.append(col)
            else:
                sem_type = "categorical"
                categorical_cols.append(col)

            top_vals = str_s.value_counts().head(5).to_dict()
            entry["top_values"] = {str(k): int(v) for k, v in top_vals.items()}
            entry["entropy_bits"] = round(_shannon_entropy(str_s), 3)

        entry["semantic_type"] = sem_type
        col_profiles[col] = entry

    # Detect cancelled invoices in commerce datasets
    cancelled_invoice_count = 0
    if commerce_schema["invoice"] and commerce_schema["invoice"] in df.columns:
        inv_s = df[commerce_schema["invoice"]].astype(str).str.strip()
        cancelled_invoice_count = int(inv_s.str.upper().str.startswith("C").sum())
        total_anomaly_cells += cancelled_invoice_count

    anomaly_pct = total_anomaly_cells / max(numeric_cell_count + n_rows, 1)
    sentinel_pct = total_sentinel_cells / max(total_cells, 1)
    quality = compute_quality_score(
        n_rows, n_cols, missing_pct, dup_pct, anomaly_pct, sentinel_pct
    )

    inferred_target, inferred_task, target_reason = infer_target_and_task(
        df, user_target, col_profiles, commerce_schema
    )

    return {
        "dataset_name": dataset_name,
        "n_rows": n_rows,
        "n_cols": n_cols,
        "memory_mb": mem_mb,
        "duplicate_rows": dup_rows,
        "duplicate_pct": round(dup_pct * 100.0, 2),
        "total_missing_cells": total_missing,
        "missing_cell_pct": round(missing_pct * 100.0, 2),
        "total_sentinel_cells": total_sentinel_cells,
        "sentinel_cell_pct": round(sentinel_pct * 100.0, 2),
        "cancelled_invoice_rows": cancelled_invoice_count,
        "quality_score": quality,
        "numeric_cols": numeric_cols,
        "categorical_cols": categorical_cols,
        "datetime_cols": datetime_cols,
        "id_cols": id_cols,
        "commerce_schema": commerce_schema,
        "inferred_target": inferred_target,
        "inferred_task": inferred_task,
        "target_inference_reason": target_reason,
        "columns": col_profiles,
    }
