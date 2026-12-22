"""Stage 2: Schema-aware automated data cleaning with quantitative quality audit."""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

from datapulse.state import CleaningStrategy
from datapulse.tools.profiler import compute_quality_score


def build_heuristic_strategy(profile: Dict[str, Any]) -> CleaningStrategy:
    """Derive a sensible default CleaningStrategy from the dataset profile."""
    commerce = profile.get("commerce_schema", {})
    is_commerce = bool(commerce.get("quantity") and commerce.get("unit_price"))
    return CleaningStrategy(
        drop_duplicates=True,
        missing_col_drop_threshold=0.60,
        remove_negative_target=is_commerce,
        winsorize_outliers=True,
        iqr_multiplier=3.0,
        parse_datetimes=True,
        rationale=(
            "E-commerce transactional data detected: filter cancelled ('C') invoices, non-positive "
            "quantities/prices, exact duplicates, and extreme wholesale outliers via Winsorization."
            if is_commerce
            else "Standard tabular cleaning: normalize sentinel strings, deduplicate rows, "
            "drop sparse columns (>60% missing), impute numerics/categoricals, and cap 3×IQR outliers."
        ),
    )


def clean_dataset(
    df: pd.DataFrame,
    profile: Dict[str, Any],
    strategy: CleaningStrategy,
    target_column: str | None = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Execute automated cleaning pipeline and return (cleaned_df, audit_report)."""
    raw_rows, raw_cols = int(df.shape[0]), int(df.shape[1])
    raw_mem_mb = round(float(df.memory_usage(deep=True).sum()) / (1024 * 1024), 2)
    raw_missing = int(df.isna().sum().sum())
    raw_quality = profile["quality_score"]

    cleaned = df.copy()
    steps: List[Dict[str, Any]] = []

    # 1. Strip whitespace & replace sentinel strings on string/object columns
    sentinel_lower = {s.lower() for s in strategy.sentinel_strings}
    sentinel_replaced = 0
    sentinel_cols_flagged: List[str] = []
    sentinel_touched_cols: set[str] = set()
    for col in cleaned.columns:
        if pd.api.types.is_object_dtype(cleaned[col]) or pd.api.types.is_string_dtype(cleaned[col]):
            stripped = cleaned[col].astype("string").str.strip()
            mask = stripped.str.lower().isin(sentinel_lower)
            cnt = int(mask.sum())
            if cnt > 0:
                sentinel_replaced += cnt
                sentinel_touched_cols.add(col)
                rate = cnt / max(len(cleaned), 1)
                # Keep informative missingness indicator (2%~90%) and preserve column as explicit category
                if 0.02 <= rate <= 0.90 and col != target_column:
                    cleaned[f"{col}_was_unknown"] = mask.fillna(False).astype(np.int8)
                    sentinel_cols_flagged.append(col)
                stripped = stripped.mask(mask, pd.NA)
            cleaned[col] = stripped
    if sentinel_replaced > 0:
        steps.append(
            {
                "step": "Sentinel Normalization",
                "detail": f"Normalized {sentinel_replaced:,} sentinel strings ({', '.join(strategy.sentinel_strings[:4])}...) into structured missing values; created {len(sentinel_cols_flagged)} missingness indicators.",
                "rows_affected": sentinel_replaced,
            }
        )

    # 2. Exact deduplication
    dup_removed = 0
    if strategy.drop_duplicates:
        before = len(cleaned)
        cleaned = cleaned.drop_duplicates().reset_index(drop=True)
        dup_removed = before - len(cleaned)
        if dup_removed > 0:
            steps.append(
                {
                    "step": "Exact Deduplication",
                    "detail": f"Removed {dup_removed:,} exact duplicate rows ({dup_removed / max(before, 1) * 100:.2f}%).",
                    "rows_affected": dup_removed,
                }
            )

    # 3. Domain-specific e-commerce hygiene (cancelled invoices & invalid qty/price)
    commerce = profile.get("commerce_schema", {})
    cancelled_removed = 0
    invalid_tx_removed = 0
    inv_col = commerce.get("invoice")
    qty_col = commerce.get("quantity")
    price_col = commerce.get("unit_price")
    if inv_col and inv_col in cleaned.columns and qty_col and price_col:
        inv_mask = cleaned[inv_col].astype("string").str.upper().str.startswith("C").fillna(False)
        cancelled_removed = int(inv_mask.sum())
        if cancelled_removed > 0:
            cleaned = cleaned.loc[~inv_mask].copy()
            steps.append(
                {
                    "step": "Cancelled Transaction Filtering",
                    "detail": f"Filtered {cancelled_removed:,} cancelled/credit-note rows (`{inv_col}` prefixed with 'C').",
                    "rows_affected": cancelled_removed,
                }
            )
        qty_num = pd.to_numeric(cleaned[qty_col], errors="coerce")
        price_num = pd.to_numeric(cleaned[price_col], errors="coerce")
        valid_mask = (qty_num > 0) & (price_num > 0)
        invalid_tx_removed = int((~valid_mask).sum())
        if invalid_tx_removed > 0:
            cleaned = cleaned.loc[valid_mask].copy()
            steps.append(
                {
                    "step": "Invalid Quantity/Price Filtering",
                    "detail": f"Removed {invalid_tx_removed:,} rows with non-positive `{qty_col}` or `{price_col}`.",
                    "rows_affected": invalid_tx_removed,
                }
            )
        cleaned[qty_col] = pd.to_numeric(cleaned[qty_col], errors="coerce")
        cleaned[price_col] = pd.to_numeric(cleaned[price_col], errors="coerce")
        if "TotalAmount" not in cleaned.columns:
            cleaned["TotalAmount"] = (cleaned[qty_col] * cleaned[price_col]).round(4)
            steps.append(
                {
                    "step": "Derived Revenue Target",
                    "detail": f"Constructed `TotalAmount = {qty_col} × {price_col}` on valid transactions.",
                    "rows_affected": len(cleaned),
                }
            )

    # 4. Drop sparse columns exceeding native missingness threshold (preserve sentinel-informative categoricals)
    dropped_cols: List[str] = []
    for col in list(cleaned.columns):
        if col == target_column or (col in sentinel_touched_cols and cleaned[col].notna().sum() > 0):
            continue
        if cleaned[col].isna().mean() > strategy.missing_col_drop_threshold:
            cleaned = cleaned.drop(columns=[col])
            dropped_cols.append(col)
    if dropped_cols:
        steps.append(
            {
                "step": "High-Missingness Column Pruning",
                "detail": f"Dropped {len(dropped_cols)} columns exceeding {strategy.missing_col_drop_threshold * 100:.0f}% missingness: {dropped_cols}.",
                "rows_affected": len(dropped_cols),
            }
        )

    # 5. Parse datetime columns
    parsed_dt_cols: List[str] = []
    if strategy.parse_datetimes:
        for col in profile.get("datetime_cols", []):
            if col in cleaned.columns:
                cleaned[col] = pd.to_datetime(cleaned[col], errors="coerce", format="mixed")
                parsed_dt_cols.append(col)
        if parsed_dt_cols:
            steps.append(
                {
                    "step": "Datetime Parsing",
                    "detail": f"Parsed {len(parsed_dt_cols)} datetime column(s) into standard datetime64: {parsed_dt_cols}.",
                    "rows_affected": int(cleaned[parsed_dt_cols].notna().sum().sum()),
                }
            )

    # 6. Target hygiene (drop rows with missing target)
    target_dropped = 0
    if target_column and target_column in cleaned.columns:
        before = len(cleaned)
        cleaned = cleaned.dropna(subset=[target_column]).copy()
        if strategy.remove_negative_target and pd.api.types.is_numeric_dtype(cleaned[target_column]):
            cleaned = cleaned.loc[cleaned[target_column] >= 0].copy()
        target_dropped = before - len(cleaned)
        if target_dropped > 0:
            steps.append(
                {
                    "step": "Target Integrity Filter",
                    "detail": f"Removed {target_dropped:,} rows with missing/invalid target `{target_column}`.",
                    "rows_affected": target_dropped,
                }
            )

    # 7. Impute remaining missing values
    id_set = set(profile.get("id_cols", []))
    imputed_cells = 0
    imputed_summary: List[str] = []
    for col in cleaned.columns:
        if col == target_column or pd.api.types.is_datetime64_any_dtype(cleaned[col]):
            continue
        na_cnt = int(cleaned[col].isna().sum())
        if na_cnt == 0:
            continue
        if col in id_set:
            # Tag anonymous IDs cleanly instead of imputing a fake customer ID
            cleaned[f"{col}_is_missing"] = cleaned[col].isna().astype(np.int8)
            cleaned[col] = cleaned[col].astype("string").fillna("GUEST_UNKNOWN")
            imputed_cells += na_cnt
            imputed_summary.append(f"{col} (tagged {na_cnt:,} anonymous IDs)")
        elif pd.api.types.is_numeric_dtype(cleaned[col]):
            med = float(cleaned[col].median())
            if pd.isna(med):
                med = 0.0
            cleaned[col] = cleaned[col].fillna(med)
            imputed_cells += na_cnt
            imputed_summary.append(f"{col} (median={med:.2f})")
        else:
            if col in sentinel_touched_cols and na_cnt / max(len(cleaned), 1) >= 0.15:
                fill_val = "Unknown_Category"
            else:
                modes = cleaned[col].mode(dropna=True)
                fill_val = str(modes.iloc[0]) if not modes.empty else "Missing"
            cleaned[col] = cleaned[col].astype("string").fillna(fill_val)
            imputed_cells += na_cnt
            imputed_summary.append(f"{col} (filled='{fill_val}')")
    if imputed_cells > 0:
        steps.append(
            {
                "step": "Adaptive Imputation",
                "detail": f"Resolved {imputed_cells:,} missing cells: " + "; ".join(imputed_summary[:6]),
                "rows_affected": imputed_cells,
            }
        )

    # 7b. Zero-variance / constant column pruning
    constant_cols_dropped: List[str] = []
    for col in list(cleaned.columns):
        if col == target_column or col in id_set:
            continue
        if int(cleaned[col].nunique(dropna=True)) <= 1:
            cleaned = cleaned.drop(columns=[col])
            constant_cols_dropped.append(col)
    if constant_cols_dropped:
        steps.append(
            {
                "step": "Zero-Variance Column Pruning",
                "detail": f"Dropped {len(constant_cols_dropped)} zero-variance/constant column(s): {constant_cols_dropped}.",
                "rows_affected": len(constant_cols_dropped),
            }
        )

    # 8. Winsorization of extreme numeric outliers (3×IQR or [p0.5, p99.5] for ultra-skewed)
    outliers_capped = 0
    capped_cols: Dict[str, Dict[str, Any]] = {}
    if strategy.winsorize_outliers:
        for col in cleaned.columns:
            if col in id_set or col.endswith("_was_unknown") or col.endswith("_is_missing"):
                continue
            if not pd.api.types.is_numeric_dtype(cleaned[col]) or pd.api.types.is_bool_dtype(cleaned[col]):
                continue
            if cleaned[col].nunique() <= 10:
                continue
            vals = cleaned[col].astype(float)
            q25, q75 = np.percentile(vals, [25, 75])
            iqr = float(q75 - q25)
            if iqr <= 0:
                continue
            # Use p0.5-p99.5 cap for extreme heavy-tailed columns (|skew| > 5) so genuine spread is kept
            if abs(float(vals.skew())) > 5.0:
                low_cap, high_cap = np.percentile(vals, [0.5, 99.5])
                method = "p0.5-p99.5"
            else:
                low_cap = q25 - strategy.iqr_multiplier * iqr
                high_cap = q75 + strategy.iqr_multiplier * iqr
                method = f"{strategy.iqr_multiplier}xIQR"
            mask = (vals < low_cap) | (vals > high_cap)
            cnt = int(mask.sum())
            if cnt > 0:
                cleaned[col] = vals.clip(lower=low_cap, upper=high_cap)
                outliers_capped += cnt
                capped_cols[col] = {
                    "capped_count": cnt,
                    "capped_pct": round(cnt / max(len(cleaned), 1) * 100.0, 2),
                    "lower_bound": round(float(low_cap), 4),
                    "upper_bound": round(float(high_cap), 4),
                    "method": method,
                }
        if outliers_capped > 0:
            steps.append(
                {
                    "step": "Extreme Outlier Winsorization",
                    "detail": f"Winsorized {outliers_capped:,} extreme outlier values across {len(capped_cols)} numeric column(s) to stabilize regression & ML variance.",
                    "rows_affected": outliers_capped,
                }
            )

    cleaned = cleaned.reset_index(drop=True)

    # Recompute post-cleaning data quality score
    clean_rows, clean_cols = int(cleaned.shape[0]), int(cleaned.shape[1])
    clean_missing = int(cleaned.isna().sum().sum())
    clean_missing_pct = clean_missing / max(clean_rows * clean_cols, 1)
    clean_dup_pct = int(cleaned.duplicated().sum()) / max(clean_rows, 1)
    clean_mem_mb = round(float(cleaned.memory_usage(deep=True).sum()) / (1024 * 1024), 2)

    # Residual extreme anomalies after cleaning
    residual_anom = 0
    total_num_vals = 0
    for col in cleaned.columns:
        if pd.api.types.is_numeric_dtype(cleaned[col]) and cleaned[col].nunique() > 10 and col not in id_set:
            v = cleaned[col].dropna().astype(float)
            total_num_vals += len(v)
            q25, q75 = np.percentile(v, [25, 75])
            iqr = float(q75 - q25)
            if iqr > 0:
                residual_anom += int(((v < q25 - 4.0 * iqr) | (v > q75 + 4.0 * iqr)).sum())
    clean_anom_pct = residual_anom / max(total_num_vals + clean_rows, 1)
    clean_quality = compute_quality_score(
        clean_rows, clean_cols, clean_missing_pct, clean_dup_pct, clean_anom_pct, 0.0
    )

    audit = {
        "strategy": strategy.model_dump(),
        "before": {
            "rows": raw_rows,
            "cols": raw_cols,
            "missing_cells": raw_missing,
            "missing_pct": round(raw_missing / max(raw_rows * raw_cols, 1) * 100.0, 2),
            "memory_mb": raw_mem_mb,
            "quality_score": raw_quality,
        },
        "after": {
            "rows": clean_rows,
            "cols": clean_cols,
            "missing_cells": clean_missing,
            "missing_pct": round(clean_missing_pct * 100.0, 2),
            "memory_mb": clean_mem_mb,
            "quality_score": clean_quality,
        },
        "rows_retained_pct": round(clean_rows / max(raw_rows, 1) * 100.0, 2),
        "quality_gain": round(clean_quality["overall"] - raw_quality["overall"], 2),
        "duplicates_removed": dup_removed,
        "cancelled_removed": cancelled_removed,
        "invalid_tx_removed": invalid_tx_removed,
        "sentinel_cells_resolved": sentinel_replaced,
        "imputed_cells": imputed_cells,
        "outliers_capped": outliers_capped,
        "capped_columns": capped_cols,
        "dropped_columns": dropped_cols,
        "constant_columns_dropped": constant_cols_dropped,
        "steps": steps,
    }
    return cleaned, audit
