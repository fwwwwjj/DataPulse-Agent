"""Stage 3: Automated domain-aware feature engineering and importance ranking."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_classif, mutual_info_regression


def engineer_features(
    df: pd.DataFrame,
    profile: Dict[str, Any],
    target_column: Optional[str],
    task: str,
    max_sample_rows: int = 60_000,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Create temporal, distributional, behavioral, and frequency features cleanly."""
    feat_df = df.copy()
    created_features: List[Dict[str, str]] = []
    id_set = set(profile.get("id_cols", []))
    commerce = profile.get("commerce_schema", {})

    # 1. Datetime decomposition
    dt_cols = [c for c in feat_df.columns if pd.api.types.is_datetime64_any_dtype(feat_df[c])]
    for col in dt_cols[:2]:
        dt = feat_df[col]
        if dt.notna().sum() == 0:
            continue
        prefix = col
        feat_df[f"{prefix}_month"] = dt.dt.month.fillna(0).astype(np.int16)
        feat_df[f"{prefix}_dayofweek"] = dt.dt.day_of_week.fillna(0).astype(np.int8)
        feat_df[f"{prefix}_hour"] = dt.dt.hour.fillna(0).astype(np.int8)
        feat_df[f"{prefix}_is_weekend"] = (dt.dt.day_of_week >= 5).astype(np.int8)
        created_features.extend(
            [
                {"name": f"{prefix}_month", "category": "temporal", "rationale": f"Monthly seasonality extracted from `{col}`"},
                {"name": f"{prefix}_dayofweek", "category": "temporal", "rationale": f"Weekly cycle (0=Mon..6=Sun) extracted from `{col}`"},
                {"name": f"{prefix}_hour", "category": "temporal", "rationale": f"Intraday hour-of-day pattern from `{col}`"},
                {"name": f"{prefix}_is_weekend", "category": "temporal", "rationale": f"Weekend indicator from `{col}`"},
            ]
        )

    # 2. E-commerce behavioral & basket context features (leakage-free when predicting TotalAmount)
    inv_col = commerce.get("invoice")
    cust_col = commerce.get("customer")
    country_col = commerce.get("country")
    if inv_col and inv_col in feat_df.columns:
        basket_size = feat_df.groupby(inv_col)[inv_col].transform("count")
        feat_df["invoice_line_count"] = basket_size.astype(np.int32)
        created_features.append(
            {
                "name": "invoice_line_count",
                "category": "behavioral_aggregation",
                "rationale": f"Number of distinct line items within the same `{inv_col}` basket",
            }
        )
    if cust_col and cust_col in feat_df.columns:
        cust_freq = feat_df.groupby(cust_col)[cust_col].transform("count")
        feat_df["customer_tx_frequency"] = np.log1p(cust_freq.astype(float)).round(4)
        created_features.append(
            {
                "name": "customer_tx_frequency",
                "category": "behavioral_aggregation",
                "rationale": f"Log-scaled historical transaction frequency per `{cust_col}` (RFM-Frequency proxy)",
            }
        )
    if country_col and country_col in feat_df.columns:
        top_country = str(feat_df[country_col].mode().iloc[0])
        feat_df["is_domestic_market"] = (feat_df[country_col].astype(str) == top_country).astype(np.int8)
        created_features.append(
            {
                "name": "is_domestic_market",
                "category": "domain_indicator",
                "rationale": f"Indicator separating primary domestic market (`{top_country}`) from international cross-border markets",
            }
        )

    # 3. Skewness stabilization (log1p for strictly non-negative heavy-tailed numeric predictors)
    # Avoid transforming components that trivially reconstruct TotalAmount if target == TotalAmount
    leakage_excluded = set()
    if target_column == "TotalAmount":
        if commerce.get("quantity"):
            leakage_excluded.add(commerce["quantity"])
        if commerce.get("unit_price"):
            leakage_excluded.add(commerce["unit_price"])

    log_candidates = []
    for col in list(feat_df.columns):
        if col == target_column or col in id_set or col in leakage_excluded:
            continue
        if col.endswith(("_month", "_dayofweek", "_hour", "_is_weekend", "_was_unknown", "_is_missing")):
            continue
        if pd.api.types.is_numeric_dtype(feat_df[col]) and not pd.api.types.is_bool_dtype(feat_df[col]):
            if feat_df[col].nunique() > 15 and float(feat_df[col].min()) >= 0:
                sk = float(feat_df[col].skew())
                if abs(sk) > 1.5:
                    log_candidates.append((col, sk))

    for col, sk in log_candidates[:4]:
        new_col = f"log1p_{col}"
        feat_df[new_col] = np.log1p(feat_df[col].astype(float)).round(4)
        created_features.append(
            {
                "name": new_col,
                "category": "skewness_transform",
                "rationale": f"Log1p stabilization for heavy-tailed `{col}` (raw skewness={sk:.2f})",
            }
        )

    # 4. Frequency encoding for medium/high-cardinality categoricals
    for col in profile.get("categorical_cols", []):
        if col not in feat_df.columns or col == target_column:
            continue
        if 4 <= feat_df[col].nunique() <= 100:
            freq_map = feat_df[col].value_counts(normalize=True)
            new_col = f"{col}_freq_enc"
            feat_df[new_col] = feat_df[col].map(freq_map).fillna(0.0).astype(np.float32)
            created_features.append(
                {
                    "name": new_col,
                    "category": "frequency_encoding",
                    "rationale": f"Normalized category prevalence encoding for `{col}` ({feat_df[col].nunique()} categories)",
                }
            )

    # 5. Customer RFM segment summary (pure analytical summary for commerce datasets)
    rfm_summary: Optional[Dict[str, Any]] = None
    if (
        cust_col
        and cust_col in feat_df.columns
        and "TotalAmount" in feat_df.columns
        and dt_cols
    ):
        valid_cust = feat_df.loc[feat_df[cust_col].astype(str) != "GUEST_UNKNOWN"]
        if len(valid_cust) > 100:
            dt_c = dt_cols[0]
            ref_date = valid_cust[dt_c].max() + pd.Timedelta(days=1)
            agg_dict: Dict[str, Any] = {
                dt_c: lambda x: (ref_date - x.max()).days,
                "TotalAmount": "sum",
            }
            if inv_col and inv_col in valid_cust.columns:
                agg_dict[inv_col] = "nunique"
            rfm = valid_cust.groupby(cust_col).agg(agg_dict)
            rfm.columns = ["Recency_days", "Monetary_sum"] + (
                ["Frequency_orders"] if inv_col and inv_col in valid_cust.columns else []
            )
            top_20_cut = rfm["Monetary_sum"].quantile(0.80)
            pareto_share = float(
                rfm.loc[rfm["Monetary_sum"] >= top_20_cut, "Monetary_sum"].sum()
                / max(rfm["Monetary_sum"].sum(), 1e-9)
                * 100.0
            )
            rfm_summary = {
                "unique_identified_customers": int(len(rfm)),
                "median_recency_days": round(float(rfm["Recency_days"].median()), 1),
                "median_monetary": round(float(rfm["Monetary_sum"].median()), 2),
                "mean_monetary": round(float(rfm["Monetary_sum"].mean()), 2),
                "median_frequency_orders": (
                    round(float(rfm["Frequency_orders"].median()), 1)
                    if "Frequency_orders" in rfm.columns
                    else None
                ),
                "top_20pct_customer_revenue_share_pct": round(pareto_share, 2),
            }

    # 6. Feature Importance Ranking (Mutual Information + Spearman) on numeric predictors
    mi_ranking: List[Dict[str, Any]] = []
    if target_column and target_column in feat_df.columns and task != "unsupervised":
        sample_df = (
            feat_df.sample(n=max_sample_rows, random_state=random_state)
            if len(feat_df) > max_sample_rows
            else feat_df
        )
        candidate_num = [
            c
            for c in sample_df.columns
            if c != target_column
            and c not in id_set
            and c not in leakage_excluded
            and pd.api.types.is_numeric_dtype(sample_df[c])
            and not pd.api.types.is_bool_dtype(sample_df[c])
            and sample_df[c].nunique() > 1
        ]
        if candidate_num:
            X_mi = sample_df[candidate_num].fillna(0.0).astype(float)
            y_raw = sample_df[target_column]
            if task == "regression":
                y_mi = y_raw.astype(float).values
                scores = mutual_info_regression(X_mi, y_mi, random_state=random_state)
                y_for_corr = pd.Series(y_mi, index=X_mi.index)
            else:
                codes, _ = pd.factorize(y_raw.astype(str))
                scores = mutual_info_classif(X_mi, codes, random_state=random_state)
                y_for_corr = pd.Series(codes.astype(float), index=X_mi.index)

            for col, mi_score in zip(candidate_num, scores):
                sp_corr = float(X_mi[col].corr(y_for_corr, method="spearman"))
                if np.isnan(sp_corr):
                    sp_corr = 0.0
                mi_ranking.append(
                    {
                        "feature": col,
                        "mutual_information": round(float(mi_score), 4),
                        "spearman_corr": round(sp_corr, 4),
                    }
                )
            mi_ranking.sort(key=lambda r: r["mutual_information"], reverse=True)

    feature_report = {
        "n_created_features": len(created_features),
        "created_features": created_features,
        "leakage_excluded_predictors": sorted(leakage_excluded),
        "total_features_after_engineering": int(feat_df.shape[1]),
        "rfm_summary": rfm_summary,
        "top_mutual_information_features": mi_ranking[:12],
    }
    return feat_df, feature_report
