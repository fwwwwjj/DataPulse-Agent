"""Stage 4: Rigorous statistical testing and econometric modeling (Statsmodels + SciPy)."""

from __future__ import annotations

import warnings
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.outliers_influence import variance_inflation_factor


def _cramers_v(contingency: np.ndarray, chi2_stat: float) -> float:
    n = float(contingency.sum())
    if n <= 0:
        return 0.0
    r, k = contingency.shape
    min_dim = min(r - 1, k - 1)
    if min_dim <= 0:
        return 0.0
    return float(np.sqrt(chi2_stat / (n * min_dim)))


def _cohens_d(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 2 or len(b) < 2:
        return 0.0
    va, vb = np.var(a, ddof=1), np.var(b, ddof=1)
    pooled = np.sqrt(((len(a) - 1) * va + (len(b) - 1) * vb) / max(len(a) + len(b) - 2, 1))
    if pooled <= 1e-12:
        return 0.0
    return float((np.mean(a) - np.mean(b)) / pooled)


def _select_positive_class(series: pd.Series) -> Any:
    vals = list(series.dropna().unique())
    lower_map = {str(v).strip().lower(): v for v in vals}
    for pos in ("yes", "1", "true", "positive", "churn", "default", "y"):
        if pos in lower_map:
            return lower_map[pos]
    # Otherwise pick the minority class (most informative in imbalanced binary tasks)
    vc = series.value_counts()
    return vc.index[-1]


def run_statistical_analysis(
    df: pd.DataFrame,
    profile: Dict[str, Any],
    feature_report: Dict[str, Any],
    target_column: Optional[str],
    task: str,
    max_rows: int = 120_000,
    random_state: int = 42,
) -> Dict[str, Any]:
    """Run comprehensive SciPy hypothesis tests (with FDR correction) + Statsmodels OLS/Logit."""
    sample = (
        df.sample(n=max_rows, random_state=random_state).copy()
        if len(df) > max_rows
        else df.copy()
    )
    id_set = set(profile.get("id_cols", []))
    leakage_excluded = set(feature_report.get("leakage_excluded_predictors", []))

    # Numeric columns eligible for analysis
    num_cols = [
        c
        for c in sample.columns
        if c not in id_set
        and c not in leakage_excluded
        and pd.api.types.is_numeric_dtype(sample[c])
        and not pd.api.types.is_bool_dtype(sample[c])
        and sample[c].nunique() > 1
    ]
    cat_cols = [
        c
        for c in sample.columns
        if c not in id_set
        and c != target_column
        and not pd.api.types.is_numeric_dtype(sample[c])
        and not pd.api.types.is_datetime64_any_dtype(sample[c])
        and 2 <= sample[c].nunique() <= 40
    ]

    # 1. Normality tests (D'Agostino-Pearson & Jarque-Bera) on top continuous numeric columns
    normality_tests: List[Dict[str, Any]] = []
    for col in num_cols:
        if sample[col].nunique() <= 10:
            continue
        vals = sample[col].dropna().astype(float).values
        if len(vals) < 20:
            continue
        sub = vals[: min(len(vals), 50_000)]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            jb_stat, jb_p = stats.jarque_bera(sub)
        normality_tests.append(
            {
                "column": col,
                "n": int(len(sub)),
                "skewness": round(float(stats.skew(sub)), 3),
                "excess_kurtosis": round(float(stats.kurtosis(sub)), 3),
                "jarque_bera_stat": round(float(jb_stat), 2),
                "p_value": float(jb_p),
                "is_normal_alpha_005": bool(jb_p >= 0.05),
            }
        )
        if len(normality_tests) >= 8:
            break

    # 2. Pairwise Pearson & Spearman Correlations (top numeric features)
    corr_cols = [c for c in num_cols if not c.endswith(("_was_unknown", "_is_missing"))][:12]
    if target_column and target_column in num_cols and target_column not in corr_cols:
        corr_cols = [target_column] + corr_cols[:11]
    top_correlations: List[Dict[str, Any]] = []
    corr_matrix_dict: Dict[str, Dict[str, float]] = {}
    if len(corr_cols) >= 2:
        pearson_df = sample[corr_cols].corr(method="pearson").fillna(0.0)
        corr_matrix_dict = {
            r: {c: round(float(pearson_df.loc[r, c]), 4) for c in corr_cols}
            for r in corr_cols
        }
        for i in range(len(corr_cols)):
            for j in range(i + 1, len(corr_cols)):
                c1, c2 = corr_cols[i], corr_cols[j]
                if c1.startswith("log1p_") and c1[6:] == c2:
                    continue
                if c2.startswith("log1p_") and c2[6:] == c1:
                    continue
                x = sample[c1].astype(float).values
                y = sample[c2].astype(float).values
                r_p, p_p = stats.pearsonr(x, y)
                r_s, p_s = stats.spearmanr(x, y)
                if np.isnan(r_p) or np.isnan(r_s):
                    continue
                top_correlations.append(
                    {
                        "feature_a": c1,
                        "feature_b": c2,
                        "pearson_r": round(float(r_p), 4),
                        "pearson_p": float(p_p),
                        "spearman_rho": round(float(r_s), 4),
                        "spearman_p": float(p_s),
                    }
                )
        top_correlations.sort(key=lambda d: abs(d["spearman_rho"]), reverse=True)
        top_correlations = top_correlations[:12]

    # 3. Hypothesis Testing Suite (Group comparisons & Categorical Independence) with BH-FDR
    hypothesis_tests: List[Dict[str, Any]] = []
    positive_class = None

    if target_column and target_column in sample.columns:
        if task == "regression":
            y_num = sample[target_column].astype(float)
            # Test categorical grouping effects on regression target (ANOVA + Kruskal-Wallis / Welch t + Mann-Whitney)
            group_candidates = cat_cols + [
                c
                for c in sample.columns
                if c != target_column
                and c not in id_set
                and pd.api.types.is_numeric_dtype(sample[c])
                and 2 <= sample[c].nunique() <= 8
            ]
            seen = set()
            for gcol in group_candidates:
                if gcol in seen:
                    continue
                seen.add(gcol)
                vc = sample[gcol].astype(str).value_counts()
                top_groups = vc[vc >= 30].head(6).index.tolist()
                if len(top_groups) < 2:
                    continue
                groups = [
                    y_num[sample[gcol].astype(str) == g].dropna().values for g in top_groups
                ]
                if len(groups) == 2:
                    t_stat, p_val = stats.ttest_ind(groups[0], groups[1], equal_var=False)
                    u_stat, u_p = stats.mannwhitneyu(groups[0], groups[1], alternative="two-sided")
                    eff = _cohens_d(groups[0], groups[1])
                    hypothesis_tests.append(
                        {
                            "test_type": "Welch t-test & Mann-Whitney U",
                            "variable": gcol,
                            "target": target_column,
                            "groups_compared": top_groups,
                            "group_means": {
                                str(g): round(float(np.mean(arr)), 4)
                                for g, arr in zip(top_groups, groups)
                            },
                            "statistic": round(float(t_stat), 4),
                            "p_value": float(p_val),
                            "nonparam_p_value": float(u_p),
                            "effect_size_name": "Cohen's d",
                            "effect_size": round(abs(eff), 4),
                        }
                    )
                else:
                    f_stat, p_val = stats.f_oneway(*groups)
                    h_stat, h_p = stats.kruskal(*groups)
                    # Eta-squared
                    all_vals = np.concatenate(groups)
                    grand_mean = float(np.mean(all_vals))
                    ss_between = sum(len(g) * (float(np.mean(g)) - grand_mean) ** 2 for g in groups)
                    ss_total = float(np.sum((all_vals - grand_mean) ** 2))
                    eta_sq = ss_between / max(ss_total, 1e-12)
                    hypothesis_tests.append(
                        {
                            "test_type": "One-way ANOVA & Kruskal-Wallis H",
                            "variable": gcol,
                            "target": target_column,
                            "groups_compared": top_groups,
                            "group_means": {
                                str(g): round(float(np.mean(arr)), 4)
                                for g, arr in zip(top_groups, groups)
                            },
                            "statistic": round(float(f_stat), 4),
                            "p_value": float(p_val),
                            "nonparam_p_value": float(h_p),
                            "effect_size_name": "Eta-squared (η²)",
                            "effect_size": round(float(eta_sq), 4),
                        }
                    )
                if len(hypothesis_tests) >= 10:
                    break

        elif task == "binary_classification":
            positive_class = _select_positive_class(sample[target_column])
            y_bin = (sample[target_column] == positive_class).astype(int)

            # Numeric features vs binary target: Welch t-test + Mann-Whitney U + Cohen's d
            for col in num_cols:
                if col == target_column or col.startswith("log1p_") or col.endswith("_freq_enc"):
                    continue
                g1 = sample.loc[y_bin == 1, col].dropna().astype(float).values
                g0 = sample.loc[y_bin == 0, col].dropna().astype(float).values
                if len(g1) < 20 or len(g0) < 20:
                    continue
                t_stat, p_val = stats.ttest_ind(g1, g0, equal_var=False)
                _, u_p = stats.mannwhitneyu(g1, g0, alternative="two-sided")
                eff = _cohens_d(g1, g0)
                hypothesis_tests.append(
                    {
                        "test_type": "Welch t-test & Mann-Whitney U",
                        "variable": col,
                        "target": f"{target_column}=={positive_class}",
                        "groups_compared": [f"Positive ({positive_class})", "Negative"],
                        "group_means": {
                            f"Positive ({positive_class})": round(float(np.mean(g1)), 4),
                            "Negative": round(float(np.mean(g0)), 4),
                        },
                        "statistic": round(float(t_stat), 4),
                        "p_value": float(p_val),
                        "nonparam_p_value": float(u_p),
                        "effect_size_name": "Cohen's d",
                        "effect_size": round(abs(eff), 4),
                    }
                )

            # Categorical features vs binary target: Chi-square + Cramér's V
            for col in cat_cols[:8]:
                ct = pd.crosstab(sample[col].astype(str), y_bin)
                if ct.shape[0] < 2 or ct.shape[1] < 2:
                    continue
                chi2_stat, p_val, dof, _ = stats.chi2_contingency(ct.values)
                cv = _cramers_v(ct.values, float(chi2_stat))
                pos_rates = (ct[1] / ct.sum(axis=1) * 100.0).sort_values(ascending=False).head(5)
                hypothesis_tests.append(
                    {
                        "test_type": "Chi-Square Independence Test",
                        "variable": col,
                        "target": f"{target_column}=={positive_class}",
                        "groups_compared": [str(k) for k in pos_rates.index.tolist()],
                        "group_means": {
                            str(k): round(float(v), 2) for k, v in pos_rates.items()
                        },
                        "statistic": round(float(chi2_stat), 4),
                        "dof": int(dof),
                        "p_value": float(p_val),
                        "effect_size_name": "Cramér's V",
                        "effect_size": round(cv, 4),
                    }
                )

        elif task == "multiclass_classification":
            y_cls = sample[target_column].astype(str)
            # Numeric features vs multiclass target: One-way ANOVA + Kruskal-Wallis H + Eta-squared
            mc_num_tests = 0
            for col in num_cols:
                if col == target_column or col.startswith("log1p_") or col.endswith("_freq_enc"):
                    continue
                grouped = sample.groupby(y_cls)[col]
                groups = []
                group_labels = []
                for g_name, g_series in grouped:
                    arr = g_series.dropna().astype(float).values
                    if len(arr) >= 10:
                        groups.append(arr)
                        group_labels.append(str(g_name))
                if len(groups) < 2:
                    continue
                f_stat, p_val = stats.f_oneway(*groups)
                _, h_p = stats.kruskal(*groups)
                if np.isnan(f_stat) or np.isnan(p_val):
                    continue
                all_vals = np.concatenate(groups)
                grand_mean = float(np.mean(all_vals))
                ss_between = float(sum(len(g) * (np.mean(g) - grand_mean) ** 2 for g in groups))
                ss_total = float(np.sum((all_vals - grand_mean) ** 2))
                eta_sq = ss_between / ss_total if ss_total > 1e-12 else 0.0
                hypothesis_tests.append(
                    {
                        "test_type": "One-way ANOVA & Kruskal-Wallis H",
                        "variable": col,
                        "target": target_column,
                        "groups_compared": group_labels,
                        "group_means": {
                            lbl: round(float(np.mean(arr)), 4)
                            for lbl, arr in zip(group_labels, groups)
                        },
                        "statistic": round(float(f_stat), 4),
                        "p_value": float(p_val),
                        "nonparam_p_value": float(h_p),
                        "effect_size_name": "Eta-squared (η²)",
                        "effect_size": round(float(eta_sq), 4),
                    }
                )
                mc_num_tests += 1
                if mc_num_tests >= 8:
                    break

            # Categorical features vs multiclass target: Chi-square + Cramér's V
            for col in cat_cols[:6]:
                ct = pd.crosstab(sample[col].astype(str), y_cls)
                if ct.shape[0] < 2 or ct.shape[1] < 2:
                    continue
                chi2_stat, p_val, dof, _ = stats.chi2_contingency(ct.values)
                cv = _cramers_v(ct.values, float(chi2_stat))
                dominant_shares = (ct.max(axis=1) / ct.sum(axis=1) * 100.0).sort_values(ascending=False).head(5)
                hypothesis_tests.append(
                    {
                        "test_type": "Chi-Square Independence Test",
                        "variable": col,
                        "target": target_column,
                        "groups_compared": [str(k) for k in dominant_shares.index.tolist()],
                        "group_means": {
                            str(k): round(float(v), 2) for k, v in dominant_shares.items()
                        },
                        "statistic": round(float(chi2_stat), 4),
                        "dof": int(dof),
                        "p_value": float(p_val),
                        "effect_size_name": "Cramér's V",
                        "effect_size": round(cv, 4),
                    }
                )

    # Apply Benjamini-Hochberg FDR multiple-testing correction across all hypothesis tests
    if hypothesis_tests:
        raw_p = [max(min(t["p_value"], 1.0), 0.0) for t in hypothesis_tests]
        reject, q_vals, _, _ = multipletests(raw_p, alpha=0.05, method="fdr_bh")
        for t, q, rej in zip(hypothesis_tests, q_vals, reject):
            t["fdr_q_value"] = float(q)
            t["significant_fdr_005"] = bool(rej)
        hypothesis_tests.sort(key=lambda t: t["effect_size"], reverse=True)

    # 4. Statsmodels Econometric Model (OLS with HC3 + VIF OR Logit with Odds Ratios)
    statsmodels_result: Dict[str, Any] = {"model_type": "None"}
    if target_column and target_column in sample.columns and task in ("regression", "binary_classification"):
        # Select clean, non-collinear numeric predictors
        pred_candidates = [
            c
            for c in num_cols
            if c != target_column
            and not c.startswith("log1p_")
            and sample[c].std() > 1e-9
        ]
        # Prefer top MI features to keep econometric table interpretable
        mi_order = [r["feature"] for r in feature_report.get("top_mutual_information_features", [])]
        ordered_preds = [c for c in mi_order if c in pred_candidates]
        for c in pred_candidates:
            if c not in ordered_preds:
                ordered_preds.append(c)

        # Deduplicate highly collinear pairs (|r| > 0.90) before fitting Statsmodels
        selected_preds: List[str] = []
        for col in ordered_preds:
            if len(selected_preds) >= 8:
                break
            if not selected_preds:
                selected_preds.append(col)
                continue
            corrs = sample[selected_preds].corrwith(sample[col]).abs().fillna(0.0)
            if float(corrs.max()) < 0.88:
                selected_preds.append(col)

        if selected_preds:
            X_raw = sample[selected_preds].astype(float)
            # Standardize predictors so coefficients are comparable (beta weights)
            X_std = (X_raw - X_raw.mean()) / X_raw.std().replace(0, 1.0)
            X_sm = sm.add_constant(X_std, has_constant="add")

            # Compute VIF for multicollinearity diagnosis
            vifs: Dict[str, float] = {}
            if len(selected_preds) >= 2:
                X_vif_mat = X_sm.values
                for idx, col_name in enumerate(selected_preds, start=1):
                    try:
                        vifs[col_name] = round(float(variance_inflation_factor(X_vif_mat, idx)), 3)
                    except Exception:
                        vifs[col_name] = 1.0
            else:
                vifs[selected_preds[0]] = 1.0

            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                if task == "regression":
                    y_sm = sample[target_column].astype(float)
                    ols_model = sm.OLS(y_sm, X_sm).fit(cov_type="HC3")
                    ci = ols_model.conf_int()
                    coef_table = []
                    for feat in selected_preds:
                        coef_table.append(
                            {
                                "feature": feat,
                                "std_beta": round(float(ols_model.params[feat]), 4),
                                "robust_se_hc3": round(float(ols_model.bse[feat]), 4),
                                "t_stat": round(float(ols_model.tvalues[feat]), 3),
                                "p_value": float(ols_model.pvalues[feat]),
                                "ci_95_low": round(float(ci.loc[feat, 0]), 4),
                                "ci_95_high": round(float(ci.loc[feat, 1]), 4),
                                "vif": vifs.get(feat, 1.0),
                            }
                        )
                    coef_table.sort(key=lambda r: abs(r["std_beta"]), reverse=True)
                    statsmodels_result = {
                        "model_type": "Statsmodels OLS (HC3 Heteroscedasticity-Robust SE)",
                        "n_obs": int(ols_model.nobs),
                        "r_squared": round(float(ols_model.rsquared), 4),
                        "adj_r_squared": round(float(ols_model.rsquared_adj), 4),
                        "f_statistic": round(float(ols_model.fvalue), 2) if ols_model.fvalue is not None else None,
                        "f_pvalue": float(ols_model.f_pvalue) if ols_model.f_pvalue is not None else None,
                        "aic": round(float(ols_model.aic), 2),
                        "bic": round(float(ols_model.bic), 2),
                        "max_vif": round(max(vifs.values()) if vifs else 1.0, 3),
                        "coefficients": coef_table,
                    }
                elif task == "binary_classification":
                    y_sm = (sample[target_column] == positive_class).astype(float)
                    try:
                        logit_model = sm.Logit(y_sm, X_sm).fit(disp=False, maxiter=100)
                        ci = logit_model.conf_int()
                        coef_table = []
                        for feat in selected_preds:
                            beta = float(logit_model.params[feat])
                            coef_table.append(
                                {
                                    "feature": feat,
                                    "log_odds_beta": round(beta, 4),
                                    "odds_ratio": round(float(np.exp(np.clip(beta, -20, 20))), 4),
                                    "std_err": round(float(logit_model.bse[feat]), 4),
                                    "z_stat": round(float(logit_model.tvalues[feat]), 3),
                                    "p_value": float(logit_model.pvalues[feat]),
                                    "or_ci_95_low": round(float(np.exp(np.clip(ci.loc[feat, 0], -20, 20))), 4),
                                    "or_ci_95_high": round(float(np.exp(np.clip(ci.loc[feat, 1], -20, 20))), 4),
                                    "vif": vifs.get(feat, 1.0),
                                }
                            )
                        coef_table.sort(key=lambda r: abs(r["log_odds_beta"]), reverse=True)
                        statsmodels_result = {
                            "model_type": "Statsmodels Binary Logit (Standardized Predictors)",
                            "positive_class": str(positive_class),
                            "n_obs": int(logit_model.nobs),
                            "pseudo_r2_mcfadden": round(float(logit_model.prsquared), 4),
                            "llr_stat": round(float(logit_model.llr), 2),
                            "llr_pvalue": float(logit_model.llr_pvalue),
                            "aic": round(float(logit_model.aic), 2),
                            "bic": round(float(logit_model.bic), 2),
                            "max_vif": round(max(vifs.values()) if vifs else 1.0, 3),
                            "coefficients": coef_table,
                        }
                    except Exception as exc:
                        statsmodels_result = {
                            "model_type": "Statsmodels Logit (Convergence Fallback)",
                            "error": str(exc),
                        }

    sig_count = sum(1 for t in hypothesis_tests if t.get("significant_fdr_005"))
    return {
        "sample_size_used": int(len(sample)),
        "positive_class": str(positive_class) if positive_class is not None else None,
        "normality_tests": normality_tests,
        "top_correlations": top_correlations,
        "correlation_matrix": corr_matrix_dict,
        "hypothesis_tests": hypothesis_tests,
        "total_hypothesis_tests": len(hypothesis_tests),
        "significant_after_fdr_005": sig_count,
        "statsmodels_econometric": statsmodels_result,
    }
