"""Stage 5: Leakage-free multi-model ML benchmarking and explainability engine."""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.cluster import MiniBatchKMeans
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    ExtraTreesClassifier,
    ExtraTreesRegressor,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    roc_curve,
    silhouette_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler


def _select_positive_class(series: pd.Series) -> Any:
    vals = list(series.dropna().unique())
    lower_map = {str(v).strip().lower(): v for v in vals}
    for pos in ("yes", "1", "true", "positive", "churn", "default", "y"):
        if pos in lower_map:
            return lower_map[pos]
    return series.value_counts().index[-1]


def _safe_stratify(y_arr: np.ndarray | pd.Series, test_size: float = 0.20) -> Optional[Any]:
    """Return stratify target only when every class has enough samples for a valid split."""
    vc = pd.Series(y_arr).value_counts()
    if len(vc) < 2 or int(vc.min()) < 2:
        return None
    if int(round(len(y_arr) * test_size)) < len(vc):
        return None
    return y_arr


def _prepare_features(
    df: pd.DataFrame,
    profile: Dict[str, Any],
    feature_report: Dict[str, Any],
    target_column: Optional[str],
) -> Tuple[List[str], List[str]]:
    id_set = set(profile.get("id_cols", []))
    leakage_excluded = set(feature_report.get("leakage_excluded_predictors", []))

    num_features: List[str] = []
    cat_features: List[str] = []
    for col in df.columns:
        if col == target_column or col in id_set or col in leakage_excluded:
            continue
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            continue
        if pd.api.types.is_numeric_dtype(df[col]) and not pd.api.types.is_bool_dtype(df[col]):
            if df[col].nunique() > 1:
                num_features.append(col)
        else:
            if 2 <= df[col].nunique() <= 50:
                cat_features.append(col)
    return num_features, cat_features


def run_ml_benchmark(
    df: pd.DataFrame,
    profile: Dict[str, Any],
    feature_report: Dict[str, Any],
    target_column: Optional[str],
    task: str,
    max_rows: int = 80_000,
    random_state: int = 42,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Train & compare 3+ leakage-free ML models; return (ml_report, diagnostic_arrays)."""
    num_features, cat_features = _prepare_features(df, profile, feature_report, target_column)
    all_features = num_features + cat_features

    if not all_features:
        return {"task": task, "error": "No valid predictor features available."}, {}

    # Sample cleanly for fast large-scale modeling
    work_df = df.copy()
    if len(work_df) > max_rows:
        if task in ("binary_classification", "multiclass_classification") and target_column:
            strat = _safe_stratify(work_df[target_column].astype(str), test_size=1.0 - max_rows / len(work_df))
            work_df, _ = train_test_split(
                work_df,
                train_size=max_rows,
                stratify=strat,
                random_state=random_state,
            )
        else:
            work_df = work_df.sample(n=max_rows, random_state=random_state)

    # Unsupervised clustering path
    if task == "unsupervised" or not target_column or target_column not in work_df.columns:
        X_num = work_df[num_features].fillna(0.0).astype(float)
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X_num)
        best_k, best_sil = 3, -1.0
        k_scores = []
        eval_n = min(len(X_scaled), 10_000)
        for k in (2, 3, 4, 5):
            km = MiniBatchKMeans(n_clusters=k, random_state=random_state, n_init=5)
            labels = km.fit_predict(X_scaled)
            sil = float(silhouette_score(X_scaled[:eval_n], labels[:eval_n]))
            k_scores.append({"k": k, "silhouette": round(sil, 4)})
            if sil > best_sil:
                best_sil, best_k = sil, k
        return (
            {
                "task": "unsupervised",
                "n_rows_modeled": int(len(work_df)),
                "n_features": len(num_features),
                "best_model": f"MiniBatchKMeans (k={best_k})",
                "best_metric_name": "Silhouette",
                "best_metric_value": round(best_sil, 4),
                "k_search": k_scores,
                "leaderboard": [],
                "feature_importances": [],
            },
            {},
        )

    X = work_df[all_features].copy()
    for c in cat_features:
        X[c] = X[c].astype(str)

    # Preprocessors: OneHot for linear models, Ordinal for tree/GBDT models
    linear_pre = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]),
                num_features,
            ),
            (
                "cat",
                Pipeline(
                    [
                        ("imp", SimpleImputer(strategy="most_frequent")),
                        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                cat_features,
            ),
        ],
        remainder="drop",
    )
    tree_pre = ColumnTransformer(
        transformers=[
            ("num", SimpleImputer(strategy="median"), num_features),
            (
                "cat",
                Pipeline(
                    [
                        ("imp", SimpleImputer(strategy="most_frequent")),
                        (
                            "ord",
                            OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
                        ),
                    ]
                ),
                cat_features,
            ),
        ],
        remainder="drop",
    )

    leaderboard: List[Dict[str, Any]] = []
    diagnostics: Dict[str, Any] = {}
    best_pipe = None
    best_name = ""
    best_score = -1e18

    if task == "regression":
        y = work_df[target_column].astype(float).values
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.20, random_state=random_state
        )

        models = [
            ("Ridge Regression", linear_pre, Ridge(alpha=1.0, random_state=random_state)),
            (
                "Random Forest Regressor",
                tree_pre,
                RandomForestRegressor(
                    n_estimators=100, max_depth=14, min_samples_leaf=5, n_jobs=-1, random_state=random_state
                ),
            ),
            (
                "Extra Trees Regressor",
                tree_pre,
                ExtraTreesRegressor(
                    n_estimators=100, max_depth=14, min_samples_leaf=5, n_jobs=-1, random_state=random_state
                ),
            ),
            (
                "HistGradientBoosting Regressor",
                tree_pre,
                HistGradientBoostingRegressor(
                    max_iter=200, max_depth=8, learning_rate=0.06, random_state=random_state
                ),
            ),
        ]

        best_preds = None
        for name, pre, est in models:
            t0 = time.perf_counter()
            pipe = Pipeline([("pre", pre), ("model", est)])
            pipe.fit(X_train, y_train)
            preds = pipe.predict(X_test)
            elapsed = round(time.perf_counter() - t0, 2)

            rmse = float(np.sqrt(mean_squared_error(y_test, preds)))
            mae = float(mean_absolute_error(y_test, preds))
            r2 = float(r2_score(y_test, preds))
            non_zero = np.abs(y_test) > 1e-6
            mape = (
                float(np.mean(np.abs((y_test[non_zero] - preds[non_zero]) / y_test[non_zero])) * 100.0)
                if non_zero.any()
                else 0.0
            )
            leaderboard.append(
                {
                    "model": name,
                    "r2": round(r2, 4),
                    "rmse": round(rmse, 4),
                    "mae": round(mae, 4),
                    "mape_pct": round(min(mape, 999.9), 2),
                    "fit_time_sec": elapsed,
                }
            )
            if r2 > best_score:
                best_score = r2
                best_name = name
                best_pipe = pipe
                best_preds = preds

        leaderboard.sort(key=lambda r: r["r2"], reverse=True)
        # Permutation importance on up to 5,000 test rows for crisp interpretability
        imp_n = min(len(X_test), 5_000)
        perm = permutation_importance(
            best_pipe, X_test.iloc[:imp_n], y_test[:imp_n], n_repeats=5, random_state=random_state, n_jobs=-1
        )
        feat_imps = [
            {
                "feature": f,
                "importance_mean": round(float(m), 5),
                "importance_std": round(float(s), 5),
            }
            for f, m, s in zip(all_features, perm.importances_mean, perm.importances_std)
        ]
        feat_imps.sort(key=lambda r: r["importance_mean"], reverse=True)

        # Store subsample for diagnostic scatter/residual plot
        diag_n = min(len(y_test), 3_000)
        diagnostics = {
            "task": "regression",
            "best_model": best_name,
            "y_true": y_test[:diag_n].tolist(),
            "y_pred": best_preds[:diag_n].tolist() if best_preds is not None else [],
        }

        report = {
            "task": "regression",
            "target_column": target_column,
            "n_rows_modeled": int(len(work_df)),
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "n_numeric_features": len(num_features),
            "n_categorical_features": len(cat_features),
            "best_model": best_name,
            "best_metric_name": "R2",
            "best_metric_value": round(best_score, 4),
            "leaderboard": leaderboard,
            "feature_importances": feat_imps[:12],
        }
        return report, diagnostics

    # Binary Classification
    if task == "binary_classification":
        pos_class = _select_positive_class(work_df[target_column])
        y = (work_df[target_column] == pos_class).astype(int).values
        pos_rate = round(float(y.mean() * 100.0), 2)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.20, stratify=_safe_stratify(y, 0.20), random_state=random_state
        )

        models = [
            (
                "Logistic Regression (Balanced)",
                linear_pre,
                LogisticRegression(max_iter=500, class_weight="balanced", random_state=random_state),
            ),
            (
                "Random Forest Classifier",
                tree_pre,
                RandomForestClassifier(
                    n_estimators=120,
                    max_depth=14,
                    min_samples_leaf=4,
                    class_weight="balanced_subsample",
                    n_jobs=-1,
                    random_state=random_state,
                ),
            ),
            (
                "Extra Trees Classifier",
                tree_pre,
                ExtraTreesClassifier(
                    n_estimators=120,
                    max_depth=14,
                    min_samples_leaf=4,
                    class_weight="balanced",
                    n_jobs=-1,
                    random_state=random_state,
                ),
            ),
            (
                "HistGradientBoosting Classifier",
                tree_pre,
                HistGradientBoostingClassifier(
                    max_iter=200, max_depth=8, learning_rate=0.06, random_state=random_state
                ),
            ),
        ]

        roc_curves: Dict[str, Dict[str, Any]] = {}
        best_cm = None
        for name, pre, est in models:
            t0 = time.perf_counter()
            pipe = Pipeline([("pre", pre), ("model", est)])
            pipe.fit(X_train, y_train)
            proba = pipe.predict_proba(X_test)[:, 1]
            preds = (proba >= 0.5).astype(int)
            elapsed = round(time.perf_counter() - t0, 2)

            auc = float(roc_auc_score(y_test, proba))
            pr_auc = float(average_precision_score(y_test, proba))
            f1 = float(f1_score(y_test, preds, zero_division=0))
            acc = float(accuracy_score(y_test, preds))
            prec = float(precision_score(y_test, preds, zero_division=0))
            rec = float(recall_score(y_test, preds, zero_division=0))

            fpr, tpr, _ = roc_curve(y_test, proba)
            # Downsample ROC curve to <= 120 points for lightweight plotting
            step = max(len(fpr) // 120, 1)
            roc_curves[name] = {
                "fpr": fpr[::step].tolist(),
                "tpr": tpr[::step].tolist(),
                "auc": round(auc, 4),
            }

            leaderboard.append(
                {
                    "model": name,
                    "roc_auc": round(auc, 4),
                    "pr_auc": round(pr_auc, 4),
                    "f1": round(f1, 4),
                    "accuracy": round(acc, 4),
                    "precision": round(prec, 4),
                    "recall": round(rec, 4),
                    "fit_time_sec": elapsed,
                }
            )
            if auc > best_score:
                best_score = auc
                best_name = name
                best_pipe = pipe
                best_cm = confusion_matrix(y_test, preds).tolist()

        leaderboard.sort(key=lambda r: r["roc_auc"], reverse=True)
        imp_n = min(len(X_test), 5_000)
        perm = permutation_importance(
            best_pipe,
            X_test.iloc[:imp_n],
            y_test[:imp_n],
            scoring="roc_auc",
            n_repeats=5,
            random_state=random_state,
            n_jobs=-1,
        )
        feat_imps = [
            {
                "feature": f,
                "importance_mean": round(float(m), 5),
                "importance_std": round(float(s), 5),
            }
            for f, m, s in zip(all_features, perm.importances_mean, perm.importances_std)
        ]
        feat_imps.sort(key=lambda r: r["importance_mean"], reverse=True)

        diagnostics = {
            "task": "binary_classification",
            "best_model": best_name,
            "roc_curves": roc_curves,
            "confusion_matrix": best_cm,
            "positive_class": str(pos_class),
        }
        report = {
            "task": "binary_classification",
            "target_column": target_column,
            "positive_class": str(pos_class),
            "positive_rate_pct": pos_rate,
            "n_rows_modeled": int(len(work_df)),
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "n_numeric_features": len(num_features),
            "n_categorical_features": len(cat_features),
            "best_model": best_name,
            "best_metric_name": "ROC-AUC",
            "best_metric_value": round(best_score, 4),
            "confusion_matrix": best_cm,
            "leaderboard": leaderboard,
            "feature_importances": feat_imps[:12],
        }
        return report, diagnostics

    # Multiclass Classification
    codes, uniques = pd.factorize(work_df[target_column].astype(str))
    X_train, X_test, y_train, y_test = train_test_split(
        X, codes, test_size=0.20, stratify=_safe_stratify(codes, 0.20), random_state=random_state
    )
    models = [
        ("Logistic Regression", linear_pre, LogisticRegression(max_iter=500, random_state=random_state)),
        (
            "Random Forest Classifier",
            tree_pre,
            RandomForestClassifier(n_estimators=100, max_depth=14, n_jobs=-1, random_state=random_state),
        ),
        (
            "HistGradientBoosting Classifier",
            tree_pre,
            HistGradientBoostingClassifier(max_iter=150, max_depth=8, random_state=random_state),
        ),
    ]
    best_cm = None
    for name, pre, est in models:
        t0 = time.perf_counter()
        pipe = Pipeline([("pre", pre), ("model", est)])
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)
        elapsed = round(time.perf_counter() - t0, 2)
        f1_m = float(f1_score(y_test, preds, average="macro", zero_division=0))
        acc = float(accuracy_score(y_test, preds))
        leaderboard.append(
            {"model": name, "f1_macro": round(f1_m, 4), "accuracy": round(acc, 4), "fit_time_sec": elapsed}
        )
        if f1_m > best_score:
            best_score, best_name, best_pipe = f1_m, name, pipe
            best_cm = confusion_matrix(y_test, preds).tolist()

    leaderboard.sort(key=lambda r: r["f1_macro"], reverse=True)
    imp_n = min(len(X_test), 5_000)
    perm = permutation_importance(
        best_pipe,
        X_test.iloc[:imp_n],
        y_test[:imp_n],
        scoring="f1_macro",
        n_repeats=5,
        random_state=random_state,
        n_jobs=-1,
    )
    feat_imps = [
        {
            "feature": f,
            "importance_mean": round(float(m), 5),
            "importance_std": round(float(s), 5),
        }
        for f, m, s in zip(all_features, perm.importances_mean, perm.importances_std)
    ]
    feat_imps.sort(key=lambda r: r["importance_mean"], reverse=True)
    diagnostics = {
        "task": "multiclass_classification",
        "best_model": best_name,
        "confusion_matrix": best_cm,
        "classes": [str(u) for u in uniques],
    }
    return (
        {
            "task": "multiclass_classification",
            "target_column": target_column,
            "n_classes": int(len(uniques)),
            "n_rows_modeled": int(len(work_df)),
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "n_numeric_features": len(num_features),
            "n_categorical_features": len(cat_features),
            "best_model": best_name,
            "best_metric_name": "F1-Macro",
            "best_metric_value": round(best_score, 4),
            "confusion_matrix": best_cm,
            "leaderboard": leaderboard,
            "feature_importances": feat_imps[:12],
        },
        diagnostics,
    )
