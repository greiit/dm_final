from __future__ import annotations
"""Member C: splitting, imbalance handling, model zoo, evaluation helpers."""
from sklearn.model_selection import GroupShuffleSplit
from . import config


def split_by_patient(df, test_size=0.2):
    """Group split so one patient never appears in both train and test (avoids leakage)."""
    gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=config.RANDOM_STATE)
    train_idx, test_idx = next(gss.split(df, groups=df[config.GROUP_COL]))
    return df.iloc[train_idx], df.iloc[test_idx]

# TODO (C): baseline, class imbalance (class_weight / SMOTE inside CV), metrics
# (precision, recall, F1, ROC-AUC, PR-AUC, confusion matrix), final comparison table.


"""Member C: splitting, imbalance handling, model zoo, evaluation helpers."""

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.base import clone
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold

from . import config

RESULTS_COLUMNS = [
    "model", "ROC_AUC", "PR_AUC",
    "precision@0.5", "recall@0.5", "F1@0.5",
    "precision@best", "recall@best", "F1@best", "best_threshold",
    "train_ROC_AUC", "overfit_gap_AUC",
]


def split_by_patient(df, test_size=0.2):
    """Group split so one patient never appears in both train and test (avoids leakage)."""
    gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=config.RANDOM_STATE)
    train_idx, test_idx = next(gss.split(df, groups=df[config.GROUP_COL]))
    return df.iloc[train_idx], df.iloc[test_idx]


def get_cv_folds(X: pd.DataFrame, y: np.ndarray, groups: np.ndarray, n_splits: int = 5):
    """Exact 5-fold StratifiedGroupKFold scheme used in notebooks 01 and 02."""
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=config.RANDOM_STATE)
    return list(cv.split(X, y, groups=groups))


def make_patient_subsample(df: pd.DataFrame, target_rows: int = 25_000) -> pd.DataFrame:
    """Patient-grouped subsample for expensive tuning (same logic as notebooks 01 & 02)."""
    rng = np.random.RandomState(config.RANDOM_STATE)
    patients = df[config.GROUP_COL].unique().copy()
    rng.shuffle(patients)
    cum = df.groupby(config.GROUP_COL).size().loc[patients].cumsum()
    return df[df[config.GROUP_COL].isin(cum.index[cum <= target_rows])].copy()


def _predict_scores(estimator, X) -> np.ndarray:
    if hasattr(estimator, "predict_proba"):
        return estimator.predict_proba(X)[:, 1]
    if hasattr(estimator, "decision_function"):
        return expit(estimator.decision_function(X))
    return estimator.predict(X).astype(float)


def find_best_f1_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> dict[str, float]:
    """Find probability threshold maximizing F1 on out-of-fold predictions."""
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_prob)
    p, r = precisions[:-1], recalls[:-1]
    denom = p + r
    f1s = np.where(denom > 0, 2.0 * p * r / denom, 0.0)
    best_idx = int(np.argmax(f1s))
    best_t = float(thresholds[best_idx])
    y_pred = (y_prob >= best_t).astype(int)
    return {
        "best_threshold": round(best_t, 4),
        "precision@best": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall@best": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "F1@best": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
    }


def evaluate_cv(
    estimator,
    X: pd.DataFrame,
    y: np.ndarray,
    groups: np.ndarray,
    model_name: str,
    folds=None,
) -> tuple[dict, np.ndarray]:
    """5-fold patient-grouped CV returning (12-col metrics dict, oof_probabilities)."""
    if folds is None:
        folds = get_cv_folds(X, y, groups)

    oof_prob = np.zeros(len(y), dtype=float)
    train_aucs = []

    for tr_idx, va_idx in folds:
        est = clone(estimator)
        X_tr, y_tr = X.iloc[tr_idx], y[tr_idx]
        est.fit(X_tr, y_tr)
        train_aucs.append(roc_auc_score(y_tr, _predict_scores(est, X_tr)))
        oof_prob[va_idx] = _predict_scores(est, X.iloc[va_idx])

    roc_auc = float(roc_auc_score(y, oof_prob))
    pr_auc = float(average_precision_score(y, oof_prob))
    train_roc_auc = float(np.mean(train_aucs))

    pred_05 = (oof_prob >= 0.5).astype(int)
    best = find_best_f1_threshold(y, oof_prob)

    row = {
        "model": model_name,
        "ROC_AUC": round(roc_auc, 4),
        "PR_AUC": round(pr_auc, 4),
        "precision@0.5": round(float(precision_score(y, pred_05, zero_division=0)), 4),
        "recall@0.5": round(float(recall_score(y, pred_05, zero_division=0)), 4),
        "F1@0.5": round(float(f1_score(y, pred_05, zero_division=0)), 4),
        "precision@best": best["precision@best"],
        "recall@best": best["recall@best"],
        "F1@best": best["F1@best"],
        "best_threshold": best["best_threshold"],
        "train_ROC_AUC": round(train_roc_auc, 4),
        "overfit_gap_AUC": round(train_roc_auc - roc_auc, 4),
    }
    return row, oof_prob


def evaluate_on_test(
    fitted_estimator,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    threshold: float,
    model_name: str,
) -> tuple[dict, np.ndarray]:
    """Single final evaluation on hold-out test set using OOF-selected threshold."""
    y_prob = _predict_scores(fitted_estimator, X_test)
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()

    order = np.argsort(-y_prob)
    y_sorted = y_test[order]
    n10 = max(1, int(0.10 * len(y_test)))
    n20 = max(1, int(0.20 * len(y_test)))
    base_rate = float(y_test.mean())
    top10_rate = float(y_sorted[:n10].mean())
    top20_capture = float(y_sorted[:n20].sum() / y_test.sum())

    metrics = {
        "model": model_name,
        "ROC_AUC": round(float(roc_auc_score(y_test, y_prob)), 4),
        "PR_AUC": round(float(average_precision_score(y_test, y_prob)), 4),
        "threshold": round(float(threshold), 4),
        "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
        "F1": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
        "TP": int(tp), "FP": int(fp), "TN": int(tn), "FN": int(fn),
        "top10_rate": round(top10_rate, 4),
        "top10_lift": round(top10_rate / base_rate, 2),
        "top20_capture": round(top20_capture, 4),
    }
    return metrics, y_prob


def decile_lift_table(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> pd.DataFrame:
    """Compute readmission rate, lift over baseline, and cumulative capture by risk decile."""
    df = pd.DataFrame({"y": y_true, "prob": y_prob}).sort_values("prob", ascending=False).reset_index(drop=True)
    df["decile"] = pd.qcut(df.index, q=n_bins, labels=[f"D{i}" for i in range(1, n_bins + 1)])
    base_rate = df["y"].mean()
    total_pos = df["y"].sum()

    agg = (
        df.groupby("decile", observed=False)
        .agg(
            encounters=("y", "count"),
            readmissions=("y", "sum"),
            readmit_rate=("y", "mean"),
            mean_score=("prob", "mean"),
        )
        .reset_index()
    )
    agg["lift"] = (agg["readmit_rate"] / base_rate).round(2)
    agg["cum_capture"] = (agg["readmissions"].cumsum() / total_pos).round(4)
    agg["readmit_rate"] = agg["readmit_rate"].round(4)
    agg["mean_score"] = agg["mean_score"].round(4)
    return agg