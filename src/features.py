"""Member B: feature engineering, feature selection, PCA.

Two kinds of steps, same leakage rule as in preprocessing.py:

* ``build_features()``  - stateless, rule-based new columns (safe to run before the split).
* ``build_preprocessor_fe()`` - learned steps (scaling, one-hot).
  Always put it as the first step of a model Pipeline so it is fitted on training folds only.
  Feature selection (``l1_selector``) and PCA (``pca_step``) are also meant to live inside a Pipeline.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectFromModel
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from . import config
from . import preprocessing as P

# Names of the engineered columns (used by the notebook and by the preprocessor)
NEW_NUMERIC = ["total_prior_visits", "n_med_changes", "n_active_meds", "meds_per_day", "lab_per_day"]
NEW_LOG = ["total_prior_visits"]            # heavy right skew, like the raw visit counts
NEW_BINARY = ["high_utilizer", "a1c_tested", "multimorbidity"]
NEW_FEATURES = NEW_NUMERIC + NEW_BINARY


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add engineered features to the cleaned data. Uses only fixed rules (no fitting)."""
    out = df.copy()
    meds = P.medication_columns(out)

    # 1. Total prior utilisation (outpatient + emergency + inpatient visits in the year before).
    #    Notebook 01 showed prior visits are the strongest single signal; one combined count is
    #    easier for a model (especially a tree) to use than three separate weak ones.
    out["total_prior_visits"] = out[["number_outpatient", "number_emergency", "number_inpatient"]].sum(axis=1)

    # 2. High utilizer flag: >= 2 prior inpatient visits OR >= 3 prior visits in total.
    out["high_utilizer"] = ((out["number_inpatient"] >= 2) | (out["total_prior_visits"] >= 3)).astype(int)

    # 3. Number of drugs whose dose was changed (Up / Down) during the stay.
    #    `med_change` is only a yes/no flag; the count measures how unstable the treatment was.
    out["n_med_changes"] = out[meds].isin(["Up", "Down"]).sum(axis=1)

    # 4. Number of diabetes drugs the patient is on (any value other than "No").
    out["n_active_meds"] = (out[meds] != "No").sum(axis=1)

    # 5. Treatment intensity per day in hospital.
    days = out["time_in_hospital"].clip(lower=1)
    out["meds_per_day"] = out["num_medications"] / days
    out["lab_per_day"] = out["num_lab_procedures"] / days

    # 6. HbA1c was measured ("None" = not tested, see notebook 01).
    out["a1c_tested"] = (out["A1Cresult"] != "None").astype(int)

    # 7. Multimorbidity: the three diagnoses fall into 3 different disease groups.
    groups = out[["diag_1_group", "diag_2_group", "diag_3_group"]]
    known = groups.where(groups != "Missing")
    out["multimorbidity"] = (known.nunique(axis=1) >= 3).astype(int)
    return out


# Feature lists and the learned preprocessing pipeline (with the new features)

def feature_lists_fe(df: pd.DataFrame, use_new: bool = True) -> dict[str, list[str]]:
    cols = P.feature_lists(df)
    if not use_new:
        return cols
    return {
        "numeric": cols["numeric"] + [c for c in NEW_NUMERIC if c in df.columns and c not in NEW_LOG],
        "log": cols["log"] + [c for c in NEW_LOG if c in df.columns],
        "binary": cols["binary"] + [c for c in NEW_BINARY if c in df.columns],
        "categorical": cols["categorical"],
    }


def model_inputs_fe(df: pd.DataFrame, use_new: bool = True) -> list[str]:
    c = feature_lists_fe(df, use_new)
    return c["numeric"] + c["log"] + c["binary"] + c["categorical"]


def build_preprocessor_fe(df: pd.DataFrame, use_new: bool = True, scale: bool = True) -> ColumnTransformer:
    """Like ``P.build_preprocessor`` but including the engineered features.

    ``scale=False`` skips StandardScaler (trees do not need it); log1p is still applied.
    """
    cols = feature_lists_fe(df, use_new)
    num_step = StandardScaler() if scale else "passthrough"
    log_steps = [("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one"))]
    if scale:
        log_steps.append(("scale", StandardScaler()))
    onehot = OneHotEncoder(handle_unknown="infrequent_if_exist",
                           min_frequency=P.MIN_CATEGORY_FREQUENCY, sparse_output=False)
    return ColumnTransformer(
        [("num", num_step, cols["numeric"]),
         ("log", Pipeline(log_steps), cols["log"]),
         ("bin", "passthrough", cols["binary"]),
         ("cat", onehot, cols["categorical"])],
        verbose_feature_names_out=False,
    )


# Feature selection and PCA (use inside a Pipeline so they are fitted on training folds only)

def _sk_version() -> tuple[int, int]:
    major, minor = sklearn.__version__.split(".")[:2]
    return int(major), int(minor)


def l1_selector(C: float = 0.01) -> SelectFromModel:
    """Embedded selection: keep features with non-zero L1-logistic coefficients."""
    # scikit-learn >= 1.8 deprecates `penalty`; l1_ratio=1 means a pure L1 penalty there.
    # In older versions l1_ratio would be ignored, so `penalty="l1"` is needed.
    l1 = {"l1_ratio": 1} if _sk_version() >= (1, 8) else {"penalty": "l1"}
    return SelectFromModel(
        LogisticRegression(solver="liblinear", C=C, class_weight="balanced", max_iter=2000,
                           random_state=config.RANDOM_STATE, **l1),
        threshold=1e-6,
    )


def pca_step(n_components: float | int = 0.90) -> PCA:
    """PCA keeping enough components to explain ``n_components`` of the variance (if < 1)."""
    return PCA(n_components=n_components, random_state=config.RANDOM_STATE)
