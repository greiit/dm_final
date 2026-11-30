from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from . import config

EXPIRED_OR_HOSPICE = {11, 13, 14, 19, 20, 21}

UNKNOWN_IDS = {
    "admission_type_id": {5, 6, 8},
    "discharge_disposition_id": {18, 25, 26},
    "admission_source_id": {9, 15, 17, 20, 21},
}

ALL_MEDS = [
    "metformin", "repaglinide", "nateglinide", "chlorpropamide", "glimepiride",
    "acetohexamide", "glipizide", "glyburide", "tolbutamide", "pioglitazone",
    "rosiglitazone", "acarbose", "miglitol", "troglitazone", "tolazamide", "examide",
    "citoglipton", "insulin", "glyburide-metformin", "glipizide-metformin",
    "glimepiride-pioglitazone", "metformin-rosiglitazone", "metformin-pioglitazone",
]

NEAR_CONSTANT_THRESHOLD = 0.001

DROP_COLUMNS = {
    "weight": "96.9% missing - imputing would invent almost the whole column",
    "encounter_id": "row identifier, carries no information about the patient",
    "readmitted": "original 3-class target, replaced by the binary `target`",
}

AGE_MIDPOINT = {f"[{a}-{a + 10})": a + 5 for a in range(0, 100, 10)}

NUMERIC_FEATURES = [
    "age", "time_in_hospital", "num_lab_procedures", "num_procedures",
    "num_medications", "number_outpatient", "number_emergency", "number_inpatient",
    "number_diagnoses",
]

LOG_FEATURES = ["number_outpatient", "number_emergency", "number_inpatient"]

BINARY_FEATURES = ["gender_male", "med_change", "diabetes_med"]

BASE_CATEGORICAL = [
    "race", "admission_type_id", "discharge_disposition_id", "admission_source_id",
    "payer_code", "medical_specialty", "max_glu_serum", "A1Cresult",
    "diag_1_group", "diag_2_group", "diag_3_group",
]

MIN_CATEGORY_FREQUENCY = 0.005

# Loading

def load_data(path=None) -> pd.DataFrame:
    """Read the raw CSV.

    Pitfall: pandas treats the string "None" as missing by default, but in this dataset
    "None" in ``A1Cresult`` / ``max_glu_serum`` means "test not performed" -- a real,
    informative category (83% of rows). So default NA parsing is switched off and only
    "?" (the dataset's missing marker) and empty strings are treated as missing.
    """
    path = path or config.RAW
    df = pd.read_csv(path, na_values=["?", ""], keep_default_na=False, low_memory=False)
   
    for col in ["A1Cresult", "max_glu_serum"]:
        df[col] = df[col].fillna("None")
    return df

# Stateless cleaning

def icd9_group(code) -> str:
    """Map an ICD-9 code to one of the 9 disease groups used by Strack et al. (2014).

    ~700 distinct codes per column are far too many for one-hot encoding with
    ~100k rows, so codes are aggregated into clinically meaningful chapters.
    """
    if pd.isna(code):
        return "Missing"
    code = str(code)
    if code.startswith(("V", "E")):          
        return "Other"
    try:
        x = float(code)
    except ValueError:
        return "Other"
    if 250 <= x < 251:
        return "Diabetes"
    if 390 <= x <= 459 or int(x) == 785:
        return "Circulatory"
    if 460 <= x <= 519 or int(x) == 786:
        return "Respiratory"
    if 520 <= x <= 579 or int(x) == 787:
        return "Digestive"
    if 800 <= x <= 999:
        return "Injury"
    if 710 <= x <= 739:
        return "Musculoskeletal"
    if 580 <= x <= 629 or int(x) == 788:
        return "Genitourinary"
    if 140 <= x <= 239:
        return "Neoplasms"
    return "Other"


def near_constant_meds(df: pd.DataFrame, threshold: float = NEAR_CONSTANT_THRESHOLD) -> list[str]:
    """Medication columns where the share of non-"No" values is below ``threshold``."""
    return [m for m in ALL_MEDS if m in df.columns and (df[m] != "No").mean() < threshold]


def preprocess(df: pd.DataFrame, verbose: bool = True) -> pd.DataFrame:
    """Stateless cleaning. Returns a readable DataFrame with `target` and `patient_nbr`.

    Nothing here is learned from the data distribution, so it can run before the split.
    """
    log = []

    def step(msg, before, after):
        log.append((msg, before, after))
        if verbose:
            print(f"{msg:<55} {before:>7} -> {after:>7} rows")

    df = df.copy()
    n = len(df)

    #1.Duplicates 
    df = df.drop_duplicates()
    step("Drop exact duplicate rows", n, len(df)); n = len(df)
    df = df.drop_duplicates(subset="encounter_id")
    step("Drop duplicate encounter_id", n, len(df)); n = len(df)

    #2.Rows that do not belong to the problem
    df = df[~df["discharge_disposition_id"].isin(EXPIRED_OR_HOSPICE)]
    step("Drop expired / hospice discharges", n, len(df)); n = len(df)
    df = df[df["gender"] != "Unknown/Invalid"]
    step("Drop gender == 'Unknown/Invalid'", n, len(df)); n = len(df)

    #3.Target 
    df[config.TARGET] = (df["readmitted"] == "<30").astype(int)

    # 4. Missing values 
    for col in ["race", "payer_code", "medical_specialty"]:
        df[col] = df[col].fillna("Missing")
    for col, codes in UNKNOWN_IDS.items():
        df[col] = np.where(df[col].isin(codes), "Unknown", df[col].astype(str))

    #5.Variable transformation/aggregation 
    for i in (1, 2, 3):
        df[f"diag_{i}_group"] = df[f"diag_{i}"].map(icd9_group)
    df["age"] = df["age"].map(AGE_MIDPOINT).astype(int)   
    df["gender_male"] = (df["gender"] == "Male").astype(int)
    df["med_change"] = (df["change"] == "Ch").astype(int)
    df["diabetes_med"] = (df["diabetesMed"] == "Yes").astype(int)

    #6.Drop columns
    rare_meds = near_constant_meds(df)
    drop = list(DROP_COLUMNS) + rare_meds + ["gender", "change", "diabetesMed"]
    df = df.drop(columns=drop)
    if verbose:
        print(f"Dropped near-constant medications ({len(rare_meds)}): {rare_meds}")
        print(f"Final shape: {df.shape}, positive rate = {df[config.TARGET].mean():.4f}")

    df = df.reset_index(drop=True)
    df.attrs["cleaning_log"] = log
    return df

# Feature lists and the learned (fit-on-train) preprocessing pipeline
def medication_columns(df: pd.DataFrame) -> list[str]:
    return [m for m in ALL_MEDS if m in df.columns]

def feature_lists(df: pd.DataFrame) -> dict[str, list[str]]:
    """Columns used as model inputs, grouped by how they are transformed.

    Raw ``diag_1..3`` codes and ``patient_nbr`` stay in clean.csv (for EDA / feature
    engineering / group splitting) but are not model inputs.
    """
    log_cols = [c for c in LOG_FEATURES if c in df.columns]
    return {
        "numeric": [c for c in NUMERIC_FEATURES if c in df.columns and c not in log_cols],
        "log": log_cols,
        "binary": [c for c in BINARY_FEATURES if c in df.columns],
        "categorical": [c for c in BASE_CATEGORICAL if c in df.columns] + medication_columns(df),
    }


def build_preprocessor(df: pd.DataFrame) -> ColumnTransformer:
    """ColumnTransformer to put as the first step of every model Pipeline.

    - numeric:   StandardScaler (LR and KNN are scale-sensitive; KNN uses distances)
    - log:       log1p then StandardScaler (heavy right skew, long tail of frequent visitors)
    - binary:    passed through as 0/1
    - categorical: one-hot; categories < 0.5% of training rows -> one "infrequent" column;
                   categories unseen in training are ignored at prediction time.
    """
    cols = feature_lists(df)
    log_scale = Pipeline([
        ("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
        ("scale", StandardScaler()),
    ])
    onehot = OneHotEncoder(
        handle_unknown="infrequent_if_exist",
        min_frequency=MIN_CATEGORY_FREQUENCY,
        sparse_output=False,
    )
    return ColumnTransformer(
        [
            ("num", StandardScaler(), cols["numeric"]),
            ("log", log_scale, cols["log"]),
            ("bin", "passthrough", cols["binary"]),
            ("cat", onehot, cols["categorical"]),
        ],
        verbose_feature_names_out=False,
    )

def model_inputs(df: pd.DataFrame) -> list[str]:
    cols = feature_lists(df)
    return cols["numeric"] + cols["log"] + cols["binary"] + cols["categorical"]


# Reporting helpers(used in the notebook / report)

def missing_report(df: pd.DataFrame) -> pd.DataFrame:
    m = df.isna().sum()
    out = pd.DataFrame({"missing": m, "share_%": (100 * m / len(df)).round(2)})
    return out[out["missing"] > 0].sort_values("missing", ascending=False)


def outlier_report(df: pd.DataFrame, cols=None) -> pd.DataFrame:
    """IQR rule (values outside [Q1 - 1.5 IQR, Q3 + 1.5 IQR]) plus skewness per column."""
    cols = cols or [c for c in NUMERIC_FEATURES if c in df.columns]
    rows = []
    for c in cols:
        q1, q3 = df[c].quantile([0.25, 0.75])
        iqr = q3 - q1
        lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        n_out = int(((df[c] < lo) | (df[c] > hi)).sum())
        rows.append({
            "feature": c, "min": df[c].min(), "Q1": q1, "median": df[c].median(), "Q3": q3,
            "max": df[c].max(), "upper_fence": hi, "n_outliers": n_out,
            "outliers_%": round(100 * n_out / len(df), 2), "skew": round(df[c].skew(), 2),
        })
    return pd.DataFrame(rows).set_index("feature")


def save_clean(df: pd.DataFrame, path=None) -> None:
    path = path or config.CLEAN
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def load_clean(path=None) -> pd.DataFrame:
    """Read clean.csv back with the right dtypes (ID codes must stay categorical)."""
    path = path or config.CLEAN
    df = pd.read_csv(path, keep_default_na=False, na_values=[""], low_memory=False,
                     dtype={c: str for c in UNKNOWN_IDS})
    return df