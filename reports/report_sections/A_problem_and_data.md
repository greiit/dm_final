# Report sections by Member A

*Sections 1–3 of the report (Problem, Dataset, Preprocessing) and a short paragraph on the models built by A, for C to merge into "Results". All numbers come from `notebooks/01_preprocessing.ipynb`. Figures are in `reports/figures/A_*.png`.*

---

## 1. Problem definition

About one in nine diabetic patients discharged from hospital in our data is readmitted within 30 days. Early readmissions are costly for hospitals: in the USA, the Hospital Readmissions Reduction Program financially penalises hospitals with excess readmissions. They are also a sign of poor transitions of care, and many are considered preventable with better discharge planning, medication review and follow-up. If a model can flag high-risk patients **at the moment of discharge**, a hospital can concentrate limited follow-up resources on them.

We formulate this as **binary classification**: for each hospital encounter, predict whether the patient is readmitted in less than 30 days (`target = 1`) or not (`target = 0`, which includes readmission after 30 days and no readmission).

**Objectives**
1. Build a reproducible, leakage-free pipeline from raw hospital records to a model-ready dataset.
2. Train and compare several classifiers that clearly beat a trivial baseline on an imbalanced target.
3. Identify which patient and encounter characteristics are associated with early readmission.

**Research questions**
- **RQ1.** Can routinely collected encounter data predict 30-day readmission clearly better than a majority-class baseline (measured by ROC-AUC and PR-AUC)?
- **RQ2.** Which factors are most strongly associated with early readmission: prior hospital utilisation, discharge destination, diagnoses, or diabetes management (HbA1c testing, medication changes)?
- **RQ3.** Does handling class imbalance (class weights, resampling, threshold choice) improve the recall of readmitted patients at acceptable precision?
- **RQ4.** Do more complex models (tree ensembles, gradient boosting) give a meaningful gain over an interpretable linear model?

**Why this dataset.** It is a real, widely cited clinical dataset (Strack et al., 2014) that exceeds the course requirements (≥ 40,000 records, ≥ 15 features). It contains every data problem the project asks us to handle: heavy missingness, high-cardinality diagnosis codes, many categorical variables, skewed count variables, repeated patients and a strongly imbalanced target. The outcome is easy to explain and has a clear practical use.

## 2. Dataset description

| Property | Value |
|---|---|
| Source | UCI Machine Learning Repository, id 296: *Diabetes 130-US Hospitals for Years 1999–2008* |
| Link | https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008 |
| Origin | Cerner Health Facts database, 130 US hospitals, 1999–2008 |
| Licence | CC BY 4.0 |
| Unit of observation | one inpatient encounter of a diabetic patient (stay of 1–14 days) |
| Records | 101,766 encounters of 71,518 patients |
| Columns | 50 = 2 identifiers + 47 features + 1 target |
| Target | `readmitted` ∈ {`NO`, `>30`, `<30`} → binary `target = (readmitted == "<30")` |

**Feature types**

| Group | Columns | Type |
|---|---|---|
| Identifiers | `encounter_id`, `patient_nbr` | ID |
| Demographics | `race`, `gender`, `age` (10-year bins), `weight` | categorical / ordinal |
| Admission & discharge | `admission_type_id`, `discharge_disposition_id`, `admission_source_id` | nominal codes stored as integers |
| Administrative | `payer_code` (17 values), `medical_specialty` (72 values) | categorical |
| Encounter counts | `time_in_hospital`, `num_lab_procedures`, `num_procedures`, `num_medications`, `number_outpatient`, `number_emergency`, `number_inpatient`, `number_diagnoses` | integer |
| Diagnoses | `diag_1`, `diag_2`, `diag_3` (716–789 ICD-9 codes each) | high-cardinality categorical |
| Lab results | `A1Cresult`, `max_glu_serum` | ordinal categorical |
| Medications | 23 drug columns with values No / Steady / Up / Down; `change`, `diabetesMed` | categorical / binary |

**Missing values.** Missing values are marked with `"?"`. `weight` is missing in **96.9%** of records, `medical_specialty` in 49.1%, `payer_code` in 39.6%, `race` in 2.2%, and `diag_3`, `diag_2`, `diag_1` in 1.4%, 0.35% and 0.02% (Figure A1). A loading pitfall: pandas treats the string `"None"` as missing by default, but in `A1Cresult` and `max_glu_serum` `"None"` means *"test not performed"*. That is a valid category, not missing data, and it covers 83% of rows for HbA1c. We therefore disabled pandas' default missing-value parsing.

**Class distribution.** 53.9% `NO`, 34.9% `>30`, **11.2% `<30`** (Figure A2). After cleaning, the positive rate is **11.4%**. A classifier that always predicts "not readmitted" reaches 88.6% accuracy while finding no readmitted patient, so accuracy is not a useful metric. We evaluate with ROC-AUC, PR-AUC, precision, recall and F1 for the positive class.

**Repeated patients.** 23.5% of patients have more than one encounter (up to 40). Encounters of the same patient are correlated, so all train/test and cross-validation splits are **grouped by `patient_nbr`**. Otherwise the same patient could appear in training and validation data, and the scores would be too optimistic.

## 3. Data preprocessing

Preprocessing is split into two stages to avoid data leakage:
1. **Stateless cleaning** (`src/preprocessing.py: preprocess()`): fixed rules that learn nothing from the data distribution, so it can be applied to the whole dataset before splitting. Output: `data/processed/clean.csv` (readable, not encoded).
2. **Learned transformations** (`build_preprocessor()`): scaling and one-hot encoding in an sklearn `ColumnTransformer`. It is fitted **only on training folds**, inside every model pipeline.

| Step | Decision | Justification |
|---|---|---|
| Duplicates | Checked exact duplicate rows and repeated `encounter_id`: none. Repeated patients kept. | Repeated patients are separate hospital stays, not duplicates. Removing them would lose 30% of the data. Leakage is handled by grouped splitting instead. |
| Out-of-scope rows | Removed 2,423 encounters with discharge to death or hospice (codes 11, 13, 14, 19, 20, 21) and 3 with invalid gender | These patients cannot be readmitted, so they are not part of the prediction problem (as in Strack et al.). |
| `weight` | Dropped | 96.9% missing; imputation would invent almost the whole column. |
| `payer_code`, `medical_specialty`, `race` | Missing → explicit category `"Missing"` | Missingness is frequent and likely depends on the hospital or recording system, so it may be informative. Mode imputation would bias the column toward its most common value. |
| Admission / discharge / source codes | Treated as **categorical**. NULL / Not Mapped / Not Available codes merged into `"Unknown"`. | The integers are labels, not quantities, and several codes mean "no information". |
| Diagnoses | ~700 ICD-9 codes per column aggregated into 9 clinical groups (Circulatory, Respiratory, Digestive, Diabetes, Injury, Musculoskeletal, Genitourinary, Neoplasms, Other) + Missing | One-hot encoding of 700+ codes would give thousands of sparse, rarely seen columns. The grouping follows the original paper. Raw codes are kept for feature engineering. |
| `age` | Interval → midpoint (e.g. `[70-80)` → 75) | Keeps the natural order in one numeric column. |
| Binary columns | `gender`, `change`, `diabetesMed` → 0/1 | One column is enough. |
| Rare medications | Dropped 12 drugs used in < 0.1% of encounters (two of them are constant) | Fewer than ~100 non-"No" values in ~100k rows cannot support a reliable pattern. They add noise, especially to KNN distances. |
| Outliers | IQR analysis. All values **kept**. `log1p` applied to `number_outpatient`, `number_emergency`, `number_inpatient`. | For the visit counts the median and Q1 are 0, so the IQR rule flags every non-zero visit (7–16% of rows). All values are clinically plausible. The readmission rate rises steadily with prior inpatient visits, from 8.6% (0 visits) to 40.6% (6+), so these "outliers" are the most important high-risk patients. `log1p` reduces skewness (e.g. 22.8 for emergency visits) and limits their leverage (Figures A3, A4). |
| Scaling | `StandardScaler` on all numeric features, fitted on training folds | Logistic Regression (regularisation) and KNN (Euclidean distance) depend on feature scale. |
| Encoding | One-hot for all categorical features. Categories in < 0.5% of training rows merged into one "infrequent" column. Unseen categories ignored. | Categories have no order. Merging rare levels keeps the feature space compact and stable across folds. |
| Sampling | Full data for training. KNN hyperparameters tuned on a 25,000-encounter patient-level sample. | KNN prediction cost grows with training size. The chosen KNN is then evaluated on the full training set. |

**Result.** 99,340 encounters of 69,987 patients, 11,314 positives (11.4%), 34 input columns → 146 model features after encoding, no missing values in model inputs. The data was split with `split_by_patient()` into 79,567 training encounters (55,989 patients) and 19,773 test encounters (13,998 patients). Both have a positive rate of 11.4%. The test set is not used until the final evaluation.

## Models by Member A (for the Results section)

All models were evaluated with 5-fold `StratifiedGroupKFold` cross-validation on the training set (patients never shared between folds). Hyperparameters were tuned on PR-AUC. Metrics are computed on out-of-fold predictions. "F1-optimal" means the threshold that maximises F1 on these predictions.

| Model | Tuned parameters | ROC-AUC | PR-AUC | Precision / Recall @ 0.5 | Precision / Recall @ F1-optimal | Train ROC-AUC |
|---|---|---|---|---|---|---|
| Majority-class baseline | — | 0.500 | 0.114 | 0 / 0 | 0 / 0 | 0.500 |
| Logistic Regression (`class_weight="balanced"`) | C = 0.01 (from 0.001–10) | **0.662** | **0.204** | 0.18 / 0.57 | 0.19 / 0.52 | 0.669 |
| KNN | k = 401 (from 15–401), distance weights | 0.651 | 0.199 | 0 / 0 | 0.19 / 0.43 | 1.000* |

\* Distance-weighted KNN scores every training point by itself (distance 0), so its training score is 1 by construction. This reflects memorisation, not true fit quality.

Both models clearly beat the baseline: PR-AUC is about 1.8× the positive rate. The absolute level (ROC-AUC ≈ 0.66) agrees with published results on this dataset. It shows that 30-day readmission is only partly predictable from hospital records alone: social support, post-discharge care and adherence are not recorded. Logistic Regression is the stronger and more practical of the two. It shows almost no overfitting (train–CV gap 0.007), and its coefficients are interpretable (Figure A6). The strongest risk-raising factors are discharge to a rehabilitation facility or another inpatient institution, the number of prior inpatient visits, nephrology admissions and neoplasm diagnoses. Discharge home is the strongest protective factor. KNN improves only slowly as k grows (PR-AUC 0.146 at k = 15 → 0.189 at k = 401 on the tuning sample). In 146 mostly one-hot dimensions, distances carry little information (curse of dimensionality). Without class weights KNN predicts no positives at threshold 0.5 and needs a threshold of about 0.13.

**Figures**
- A1 `A_missing_values.png`: missing values per column
- A2 `A_target_distribution.png`: original target classes
- A3 `A_outliers_boxplots.png`: boxplots of numeric features
- A4 `A_log_transform.png`: visit counts before / after `log1p`
- A5 `A_roc_pr_curves.png`: ROC and PR curves of LR and KNN
- A6 `A_lr_coefficients.png`: strongest LR coefficients
- A7 `A_confusion_matrices.png`: confusion matrices at the F1-optimal threshold

**Reference.** Strack B., DeShazo J. P., Gennings C., Olmo J. L., Ventura S., Cios K. J., Clore J. N. (2014). Impact of HbA1c Measurement on Hospital Readmission Rates: Analysis of 70,000 Clinical Database Patient Records. *BioMed Research International*, 2014, 781670.
