# Report sections by Member C: Modeling, evaluation, and conclusions

*Sections 6–8 of the report (Advanced Modeling & Imbalance, Results & Test Evaluation, Conclusions, Limitations & Future Work), continuing `A` (Sections 1–3) and `B` (Sections 3–5). All numbers come from `notebooks/03_modeling.ipynb`. Figures are in `reports/figures/C_*.png`.*

---

## 6. Advanced modeling and class imbalance

### 6.1 Validation setup and anti-leakage protocol
All models in Section 6 use the exact same patient-grouped split (`split_by_patient()`, `seed = 42`: `79,567` training encounters of `55,989` patients; `19,773` test encounters of `13,998` patients; `11.4%` positive rate in both) and the same 5-fold `StratifiedGroupKFold` cross-validation scheme from notebooks 01 and 02. Preprocessing (`features.build_preprocessor_fe(feat, use_new=True, scale=...)`, 42 input features), hyperparameter tuning (`RandomizedSearchCV`, 12 iterations optimising `PR-AUC` on a `24,998`-encounter patient-grouped subsample), resampling (`SMOTE`, `RandomUnderSampler`), and threshold selection run strictly inside training folds. The held-out test set is evaluated **once** in Section 7.

### 6.2 Gradient boosting and Support Vector Machines (RQ4)
We benchmark four classifiers across two model families:
- **LightGBM (tuned):** `n_estimators = 150`, `learning_rate = 0.02`, `num_leaves = 15`, `min_child_samples = 100`, `reg_lambda = 15.0`, `class_weight = "balanced"`.
- **XGBoost (tuned):** `n_estimators = 150`, `learning_rate = 0.05`, `max_depth = 4`, `min_child_weight = 100`, `subsample = 0.85`, `colsample_bytree = 0.6`, `reg_lambda = 15.0`, `scale_pos_weight = 7.77`.
- **Linear SVM (`C = 0.01`):** `LinearSVC(class_weight="balanced")` with sigmoid probability calibration (`CalibratedClassifierCV`) on `StandardScaler`-scaled features.
- **RBF SVM (`8k` sample):** `SVC(C = 0.5, kernel = "rbf", class_weight = "balanced")` trained on an `8,000`-encounter patient-grouped subsample due to $O(n^2)$ kernel scaling.

### 6.3 Class imbalance strategies and threshold tuning (RQ3)
On tuned XGBoost (same 5 patient-grouped folds), we isolate the effect of imbalance handling inside training folds:

| Imbalance strategy (XGBoost, 5-fold CV) | Runtime | ROC-AUC | PR-AUC | Recall @ 0.50 | F1 @ 0.50 | F1 @ best | Optimal threshold |
|---|---:|---:|---:|---:|---:|---:|---:|
| No weighting (`scale_pos_weight = 1`) | 26s | 0.6677 | 0.2158 | 0.0003 | 0.0007 | 0.2822 | 0.1275 |
| **Class weighting (`scale_pos_weight = 7.77`)** | **24s** | **0.6709** | **0.2197** | **0.5846** | **0.2778** | **0.2828** | **0.5338** |
| SMOTE (inside CV) | 93s | 0.6619 | 0.2080 | 0.0018 | 0.0035 | 0.2789 | 0.1624 |
| Random Undersampling (inside CV) | 14s | 0.6618 | 0.2073 | 0.6179 | 0.2693 | 0.2770 | 0.5426 |

**Threshold selection (XGBoost OOF):**
- **Default (`0.5000`):** `Precision = 0.1822`, `Recall = 0.5846`, `F1 = 0.2778`, `F2 = 0.4055` (`36.6%` of encounters flagged).
- **F1-optimal (`0.5338`):** `Precision = 0.1999`, `Recall = 0.4837`, `F1 = 0.2828`, `F2 = 0.3767` (`27.6%` flagged).
- **F2-optimal screening (`0.4278`):** `Precision = 0.1648`, `Recall = 0.7280`, `F1 = 0.2688`, `F2 = 0.4279` (`50.4%` flagged).

Cost-sensitive weighting (`scale_pos_weight = 7.77`) achieves the highest `PR-AUC` (`0.2197`) while running 4× faster than **SMOTE** (`93s`), which degrades `PR-AUC` to `0.2080` because interpolating synthetic points across sparse one-hot columns introduces noise. **Random Undersampling** discards ~87% of majority encounters and lowers `PR-AUC` to `0.2073`. Without loss weighting (`spw = 1`), predicted scores remain near the `11.4%` prevalence so default `0.50` recall collapses (`0.0003`). Tuning the threshold controls the clinical operating point: `0.5338` balances precision and recall, whereas lowering the cut-off to `0.4278` (`F2-optimal`) captures `72.8%` of early readmissions for broader post-discharge follow-up (Figure C2).

---

## 7. Results and hold-out test evaluation

### 7.1 Full 5-fold CV comparison across all project models

| Model | Stage | ROC-AUC | PR-AUC | Precision / Recall @ 0.5 | F1 @ 0.5 | Precision / Recall @ best | F1 @ best | Best threshold | Train–CV AUC gap |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Majority-class baseline | A | 0.5000 | 0.1140 | 0.00 / 0.00 | 0.0000 | 0.00 / 0.00 | 0.0000 | 0.5000 | 0.0000 |
| Logistic Regression (`C = 0.01`, balanced) | A | 0.6620 | 0.2040 | 0.18 / 0.57 | 0.2737 | 0.19 / 0.52 | 0.2786 | 0.5215 | 0.0068 |
| KNN (`k = 401`, distance) | A | 0.6511 | 0.1988 | 0.00 / 0.00 | 0.0000 | 0.19 / 0.43 | 0.2655 | 0.1290 | 0.3489 |
| Decision Tree (`depth = 7, leaf = 500`) | B | 0.6540 | 0.2042 | 0.17 / 0.61 | 0.2639 | 0.21 / 0.41 | 0.2752 | 0.5727 | 0.0175 |
| Random Forest (`300 trees, depth = 20`) | B | 0.6690 | 0.2166 | 0.20 / 0.48 | 0.2825 | 0.20 / 0.47 | 0.2834 | 0.5070 | 0.1241 |
| **XGBoost (tuned, `spw = 7.77`)** | **C** | **0.6709** | **0.2197** | **0.18 / 0.58** | **0.2778** | **0.20 / 0.48** | **0.2828** | **0.5338** | **0.0371** |
| LightGBM (tuned, balanced) | C | 0.6667 | 0.2149 | 0.18 / 0.59 | 0.2739 | 0.21 / 0.44 | 0.2799 | 0.5508 | 0.0172 |
| Linear SVM (`C = 0.01`, calibrated) | C | 0.6607 | 0.2026 | 0.29 / 0.00 | 0.0011 | 0.19 / 0.51 | 0.2762 | 0.1231 | 0.0089 |
| RBF SVM (`8k` sample) | C | 0.6172 | 0.1660 | 0.00 / 0.00 | 0.0000 | 0.15 / 0.64 | 0.2478 | 0.1059 | 0.2222 |

- **Gradient boosting outperforms all prior models (Figure C1):** Tuned **XGBoost** leads on CV with `PR-AUC = 0.2197` and `ROC-AUC = 0.6709`, followed by Random Forest (`0.2166`) and LightGBM (`0.2149`).
- **Overfitting control:** Shallow trees (`max_depth = 4`, `num_leaves = 15`), high minimum leaf weights (`100`), and L2 regularisation (`reg_lambda = 15.0`) keep the train–CV gap small for LightGBM (`0.0172`) and XGBoost (`0.0371`), avoiding the heavy overfitting of Random Forest (`0.1241`) and RBF SVM (`0.2222`).

### 7.2 Single-use hold-out test evaluation (`19,773` unseen encounters)
We refitted the winning **XGBoost** pipeline and the interpretable **Logistic Regression** baseline on the full training set (`79,567` encounters) and evaluated them once on the locked test set (`2,244` positive and `17,529` negative encounters, `11.35%` base rate) using frozen CV thresholds:

| Test model | Threshold | ROC-AUC | PR-AUC | Precision | Recall | F1 | TP / FP / TN / FN | Top-10% rate (Lift) | Top-20% capture |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|
| Logistic Regression (`C = 0.01`) | 0.5215 | 0.6709 | 0.2113 | 0.1934 | 0.5263 | 0.2828 | 1181 / 4926 / 12603 / 1063 | 25.29% (**2.23×**) | 38.77% |
| **XGBoost (F1-optimal)** | **0.5338** | **0.6784** | **0.2371** | **0.2060** | **0.5009** | **0.2919** | **1124 / 4332 / 13197 / 1120** | **27.67% (2.44×)** | **40.73%** |
| **XGBoost (F2-screening)** | **0.4278** | **0.6784** | **0.2371** | **0.1525** | **0.7687** | 0.2546 | **1725 / 9583 / 7946 / 519** | **27.67% (2.44×)** | **40.73%** |

- **Zero overfitting on unseen patients:** Test metrics (`ROC-AUC = 0.6784`, `PR-AUC = 0.2371`) slightly exceed CV scores and outperform Logistic Regression by `+0.0258` PR-AUC.
- **Risk decile stratification (Figure C3):** Readmission rate decreases monotonically from **27.65%** in the highest-risk decile `D1` (**2.44×** the `11.35%` baseline) and **18.56%** in `D2` down to **3.89%** in `D10`. The top 20% highest-risk encounters capture **40.7%** of all 30-day readmissions (`52.6%` in the top 30%), while the F2 threshold (`0.4278`) identifies **76.9%** (`1,725 / 2,244`) of early readmissions.
- **Test permutation importance (Figure C4):** Shuffling test features confirms that `number_inpatient` (`0.0413` PR-AUC drop), `discharge_disposition_id` (`0.0344`), and engineered `total_prior_visits` (`0.0121`) and `high_utilizer` (`0.0037`) drive performance far more than diabetes-management variables (`A1Cresult`, medication changes).

**Figures (Member C)**
- C1 `C_roc_pr_curves.png`: out-of-fold ROC and Precision–Recall curves (LightGBM, XGBoost, Linear SVM)
- C2 `C_imbalance_thresholds.png`: CV comparison of imbalance methods and Precision–Recall–F1 threshold trade-off
- C3 `C_test_evaluation.png`: test confusion matrix (`XGBoost @ 0.53`) and test readmission rate across risk deciles `D1–D10`
- C4 `C_feature_importance.png`: top-15 test permutation importance (`PR-AUC` drop)

---

## 8. Conclusions, limitations, and future work

### 8.1 Answers to research questions
- **RQ1 (Predictability):** Routinely collected hospital records predict 30-day readmission clearly better than a majority-class baseline (`PR-AUC = 0.2371` vs `0.1135` on test; `ROC-AUC = 0.6784`), though unrecorded post-discharge factors cap absolute precision.
- **RQ2 (Key drivers):** Prior hospital utilisation (`number_inpatient`, `total_prior_visits`, `high_utilizer`) and discharge destination (`discharge_disposition_id`) are the strongest predictors across Logistic Regression, Random Forest, and XGBoost.
- **RQ3 (Class imbalance):** Cost-sensitive loss weighting (`scale_pos_weight = 7.77`) outperforms SMOTE and random undersampling in both `PR-AUC` (`0.2197` vs `0.2080` / `0.2073`) and speed, while threshold tuning (`0.5338` for F1 vs `0.4278` for F2 achieving `76.9%` test recall) lets hospitals match intervention volume to follow-up capacity.
- **RQ4 (Model complexity):** Regularised gradient boosting (**XGBoost**, **LightGBM**) achieves the highest `PR-AUC` and improves over Logistic Regression on the test set (`+0.0258` PR-AUC) while avoiding the severe overfitting of Random Forest (`gap = 0.1241`) and RBF SVM (`0.2222`).

### 8.2 Limitations and future improvements
1. **Unobserved post-discharge and social factors:** The dataset lacks outpatient follow-up attendance, home care support, socioeconomic status, and medication adherence after discharge. Integrating post-discharge EHR/claims events would raise achievable precision.
2. **Post-hoc probability calibration:** Training with `scale_pos_weight = 7.77` shifts raw scores upward for threshold classification. Fitting isotonic or Platt calibration on a dedicated calibration split would provide well-calibrated absolute risk probabilities for clinicians.
3. **Longitudinal patient trajectories and diagnosis embeddings:** Modelling encounters as independent rows ignores changes across repeated admissions. Adding longitudinal lag features (lab trends, medication escalations, days since prior discharge) and learned embeddings for full ICD-9 codes would better capture patient deterioration over time.