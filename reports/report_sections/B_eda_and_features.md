# Report sections (Member B): EDA, feature engineering, tree models

Figures are in `reports/figures/` (prefix `B_`). Numbers come from `notebooks/02_eda_features.ipynb` (training part only, 79,567 encounters).

## 3. Exploratory data analysis

**Summary.** The numeric features are small integer counts with long right tails (visit counts, number of medications). Categorical features are dominated by one level: 83% of encounters have no HbA1c test, 95% no glucose-serum test, and most single-drug columns are 87–99% "No". Only `insulin` (53% prescribed) and `metformin` (20%) are used often.

**Visualizations** (`B_distributions`, `B_rate_prior_visits`, `B_rate_discharge`, `B_rate_diagnosis_age`, `B_rate_diabetes_management`, `B_rate_stay_characteristics`, `B_correlation_heatmap`).

**Statistical tests.** One-way ANOVA (readmitted vs not, for each numeric feature; and across diagnosis groups), Kruskal–Wallis as a non-parametric check, and chi-square with Cramér's V for categorical features. Bonferroni correction was applied. With ~80,000 rows almost every test is significant, so effect sizes (η², Cramér's V) are used to judge importance.

**Main conclusions**
1. Prior inpatient visits are the strongest numeric signal: readmission rate 8.6% with 0 prior inpatient visits, 39.6% with 6 or more (η² = 0.027, r = 0.164).
2. Discharge destination is the strongest categorical signal (Cramér's V = 0.115): 27.7% after rehab, 20.0% after other inpatient care, 9.3% after discharge home.
3. All effects are small (η² ≤ 0.03, V ≤ 0.12, |r| ≤ 0.16), so a ROC-AUC far above 0.65–0.70 is not expected.
4. Diabetes-management variables are weak: HbA1c tested 10.0% vs not tested 11.7%; medication change 12.0% vs 10.9%; most single-drug columns are not significant after Bonferroni correction.
5. Longer stays and more diagnoses show weak monotone trends (8.4% → ~14% for 1 → 12 days; 5.4% → 12.9% for 2 → 9 diagnoses). Numeric features are only moderately correlated (max r = 0.46).
6. Primary diagnosis matters moderately (diabetes 13.1%, musculoskeletal 9.5%) and strongly determines treatment burden (`num_medications`, η² = 0.038).

## 4. Feature engineering

**New features (8, stateless rules):** `total_prior_visits`, `high_utilizer`, `n_med_changes`, `n_active_meds`, `meds_per_day`, `lab_per_day`, `a1c_tested`, `multimorbidity` (definitions and reasons in notebook section 2).

**Selection and PCA** (all inside the CV pipeline, same folds as notebook 01, Logistic Regression C = 0.01):

| Feature set | ROC-AUC | PR-AUC |
|---|---|---|
| Original 34 inputs | 0.6620 | 0.2040 |
| + 8 engineered | 0.6620 | 0.2039 |
| + engineered, ANOVA-F top 50 | 0.6604 | 0.2028 |
| + engineered, L1 selection (42 of 154 encoded features) | 0.6612 | 0.2030 |
| + engineered, PCA (90% variance, 40 components) | 0.6509 | 0.1937 |

**Decision.** The engineered features give no gain in accuracy (also not for the Random Forest) but make the model easier to explain, so they are kept as inputs for tree models. L1 selection removes 15 of 42 input columns (`A1Cresult`, `max_glu_serum`, `race`, `time_in_hospital`, `med_change`, `high_utilizer`, `multimorbidity` and 8 rarely used drugs) at a cost of 0.0008 ROC-AUC, and is offered as a compact set for linear models. PCA is not used for modelling: 40 components are needed for 90% of the variance, the classes do not separate in the first two components, and the PCA model is 0.011 ROC-AUC worse.

## 5. Models (Member B): Decision Tree and Random Forest

5-fold patient-grouped CV on the training set, tuned on PR-AUC, class weights for imbalance.

| Model | ROC-AUC | PR-AUC | Recall / precision (F1-optimal threshold) | Train–CV AUC gap |
|---|---|---|---|---|
| Decision Tree (depth 7, min leaf 500) | 0.654 | 0.204 | 0.41 / 0.21 | 0.018 |
| Random Forest (300 trees, depth 20, min leaf 60, max features 0.3) | 0.669 | 0.217 | 0.47 / 0.20 | 0.124 |

- The tree equals Logistic Regression (PR-AUC 0.205) and is readable. Deep trees with small leaves overfit (depth 14, leaf 50: train 0.29, CV 0.184).
- The Random Forest is the best model so far, but only slightly better than the linear model (+0.006 ROC-AUC, +0.012 PR-AUC): a partial answer to RQ4.
- Permutation importance (RQ2): discharge destination (0.035 PR-AUC drop), prior inpatient visits (0.029) and `total_prior_visits` (0.011) dominate; every other input is at most 0.003.
- Ranking use: the top risk decile has a 26.6% readmission rate (2.3× average); the top 20% of encounters hold 38% of all early readmissions. Precision stays near 0.20.

## Team contribution text (Member B)
Member B, EDA and features: summary statistics, distributions, correlation analysis, 7 EDA visualizations, ANOVA / Kruskal–Wallis / chi-square tests with effect sizes; 8 engineered features, feature selection (mutual information, ANOVA-F, L1), PCA (`src/features.py`); Decision Tree and Random Forest with hyperparameter tuning, overfitting check and importance analysis (`notebooks/02_eda_features.ipynb`); report sections "EDA" and "Feature engineering".
