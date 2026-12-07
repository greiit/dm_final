# Prediction of 30-day Hospital Readmission for Diabetic Patients

**Course:** Data Mining, Final Project
**Team:** Kumar Aray, Zhumabek Askerbekuly, Izimbetova Aigerim
**Project type:** Classification

## Final Deliverables
- [Final Presentation](reports/presentation_final.pptx)
- [Final Project Report](reports/report_final.docx)
- [Team Contributions](reports/TEAM_CONTRIBUTIONS.md)
- [Jupyter Notebooks](notebooks/)
- [Results and Figures](reports/)
- [Dataset](https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008)
  
## Problem
Predict whether a diabetic patient will be readmitted to the hospital within 30 days of discharge
(`readmitted == "<30"` → `target = 1`, everything else → `0`). Early readmissions are costly and often
preventable, so identifying high-risk patients at discharge helps hospitals target follow-up care.

Research questions:
1. Can routine encounter data predict 30-day readmission clearly better than a majority-class baseline?
2. Which factors are most associated with early readmission (prior visits, discharge destination, diagnoses, diabetes management)?
3. Does handling class imbalance improve recall of readmitted patients at acceptable precision?
4. Do complex models (tree ensembles, boosting) beat an interpretable linear model?

## Dataset
Diabetes 130-US Hospitals for Years 1999–2008 (UCI Machine Learning Repository, id 296), licence CC BY 4.0.
Link: https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008

- 101,766 encounters, 71,518 patients, 50 columns (47 features + 2 IDs + target)
- Target: 11.2% `<30`, 34.9% `>30`, 53.9% `NO` → binary target with 11.4% positives after cleaning
- Main issues: `weight` 97% missing, `medical_specialty` 49%, `payer_code` 40%; ~700 ICD-9 codes per diagnosis column; repeated patients

## Setup
```bash
git clone https://github.com/greiit/dm_final
cd dm_final
python -m venv .venv                
source .venv/bin/activate          
pip install -r requirements.txt
python scripts/download_data.py      
```

## File structure
```
README.md
requirements.txt
TASKS.md                      # who does what
data/                         # raw and processed data are NOT committed (see data/README.md)
  raw/diabetic_data.csv       # created by scripts/download_data.py
  processed/clean.csv         # created by notebook 01
  processed/features.csv      # created by notebook 02
scripts/download_data.py
src/
  config.py                   # paths, RANDOM_STATE = 42, target / group column names
  preprocessing.py            # (A) load_data, preprocess, build_preprocessor, reports
  features.py                 # (B) feature engineering, selection, PCA
  models.py                   # (C) split_by_patient, models, evaluation
notebooks/
  01_preprocessing.ipynb      # (A) problem, data, preprocessing, baseline / LR / KNN
  02_eda_features.ipynb       # (B) EDA, statistical tests, features, DT / RF
  03_modeling.ipynb           # (C) boosting / SVM, final comparison, test set
reports/
  figures/                    # project visualisations
  report_sections/            # individual report sections
  TEAM_CONTRIBUTIONS.md        # team contribution statement
  presentation_final.pptx     # final presentation
  report_final.docx           # final project report
  results_A.csv               # baseline, LR, KNN results
  results_B.csv               # Decision Tree and Random Forest results
  results_C.csv               # advanced modelling results
  test_results.csv            # final hold-out test results
```

## Run order
Run from the project root with the virtual environment active.

1. `python scripts/download_data.py`
2. `notebooks/01_preprocessing.ipynb` → writes `data/processed/clean.csv` and `reports/results_A.csv` (~4 min, KNN tuning is the slow part)
3. `notebooks/02_eda_features.ipynb` → writes `data/processed/features.csv`
4. `notebooks/03_modeling.ipynb` → trains, tunes and evaluates models; uses the test set once

Open the notebooks with `jupyter notebook` (Windows: `py -m jupyter notebook`) and use *Run All*.
Each notebook can be run on its own as long as the files from the previous step exist.

## Methodology notes
- **No leakage:** `preprocess()` contains only fixed, rule-based cleaning. Everything learned from data
  (scaling, one-hot categories) lives in `build_preprocessor()` and is fitted inside each model `Pipeline`
  on training folds only.
- **Grouped splits:** 23.5% of patients have several encounters, so train/test and CV folds are split by
  `patient_nbr` (`split_by_patient()`, `StratifiedGroupKFold`).
- **Test set** (20% of patients) is used only once, for the final model in notebook 03.

## Reproducibility
All random seeds come from `src/config.py` (`RANDOM_STATE = 42`).
