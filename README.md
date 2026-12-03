# Smoking Status Prediction from Health Check Data

Data Mining final project, Kazakh-British Technical University, 2026.

We predict whether a person smokes using only routine health check data: blood tests, blood pressure, body measurements, eyesight, hearing and dental results. People often hide that they smoke, for example in insurance forms or work medical checks, while these measurements are collected anyway. A model like this could flag likely smokers for extra screening.

**Task:** binary classification (`smoking`: 1 = smoker, 0 = non-smoker)
**Final model:** tuned XGBoost with class weights
**Test result:** ROC-AUC **0.853** (95% CI 0.845–0.862), PR-AUC 0.736, recall 0.890, F1 0.726

## Team

| Member | Notebooks |
|---|---|
| Ibragimova Sabina (team lead) | `00_split`, `05_boosting_tuning`, `06_final_evaluation` |
| Aitkazin Edige | `01_preprocessing`, `02_eda` |
| Ten Danil | `03_feature_selection`, `04_models_baseline` |

## Dataset

[Body signal of smoking](https://www.kaggle.com/datasets/kukuroo3/body-signal-of-smoking) (Kaggle), health screening data from South Korea.

| | |
|---|---|
| Rows | 55,692 (44,552 after removing 11,140 exact duplicates) |
| Features | 25 input features + target `smoking` |
| Class balance | 63.3% non-smokers, 36.7% smokers |
| Missing values | none (but `eyesight` uses 9.9 as a code for blindness) |

We don't use the `competition_format` split that comes with the dataset: 11,139 of its 11,140 test rows are copies of training rows, so any score on it would be too optimistic. Instead we remove duplicates first and then make our own stratified 70 / 15 / 15 split (31,186 / 6,683 / 6,683 rows).

## Results

All models were compared on the same validation set with the same `evaluate` function, and also with 5-fold cross-validation on train. The test set was used once, for the final model only.

| Model | Validation ROC-AUC | Validation PR-AUC | Validation F1 | CV ROC-AUC | Train–val gap |
|---|---|---|---|---|---|
| **XGBoost (tuned)** | **0.844** | **0.723** | **0.716** | **0.847 ± 0.003** | 0.022 |
| HistGradientBoosting (tuned) | 0.842 | 0.719 | 0.716 | 0.845 ± 0.002 | 0.025 |
| Random Forest | 0.836 | 0.704 | 0.684 | 0.840 ± 0.002 | 0.073 |
| XGBoost (default) | 0.835 | 0.700 | 0.668 | 0.832 ± 0.003 | 0.117 |
| Logistic Regression | 0.833 | 0.698 | 0.710 | 0.838 ± 0.002 | 0.006 |
| Decision Tree | 0.814 | 0.643 | 0.687 | 0.816 ± 0.003 | 0.008 |
| Dummy (baseline) | 0.503 | 0.368 | 0.369 | 0.502 ± 0.005 | — |

![Model comparison](figures/06_model_comparison.png)

### What we found

- **Boosting wins, but not by much.** Tuned XGBoost beats logistic regression by 0.011 ROC-AUC. A paired bootstrap on validation gives a 95% interval of [0.008, 0.015] for this difference, so the gain is small but real.
- **Default XGBoost overfits.** It had ROC-AUC 0.952 on train and 0.835 on validation. Small trees, a low learning rate and strong regularization brought the gap down to 0.02.
- **Class weights raise recall.** They don't change ROC-AUC, but recall for smokers goes from 0.68 to 0.80 in cross-validation. We used them instead of SMOTE.
- **The result agrees with other studies.** Published work on this data reports AUC around 0.84–0.86, and our whole test confidence interval falls inside that range.
- **Most important features:** gender, then Gtp, age, triglyceride and ALT (permutation importance). Gtp and ALT are liver enzymes, triglyceride is a blood fat.
- **Main limitation: gender.** In this data 55% of men and only 4% of women smoke. The model missed all 102 female smokers in the test set, and inside one gender ROC-AUC is only about 0.70. Removing gender lowers overall ROC-AUC only from 0.844 to 0.831, because height, weight and hemoglobin still reveal it.

![Final model on the test set](figures/06_final_test.png)

## Repository structure

```
smoking-status-prediction/
├── data/
│   ├── raw/smoking.csv          original Kaggle data
│   └── processed/               train / val / test splits (raw and *_clean)
├── notebooks/                   run in order 00 → 06
├── src/utils.py                 shared helpers: load_split, evaluate, RANDOM_STATE
├── models/                      saved models (.pkl) and the chosen threshold
├── results/                     metric tables (.csv)
├── figures/                     plots used in the report and slides
├── requirements.txt
└── README.md
```

## How to run

### Locally

```bash
git clone https://github.com/sabinaibragimova23/smoking-status-prediction.git
cd smoking-status-prediction
pip install -r requirements.txt
jupyter notebook notebooks/
```

### In Google Colab

Open a notebook with the links below and choose **Runtime → Run all**. The first cell of every notebook clones this repository, so nothing has to be uploaded by hand.

If loading a saved model gives a version error, run `!pip install -q scikit-learn==1.9.1 xgboost==3.4.1` first, then **Runtime → Restart session** and run all again.

### Run order

| # | Notebook | What it does | Author |
|---|---|---|---|
| 0 | [`00_split`](https://colab.research.google.com/github/sabinaibragimova23/smoking-status-prediction/blob/main/notebooks/00_split.ipynb) | Removes duplicates, stratified 70/15/15 split | Sabina |
| 1 | [`01_preprocessing`](https://colab.research.google.com/github/sabinaibragimova23/smoking-status-prediction/blob/main/notebooks/01_preprocessing.ipynb) | Outliers, encoding, log transform, scaling, BMI and pulse pressure | Edige |
| 2 | [`02_eda`](https://colab.research.google.com/github/sabinaibragimova23/smoking-status-prediction/blob/main/notebooks/02_eda.ipynb) | Descriptive statistics, plots, chi-square and t-tests | Edige |
| 3 | [`03_feature_selection`](https://colab.research.google.com/github/sabinaibragimova23/smoking-status-prediction/blob/main/notebooks/03_feature_selection.ipynb) | Correlation, mutual information, feature ranking, PCA | Danil |
| 4 | [`04_models_baseline`](https://colab.research.google.com/github/sabinaibragimova23/smoking-status-prediction/blob/main/notebooks/04_models_baseline.ipynb) | Dummy, Logistic Regression, Decision Tree, Random Forest | Danil |
| 5 | [`05_boosting_tuning`](https://colab.research.google.com/github/sabinaibragimova23/smoking-status-prediction/blob/main/notebooks/05_boosting_tuning.ipynb) | AdaBoost, GradientBoosting, HistGradientBoosting and XGBoost; class imbalance; tuning; overfitting checks; threshold | Sabina |
| 6 | [`06_final_evaluation`](https://colab.research.google.com/github/sabinaibragimova23/smoking-status-prediction/blob/main/notebooks/06_final_evaluation.ipynb) | Comparison of all models, final test, confidence intervals, feature importance, error analysis | Sabina |

Notebooks 04 and 05 save their models to `models/`, and 06 loads every `.pkl` from there automatically. All random steps use `RANDOM_STATE = 42`, so the results are reproducible.

## Team contribution

- **Ibragimova Sabina (team lead):** project plan and repository, duplicate analysis and data split, boosting models, class imbalance and hyperparameter tuning, model comparison, final test evaluation, error analysis, README, report and presentation.
- **Aitkazin Edige:** data preprocessing (outliers, encoding, transformations, scaling, new features), exploratory data analysis and statistical tests, report and presentation.
- **Ten Danil:** feature selection and PCA, baseline and classical models (Dummy, Logistic Regression, Decision Tree, Random Forest), report and presentation.

