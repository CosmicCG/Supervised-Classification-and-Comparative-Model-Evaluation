# Predicting Arthritis and Inflammatory Back Pain in Young Adults

CS 4375 Machine Learning mini project · Mamoudou Balde, Donovan Okwonna

We compare seven classifiers (a baseline, Logistic Regression, Decision Tree, KNN, Naive Bayes, Random Forest and our own bagged trees) on three public health datasets, to see which can best identify young adults with arthritis or inflammatory back pain (IBP).

## Setup

```bash
pip install -r requirements.txt
```

Requires Python 3.10+.

## How to run

Run these from the project folder, in order:

```bash
# 1. Get the data (about 110 MB; saved to data/raw/)
python src/download_data.py

# 2. Clean each dataset (saved to data/processed/)
python src/prep_nhanes.py
python src/prep_brfss.py        # takes a few minutes
python src/prep_vertebral.py

# 3. Optional: check the cleaning and bagging code
python tests/test_prep_synthetic.py
python tests/test_bagging.py

# 4. Train and evaluate every model on every task (about 30-60 min, mostly BRFSS)
python src/run_experiments.py

# 5. Bias-variance analysis
python src/run_bias_variance.py

# 6. Summary table comparing the datasets
python src/compare_datasets.py
```

Results go to `results/` (CSV tables) and `figures/` (charts). All random steps use seed 42, so every run gives the same numbers.

**Faster runs while testing:** run one task with `--task`, or use a smaller BRFSS sample:

```bash
python src/run_experiments.py --task vertebral_abnormal
python src/run_experiments.py --brfss-sample 40000
```

The tasks are `nhanes_arthritis`, `nhanes_ibp`, `brfss_arthritis`, `vertebral_abnormal`, and two leakage checks: `nhanes_arthritis_no_nsaid` and `brfss_arthritis_with_walking`.

**If the BRFSS download fails (HTTP 403):** download [LLCP2024XPT.zip](https://www.cdc.gov/brfss/annual_data/2024/files/LLCP2024XPT.zip) in your browser, save it to `data/raw/brfss/`, then run `python src/download_data.py --only brfss` to unzip it.

## Data

| Dataset | Who | Prediction target |
|---|---|---|
| [NHANES 2009–2010](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2009/DataFiles/ARQ_F.htm) | 2,643 adults aged 20–44 | Doctor-diagnosed arthritis, and IBP (Calin criteria) |
| [BRFSS 2024](https://www.cdc.gov/brfss/annual_data/annual_2024.html) | 138,676 adults aged 18–44 | Ever told you have arthritis |
| [UCI Vertebral Column](https://archive.ics.uci.edu/dataset/212/vertebral+column) | 310 patients | Abnormal vs normal spine |

The `data/` folder is not on GitHub because the files are too large. Step 1 downloads them.

## What each file does

```
src/
  download_data.py       downloads the three datasets
  prep_nhanes.py         joins 6 NHANES files, builds the arthritis and IBP labels
  prep_brfss.py          filters BRFSS to ages 18-44 and recodes its special codes
  prep_vertebral.py      cleans the vertebral dataset
  models.py              the 7 models and the shared preprocessing pipeline
  bagging.py             our own bagged trees and bias-variance code
  evaluate.py            metrics and plots
  run_experiments.py     main experiment: every model x every task
  run_bias_variance.py   bootstrap bias-variance estimate
  compare_datasets.py    cross-dataset summary
tests/                   checks for the cleaning and bagging code
results/                 output tables (all_metrics.csv has every result)
figures/                 output charts
report/                  predictions.md and the AI prompt log
```

## Main outputs

| File | What it shows |
|---|---|
| `results/all_metrics.csv` | Every model, task and imbalance strategy: precision, recall, F1, PR-AUC, ROC-AUC |
| `results/cross_dataset_summary.csv` | Best model and top features per dataset |
| `figures/pr_<task>.png`, `figures/roc_<task>.png` | Precision-recall and ROC curves |
| `figures/cm_<task>.png` | Confusion matrices at the default and tuned thresholds |
| `figures/vc_*_<task>.png`, `figures/bv_*_<task>.png` | Bias-variance and complexity curves |
| `figures/importance_<task>.png` | Most important features |
