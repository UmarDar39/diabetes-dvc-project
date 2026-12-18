# Diabetes Classification using Scikit-learn, Git and DVC

## Project Overview

Binary classification (`diabetes` = 0/1) on a synthetic dataset of 5,000 patients with 15 features
(age, sex, bmi, blood pressure, glucose, hba1c, insulin, cholesterol, etc.).
Data and models are versioned with **DVC**, code is versioned with **Git/GitHub**.

## Project Structure

```
├── data/raw/diabetes.csv            # original dataset (DVC tracked)
├── data/processed/                  # train_split, test_split, train_scaled, test_scaled, train_smote (DVC tracked)
├── models/                          # logistic_regression.pkl, random_forest.pkl, knn.pkl, minmax_scaler.pkl (DVC tracked)
├── src/preprocess.py                # preprocessing script
├── src/train.py                     # training + evaluation script
├── notebooks/diabetes_classification.ipynb
├── results/model_comparison.csv
├── requirements.txt
└── *.dvc files                      # DVC pointers committed to Git
```

## Workflow

1. Load raw data (5000 rows; class 1 = 64.6%, class 0 = 35.4%).
2. **Stratified 80/20 split** (`random_state=42`) → 4000 train / 1000 test, class ratio preserved.
3. **Min-Max scaling** with `MinMaxScaler` — fitted on the training set only, then applied to the test set (avoids data leakage).
4. **SMOTE** applied to the **training set only** → classes balanced 2584 / 2584. Test set is never resampled.
5. Each dataset version is saved to `data/processed/` and tracked with `dvc add`.
6. Three models trained on `train_smote.csv`, evaluated on the untouched test set (1000 rows).
7. Models saved as `.pkl` and tracked with DVC.

## Results (positive class = diabetes = 1)

| Model               | Accuracy | Precision | Recall |
| ------------------- | -------- | --------- | ------ |
| Logistic Regression | 0.9600   | 0.9856    | 0.9520 |
| Random Forest       | 1.0000   | 1.0000    | 1.0000 |
| KNN (k=5)           | 0.9010   | 0.9566    | 0.8870 |

**Observation:** Random Forest scores 100% because this is a synthetic dataset whose label is almost
a deterministic function of features such as `hba1c` / `fasting_glucose`; real-world data would not give perfect scores.
Logistic Regression is the best "realistic" model; KNN is the weakest.

## How to Reproduce

```bash
git clone <https://github.com/UmarDar39/diabetes-dvc-project.git>
cd diabetes-dvc-project
python -m venv venv && source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
dvc pull            # (if remote is available)  OR  run the scripts below
python src/preprocess.py
python src/train.py
```

## DVC Tracking

```bash
dvc list . --dvc-only -R     # shows DVC tracked files
dvc status                   # "Data and pipelines are up to date."
```
