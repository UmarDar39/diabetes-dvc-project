"""Step 1: Data preprocessing.
split (80/20 stratified) -> MinMax scaling -> SMOTE (train only) -> save CSVs
"""
import os
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from imblearn.over_sampling import SMOTE

RANDOM_STATE = 42
RAW = "data/raw/diabetes.csv"
OUT = "data/processed"
TARGET = "diabetes"

os.makedirs(OUT, exist_ok=True)
os.makedirs("models", exist_ok=True)

df = pd.read_csv(RAW)
X = df.drop(columns=[TARGET])
y = df[TARGET]
print("Full dataset:", df.shape)
print("Class distribution (full):\n", y.value_counts().to_dict())

# 1) Stratified 80/20 split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE
)
pd.concat([X_train, y_train], axis=1).to_csv(f"{OUT}/train_split.csv", index=False)
pd.concat([X_test, y_test], axis=1).to_csv(f"{OUT}/test_split.csv", index=False)
print("Train:", X_train.shape, "Test:", X_test.shape)

# 2) Min-Max scaling (fit on TRAIN only, then transform both)
scaler = MinMaxScaler()
X_train_s = pd.DataFrame(scaler.fit_transform(X_train), columns=X.columns, index=X_train.index)
X_test_s = pd.DataFrame(scaler.transform(X_test), columns=X.columns, index=X_test.index)
pd.concat([X_train_s, y_train], axis=1).to_csv(f"{OUT}/train_scaled.csv", index=False)
pd.concat([X_test_s, y_test], axis=1).to_csv(f"{OUT}/test_scaled.csv", index=False)
joblib.dump(scaler, "models/minmax_scaler.pkl")

# 3) SMOTE on TRAIN only
print("Train class distribution BEFORE SMOTE:", y_train.value_counts().to_dict())
smote = SMOTE(random_state=RANDOM_STATE)
X_train_sm, y_train_sm = smote.fit_resample(X_train_s, y_train)
print("Train class distribution AFTER SMOTE:", y_train_sm.value_counts().to_dict())
pd.concat([X_train_sm, y_train_sm], axis=1).to_csv(f"{OUT}/train_smote.csv", index=False)

print("Saved files:", sorted(os.listdir(OUT)))
