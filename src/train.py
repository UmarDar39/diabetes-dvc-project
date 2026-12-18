"""Step 2: Train 3 models on SMOTE train set, evaluate on untouched (scaled) test set."""
import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score

TARGET = "diabetes"
train = pd.read_csv("data/processed/train_smote.csv")
test = pd.read_csv("data/processed/test_scaled.csv")   # original test rows, only scaled (no SMOTE)
X_train, y_train = train.drop(columns=[TARGET]), train[TARGET]
X_test, y_test = test.drop(columns=[TARGET]), test[TARGET]

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42),
    "KNN": KNeighborsClassifier(n_neighbors=5),
}
files = {
    "Logistic Regression": "models/logistic_regression.pkl",
    "Random Forest": "models/random_forest.pkl",
    "KNN": "models/knn.pkl",
}

rows = []
for name, model in models.items():
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    rows.append({
        "Model": name,
        "Accuracy": round(accuracy_score(y_test, pred), 4),
        "Precision": round(precision_score(y_test, pred), 4),
        "Recall": round(recall_score(y_test, pred), 4),
    })
    joblib.dump(model, files[name])

results = pd.DataFrame(rows)
results.to_csv("results/model_comparison.csv", index=False)
print(results.to_string(index=False))
print("\nTest set size:", len(test), "| class counts:", y_test.value_counts().to_dict())
