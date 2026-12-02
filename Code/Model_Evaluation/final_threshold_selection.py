import pandas as pd
import joblib
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)
from imblearn.pipeline import Pipeline
from imblearn.over_sampling import RandomOverSampler
from xgboost import XGBClassifier
project_folder = Path(__file__).resolve().parents[2]
train_path = project_folder / "Processed_Data" / "train.csv"
test_path = project_folder / "Processed_Data" / "test.csv"
models_folder = project_folder / "Models"
results_folder = project_folder / "Results" / "Model_Results"
models_folder.mkdir(parents=True, exist_ok=True)
results_folder.mkdir(parents=True, exist_ok=True)
print("\nLOADING DATA")
train_data = pd.read_csv(train_path)
test_data = pd.read_csv(test_path)
X = train_data.drop(columns=["Diabetes"])
y = train_data["Diabetes"]
X_test = test_data.drop(columns=["Diabetes"])
y_test = test_data["Diabetes"]
X_train, X_val, y_train, y_val = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)
print("Training Shape:", X_train.shape)
print("Validation Shape:", X_val.shape)
print("Testing Shape:", X_test.shape)
print("\nINITIALIZING MODEL")
model = Pipeline([
    ("oversampler", RandomOverSampler(
        sampling_strategy=0.5,
        random_state=42
    )),
    ("classifier", XGBClassifier(
        n_estimators=100,
        learning_rate=0.1,
        max_depth=6,
        random_state=42,
        eval_metric="logloss",
        n_jobs=-1
    ))
])
print("\nTRAINING MODEL")
model.fit(X_train, y_train)
print("\nGENERATING VALIDATION PROBABILITIES")
val_prob = model.predict_proba(X_val)[:, 1]
thresholds = [
    0.10, 0.15, 0.20, 0.25, 0.30,
    0.35, 0.40, 0.45, 0.50, 0.55,
    0.60, 0.65, 0.70, 0.75, 0.80,
    0.85, 0.90
]
results = []
print("\nVALIDATION THRESHOLD ANALYSIS")
for threshold in thresholds:
    val_pred = (val_prob >= threshold).astype(int)
    accuracy = accuracy_score(y_val, val_pred)
    precision = precision_score(y_val, val_pred, zero_division=0)
    recall = recall_score(y_val, val_pred, zero_division=0)
    f1 = f1_score(y_val, val_pred, zero_division=0)
    results.append({
        "Threshold": threshold,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1
    })
threshold_results = pd.DataFrame(results)
print(threshold_results.to_string(index=False))
threshold_results.to_csv(
    results_folder / "validation_threshold_results.csv",
    index=False
)
best_threshold = threshold_results.loc[
    threshold_results["F1 Score"].idxmax(),
    "Threshold"
]
print("\nBEST THRESHOLD:", best_threshold)
print("\nEVALUATING ON TEST DATA")
test_prob = model.predict_proba(X_test)[:, 1]
test_pred = (test_prob >= best_threshold).astype(int)
accuracy = accuracy_score(y_test, test_pred)
precision = precision_score(y_test, test_pred, zero_division=0)
recall = recall_score(y_test, test_pred, zero_division=0)
f1 = f1_score(y_test, test_pred, zero_division=0)
roc_auc = roc_auc_score(y_test, test_prob)
print("\nFINAL TEST RESULTS")
print("Threshold:", best_threshold)
print("Accuracy:", accuracy)
print("Precision:", precision)
print("Recall:", recall)
print("F1 Score:", f1)
print("ROC AUC:", roc_auc)
print("\nCONFUSION MATRIX")
print(confusion_matrix(y_test, test_pred))
final_results = pd.DataFrame([{
    "Model": "XGBoost (Random Oversampling 0.5)",
    "Threshold": best_threshold,
    "Accuracy": accuracy,
    "Precision": precision,
    "Recall": recall,
    "F1 Score": f1,
    "ROC AUC": roc_auc
}])
final_results.to_csv(
    results_folder / "final_xgboost_threshold_results.csv",
    index=False
)
plt.figure(figsize=(10, 6))
plt.plot(
    threshold_results["Threshold"],
    threshold_results["F1 Score"],
    marker="o"
)
plt.xlabel("Threshold")
plt.ylabel("F1 Score")
plt.title("Validation F1 Score vs Threshold")
plt.grid(True)
plt.tight_layout()
plt.savefig(
    results_folder / "validation_threshold_analysis.png",
    dpi=300
)
plt.close()
model_path = models_folder / "xgboost_threshold_selected.pkl"
joblib.dump(model, model_path)
print("\nMODEL SAVED:", model_path)
print("\nTHRESHOLD ANALYSIS COMPLETED SUCCESSFULLY")