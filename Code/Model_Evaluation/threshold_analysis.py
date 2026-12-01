import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)
project_folder = Path(__file__).resolve().parents[2]
test_path = project_folder / "Processed_Data" / "test.csv"
model_path = project_folder / "Models" / "xgboost_oversampled.pkl"
results_folder = project_folder / "Results" / "Model_Results"
results_folder.mkdir(parents=True, exist_ok=True)
test_data = pd.read_csv(test_path)
X_test = test_data.drop(columns=["Diabetes"])
y_test = test_data["Diabetes"]
model = joblib.load(model_path)
y_probabilities = model.predict_proba(X_test)[:, 1]
thresholds = np.arange(0.10, 0.91, 0.05)
results = []
for threshold in thresholds:
    y_predictions = (y_probabilities >= threshold).astype(int)
    accuracy = accuracy_score(y_test, y_predictions)
    precision = precision_score(y_test, y_predictions, zero_division=0)
    recall = recall_score(y_test, y_predictions, zero_division=0)
    f1 = f1_score(y_test, y_predictions, zero_division=0)
    tn, fp, fn, tp = confusion_matrix(
        y_test,
        y_predictions,
        labels=[0, 1]
    ).ravel()
    results.append({
        "Threshold": threshold,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1,
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp
    })
threshold_results = pd.DataFrame(results)
print("\nTHRESHOLD ANALYSIS RESULTS")
print(threshold_results.to_string(index=False))
results_path = results_folder / "threshold_analysis_results.csv"
threshold_results.to_csv(results_path, index=False)
print("\nRESULTS SAVED:", results_path)
metrics = ["Accuracy", "Precision", "Recall", "F1 Score"]
threshold_results.plot(
    x="Threshold",
    y=metrics,
    marker="o",
    figsize=(12, 6)
)
plt.title("XGBoost Oversampled Model - Threshold Analysis")
plt.xlabel("Classification Threshold")
plt.ylabel("Score")
plt.ylim(0, 1)
plt.grid(True)
plt.tight_layout()
chart_path = results_folder / "threshold_analysis.png"
plt.savefig(chart_path, dpi=300, bbox_inches="tight")
plt.show()
print("\nCHART SAVED:", chart_path)
print("\nTHRESHOLD ANALYSIS COMPLETED")