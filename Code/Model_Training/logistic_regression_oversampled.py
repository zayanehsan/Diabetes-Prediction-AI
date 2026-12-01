import pandas as pd
import joblib
from pathlib import Path
from imblearn.pipeline import Pipeline
from imblearn.over_sampling import RandomOverSampler
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)
project_folder = Path(__file__).resolve().parents[2]
train_path = project_folder / "Processed_Data" / "train.csv"
test_path = project_folder / "Processed_Data" / "test.csv"
models_folder = project_folder / "Models"
results_folder = project_folder / "Results" / "Model_Results"
models_folder.mkdir(parents=True, exist_ok=True)
results_folder.mkdir(parents=True, exist_ok=True)
print("\nLOADING DATASETS")
train_data = pd.read_csv(train_path)
test_data = pd.read_csv(test_path)
X_train = train_data.drop(columns=["Diabetes"])
y_train = train_data["Diabetes"]
X_test = test_data.drop(columns=["Diabetes"])
y_test = test_data["Diabetes"]
print("Training Shape:", X_train.shape)
print("Testing Shape:", X_test.shape)
print("\nCLASS DISTRIBUTION BEFORE OVERSAMPLING")
print(y_train.value_counts())
print("\nINITIALIZING OVERSAMPLED LOGISTIC REGRESSION")
model = Pipeline([
    ("scaler", StandardScaler()),
    ("oversampler", RandomOverSampler(
        sampling_strategy=0.5,
        random_state=42
    )),
    ("classifier", LogisticRegression(max_iter=1000))
])
print("\nTRAINING MODEL")
model.fit(X_train, y_train)
print("Model Training Completed")
print("\nCLASS DISTRIBUTION AFTER OVERSAMPLING")
oversampler = model.named_steps["oversampler"]
resampled_y = y_train.iloc[oversampler.sample_indices_]
print(resampled_y.value_counts())
print("\nMAKING PREDICTIONS")
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]
print("\nMODEL EVALUATION")
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, zero_division=0)
recall = recall_score(y_test, y_pred, zero_division=0)
f1 = f1_score(y_test, y_pred, zero_division=0)
roc_auc = roc_auc_score(y_test, y_prob)
print("Accuracy:", accuracy)
print("Precision:", precision)
print("Recall:", recall)
print("F1 Score:", f1)
print("ROC AUC:", roc_auc)
print("\nCLASSIFICATION REPORT")
print(classification_report(
    y_test,
    y_pred,
    target_names=["No Diabetes", "Diabetes"],
    zero_division=0
))
print("\nCONFUSION MATRIX")
cm = confusion_matrix(y_test, y_pred)
print(cm)
results = pd.DataFrame([{
    "Model": "Logistic Regression (Random Oversampling 0.5)",
    "Accuracy": accuracy,
    "Precision": precision,
    "Recall": recall,
    "F1 Score": f1,
    "ROC AUC": roc_auc
}])
results_path = results_folder / "logistic_regression_oversampled_results.csv"
results.to_csv(results_path, index=False)
print("\nSAVING TRAINED MODEL")
model_path = models_folder / "logistic_regression_oversampled.pkl"
joblib.dump(model, model_path)
print("Model Saved:", model_path)
print("Results Saved:", results_path)
print("\nOVERSAMPLED LOGISTIC REGRESSION COMPLETED SUCCESSFULLY")