import pandas as pd
import matplotlib.pyplot as plt
import shap
import joblib
from pathlib import Path
project_folder = Path(__file__).resolve().parents[2]
test_path = project_folder / "Processed_Data" / "test.csv"
model_path = project_folder / "Models" / "xgboost_oversampled.pkl"
results_folder = project_folder / "Results" / "Explainability"
results_folder.mkdir(parents=True, exist_ok=True)
print("\nLOADING TEST DATA")
test_data = pd.read_csv(test_path)
X_test = test_data.drop(columns=["Diabetes"])
y_test = test_data["Diabetes"]
print("Test Shape:", X_test.shape)
print("\nLOADING TRAINED MODEL")
model = joblib.load(model_path)
classifier = model.named_steps["classifier"]
print("Model Loaded Successfully")
print("\nSELECTING SAMPLE FOR SHAP ANALYSIS")
X_sample = X_test.sample(
    n=min(1000, len(X_test)),
    random_state=42
)
print("Sample Shape:", X_sample.shape)
print("\nINITIALIZING SHAP EXPLAINER")
explainer = shap.TreeExplainer(classifier)
print("\nCALCULATING SHAP VALUES")
shap_values = explainer(X_sample)
print("SHAP Values Calculated Successfully")
print("\nGENERATING SHAP SUMMARY PLOT")
shap.plots.beeswarm(
    shap_values,
    max_display=15,
    show=False
)
plt.title("SHAP Summary Plot - XGBoost")
plt.tight_layout()
summary_path = results_folder / "shap_summary.png"
plt.savefig(
    summary_path,
    dpi=300,
    bbox_inches="tight"
)
plt.close()
print("Summary Plot Saved:", summary_path)
print("\nGENERATING SHAP FEATURE IMPORTANCE PLOT")
shap.plots.bar(
    shap_values,
    max_display=15,
    show=False
)
plt.title("SHAP Feature Importance - XGBoost")
plt.tight_layout()
importance_path = results_folder / "shap_feature_importance.png"
plt.savefig(
    importance_path,
    dpi=300,
    bbox_inches="tight"
)
plt.close()
print("Feature Importance Plot Saved:", importance_path)
print("\nGENERATING INDIVIDUAL SHAP EXPLANATION")
sample_index = 0
individual_explanation = shap_values[sample_index]
shap.plots.waterfall(
    individual_explanation,
    max_display=15,
    show=False
)
plt.title("Individual SHAP Explanation")
plt.tight_layout()
waterfall_path = results_folder / "shap_waterfall.png"
plt.savefig(
    waterfall_path,
    dpi=300,
    bbox_inches="tight"
)
plt.close()
print("Waterfall Plot Saved:", waterfall_path)
print("\nSAVING SHAP VALUES TO CSV")
shap_dataframe = pd.DataFrame(
    shap_values.values,
    columns=X_sample.columns
)
shap_dataframe.to_csv(
    results_folder / "shap_values.csv",
    index=False
)
print("\nALL SHAP ANALYSIS COMPLETED SUCCESSFULLY")