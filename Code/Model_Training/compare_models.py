import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
project_folder = Path(__file__).resolve().parents[2]
results_folder = project_folder / "Results" / "Model_Results"
result_files = [
    "logistic_regression_results.csv",
    "logistic_regression_oversampled_results.csv",
    "random_forest_results.csv",
    "random_forest_oversampled_results.csv",
    "xgboost_results.csv",
    "xgboost_oversampled_results.csv"
]
all_results = []
print("\nLOADING MODEL RESULTS")
for file in result_files:
    file_path = results_folder / file
    if file_path.exists():
        results = pd.read_csv(file_path)
        all_results.append(results)
        print("Loaded:", file)
    else:
        print("Missing:", file)
if len(all_results) == 0:
    raise FileNotFoundError("No model result files were found.")
comparison = pd.concat(all_results, ignore_index=True)
comparison = comparison.sort_values(
    by="F1 Score",
    ascending=False
)
comparison = comparison.reset_index(drop=True)
print("\nMODEL COMPARISON")
print(comparison.to_string(index=False))
comparison_path = results_folder / "all_models_comparison.csv"
comparison.to_csv(comparison_path, index=False)
print("\nCOMBINED RESULTS SAVED:", comparison_path)
metrics = [
    "Accuracy",
    "Precision",
    "Recall",
    "F1 Score",
    "ROC AUC"
]
ax = comparison.set_index("Model")[metrics].plot(
    kind="bar",
    figsize=(14, 7),
    width=0.8
)
ax.set_title("Comparison of All Model Experiments")
ax.set_xlabel("Models and Training Strategies")
ax.set_ylabel("Score")
ax.set_ylim(0, 1)
ax.legend(title="Evaluation Metrics")
ax.tick_params(axis="x", rotation=25)
plt.tight_layout()
chart_path = results_folder / "all_models_comparison.png"
plt.savefig(chart_path, dpi=300, bbox_inches="tight")
plt.show()
print("\nCOMPARISON CHART SAVED:", chart_path)
print("\nMODEL COMPARISON COMPLETED SUCCESSFULLY")