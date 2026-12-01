import pandas as pd
import numpy as np
import zipfile
from pathlib import Path
from itertools import combinations
from sklearn.model_selection import StratifiedGroupKFold
project_folder = Path(__file__).resolve().parent.parent
dataset_path = project_folder / "Dataset" / "Original_Dataset.zip"
processed_folder = project_folder / "Processed_Data"
processed_folder.mkdir(parents=True, exist_ok=True)
print("\nLOADING ORIGINAL DATASET")
with zipfile.ZipFile(dataset_path, "r") as zip_file:
    csv_file = [
        name for name in zip_file.namelist()
        if name.endswith(".csv")
    ][0]
    with zip_file.open(csv_file) as file:
        df = pd.read_csv(file)
print("Original Dataset Shape:", df.shape)
print("\nEXCLUDING PREDIABETES RECORDS")
df = df[df["Diabetes_012"].isin([0, 2])].copy()
df["Diabetes"] = df["Diabetes_012"].map({
    0: 0,
    2: 1
})
df = df.drop(columns=["Diabetes_012"])
print("Dataset Shape After Excluding Prediabetes:", df.shape)
print("\nTARGET DISTRIBUTION")
print(df["Diabetes"].value_counts())
print(df["Diabetes"].value_counts(normalize=True) * 100)
print("\nREMOVING EXACT DUPLICATE ROWS")
duplicate_count = df.duplicated().sum()
print("Exact Duplicate Rows Found:", duplicate_count)
df = df.drop_duplicates().copy()
print("Dataset Shape After Removing Duplicates:", df.shape)
print("Remaining Duplicate Rows:", df.duplicated().sum())
print("\nCHECKING MISSING VALUES")
print("Total Missing Values:", df.isnull().sum().sum())
print("\nCHECKING TARGET DISTRIBUTION AFTER DUPLICATE REMOVAL")
print(df["Diabetes"].value_counts())
print(df["Diabetes"].value_counts(normalize=True) * 100)
print("\nPREPARING FEATURES AND TARGET")
X = df.drop(columns=["Diabetes"])
y = df["Diabetes"]
print("Features Shape:", X.shape)
print("Target Shape:", y.shape)
print("\nCHECKING CONFLICTING FEATURE GROUPS")
feature_groups = df.groupby(
    list(X.columns),
    dropna=False
)["Diabetes"].nunique()
conflicting_groups = feature_groups[feature_groups > 1]
print("Conflicting Feature Groups:", len(conflicting_groups))
print("\nCREATING GROUP IDENTIFIERS")
groups = pd.MultiIndex.from_frame(X).factorize()[0]
print("Unique Feature Groups:", len(np.unique(groups)))
print("\nCREATING 70-30 TRAIN TEST SPLIT")
splitter = StratifiedGroupKFold(
    n_splits=10,
    shuffle=True,
    random_state=42
)
splits = list(splitter.split(X, y, groups))
overall_positive_rate = y.mean()
best_score = float("inf")
best_test_indices = None
for selected_folds in combinations(range(10), 3):
    test_indices_candidate = np.concatenate([
        splits[i][1] for i in selected_folds
    ])
    test_size_ratio = len(test_indices_candidate) / len(df)
    test_positive_rate = y.iloc[test_indices_candidate].mean()
    size_difference = abs(test_size_ratio - 0.30)
    class_difference = abs(
        test_positive_rate - overall_positive_rate
    )
    score = size_difference + class_difference
    if score < best_score:
        best_score = score
        best_test_indices = test_indices_candidate
test_indices = np.sort(best_test_indices)
train_mask = np.ones(len(df), dtype=bool)
train_mask[test_indices] = False
train_indices = np.where(train_mask)[0]
X_train = X.iloc[train_indices].copy()
X_test = X.iloc[test_indices].copy()
y_train = y.iloc[train_indices].copy()
y_test = y.iloc[test_indices].copy()
print("\nTRAINING DATA")
print("X_train Shape:", X_train.shape)
print("y_train Shape:", y_train.shape)
print("\nTESTING DATA")
print("X_test Shape:", X_test.shape)
print("y_test Shape:", y_test.shape)
print("\nACTUAL SPLIT PERCENTAGES")
print("Training:", round(len(X_train) / len(df) * 100, 2), "%")
print("Testing:", round(len(X_test) / len(df) * 100, 2), "%")
print("\nTRAINING TARGET DISTRIBUTION")
print(y_train.value_counts())
print(y_train.value_counts(normalize=True) * 100)
print("\nTESTING TARGET DISTRIBUTION")
print(y_test.value_counts())
print(y_test.value_counts(normalize=True) * 100)
print("\nDATA LEAKAGE CHECK")
train_groups = set(groups[train_indices])
test_groups = set(groups[test_indices])
common_groups = train_groups.intersection(test_groups)
print("Common Feature Groups:", len(common_groups))
train_data = X_train.copy()
train_data["Diabetes"] = y_train
test_data = X_test.copy()
test_data["Diabetes"] = y_test
print("\nSAVING PROCESSED DATASETS")
train_path = processed_folder / "train.csv"
test_path = processed_folder / "test.csv"
train_data.to_csv(train_path, index=False)
test_data.to_csv(test_path, index=False)
print("Training Dataset Saved:", train_path)
print("Testing Dataset Saved:", test_path)
print("\nPREPROCESSING COMPLETED SUCCESSFULLY")