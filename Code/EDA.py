import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import zipfile
from pathlib import Path
project_folder = Path(__file__).resolve().parent.parent
dataset_path = project_folder / "Dataset" / "Original_Dataset.zip"
graph_folder = project_folder / "Results" / "EDA"
graph_folder.mkdir(parents=True, exist_ok=True)
with zipfile.ZipFile(dataset_path, "r") as zip_file:
    csv_file = [name for name in zip_file.namelist() if name.endswith(".csv")][0]
    with zip_file.open(csv_file) as file:
        df = pd.read_csv(file)
print("\nORIGINAL DATASET INFORMATION")
print("Dataset Shape:", df.shape)
print("\nFirst Five Rows:")
print(df.head())
print("\nColumns:")
print(df.columns.tolist())
print("\nData Types:")
print(df.dtypes)
print("\nMissing Values:")
print(df.isnull().sum())
print("\nTotal Missing Values:", df.isnull().sum().sum())
print("\nDuplicate Rows:", df.duplicated().sum())
print("\nOriginal Target Distribution:")
print(df["Diabetes_012"].value_counts().sort_index())
print("\nOriginal Target Percentages:")
print(df["Diabetes_012"].value_counts(normalize=True).sort_index() * 100)
print("\nOriginal Statistical Summary:")
print(df.describe())
df = df[df["Diabetes_012"].isin([0, 2])].copy()
df["Diabetes"] = df["Diabetes_012"].map({0: 0, 2: 1})
df = df.drop(columns=["Diabetes_012"])
print("\nPREPARED BINARY DATASET")
print("Dataset Shape:", df.shape)
print("\nTarget Distribution:")
print(df["Diabetes"].value_counts().sort_index())
print("\nTarget Percentages:")
print(df["Diabetes"].value_counts(normalize=True).sort_index() * 100)
print("\nMissing Values:", df.isnull().sum().sum())
print("Duplicate Rows:", df.duplicated().sum())
print("\nPrepared Dataset Preview:")
print(df.head())
target_labels = {
    0: "No Diabetes",
    1: "Diabetes"
}
df["Diabetes_Label"] = df["Diabetes"].map(target_labels)
def save_and_show(filename):
    plt.tight_layout()
    plt.savefig(graph_folder / filename, dpi=300, bbox_inches="tight")
    plt.show()
    plt.close()
def plot_stacked_comparison(feature, filename, title, xlabel):
    comparison = pd.crosstab(
        df[feature],
        df["Diabetes"],
        normalize="index"
    ) * 100
    comparison = comparison.rename(columns=target_labels)
    ax = comparison.plot(
        kind="bar",
        stacked=True,
        figsize=(9, 5)
    )
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Percentage (%)")
    ax.legend(title="Diabetes Status")
    plt.xticks(rotation=0)
    save_and_show(filename)
plt.figure(figsize=(7, 5))
sns.countplot(data=df, x="Diabetes", hue="Diabetes")
plt.title("Diabetes Class Distribution")
plt.xlabel("Diabetes Status")
plt.ylabel("Number of Records")
plt.xticks([0, 1], ["No Diabetes", "Diabetes"])
save_and_show("01_diabetes_distribution.png")
plt.figure(figsize=(8, 5))
sns.histplot(data=df, x="BMI", bins=30, kde=True)
plt.title("BMI Distribution")
plt.xlabel("BMI")
plt.ylabel("Frequency")
save_and_show("02_bmi_distribution.png")
plt.figure(figsize=(8, 5))
sns.boxplot(data=df, x="Diabetes_Label", y="BMI")
plt.title("BMI Distribution by Diabetes Status")
plt.xlabel("Diabetes Status")
plt.ylabel("BMI")
save_and_show("03_bmi_boxplot.png")
plt.figure(figsize=(8, 5))
sns.countplot(data=df, x="Age")
plt.title("Age Distribution")
plt.xlabel("Age Category")
plt.ylabel("Number of Records")
save_and_show("04_age_distribution.png")
plot_stacked_comparison(
    "Age",
    "05_age_vs_diabetes.png",
    "Diabetes Percentage Across Age Categories",
    "Age Category"
)
plot_stacked_comparison(
    "GenHlth",
    "06_general_health_vs_diabetes.png",
    "General Health vs Diabetes Status",
    "General Health"
)
plt.figure(figsize=(7, 5))
sns.countplot(data=df, x="PhysActivity", hue="PhysActivity")
plt.title("Physical Activity Distribution")
plt.xlabel("Physical Activity")
plt.ylabel("Number of Records")
plt.xticks([0, 1], ["No", "Yes"])
save_and_show("07_physical_activity_distribution.png")
plot_stacked_comparison(
    "PhysActivity",
    "08_physical_activity_vs_diabetes.png",
    "Physical Activity vs Diabetes Status",
    "Physical Activity (0 = No, 1 = Yes)"
)
plt.figure(figsize=(7, 5))
sns.countplot(data=df, x="HighBP", hue="HighBP")
plt.title("High Blood Pressure Distribution")
plt.xlabel("High Blood Pressure")
plt.ylabel("Number of Records")
plt.xticks([0, 1], ["No", "Yes"])
save_and_show("09_highbp_distribution.png")
plot_stacked_comparison(
    "HighBP",
    "10_highbp_vs_diabetes.png",
    "High Blood Pressure vs Diabetes Status",
    "High Blood Pressure"
)
plt.figure(figsize=(7, 5))
sns.countplot(data=df, x="HighChol", hue="HighChol")
plt.title("High Cholesterol Distribution")
plt.xlabel("High Cholesterol")
plt.ylabel("Number of Records")
plt.xticks([0, 1], ["No", "Yes"])
save_and_show("11_highchol_distribution.png")
plot_stacked_comparison(
    "HighChol",
    "12_highchol_vs_diabetes.png",
    "High Cholesterol vs Diabetes Status",
    "High Cholesterol"
)
plt.figure(figsize=(16, 12))
correlation_matrix = df.drop(columns=["Diabetes_Label"]).corr()
sns.heatmap(
    correlation_matrix,
    cmap="coolwarm",
    annot=False,
    linewidths=0.3
)
plt.title("Feature Correlation Heatmap")
save_and_show("13_correlation_heatmap.png")
plot_stacked_comparison(
    "Smoker",
    "14_smoker_vs_diabetes.png",
    "Smoking vs Diabetes Status",
    "Smoking (0 = No, 1 = Yes)"
)
plot_stacked_comparison(
    "HeartDiseaseorAttack",
    "15_heart_disease_vs_diabetes.png",
    "Heart Disease or Attack vs Diabetes Status",
    "Heart Disease or Attack"
)
plot_stacked_comparison(
    "DiffWalk",
    "16_difficulty_walking_vs_diabetes.png",
    "Difficulty Walking vs Diabetes Status",
    "Difficulty Walking"
)
print("\nOUTLIER ANALYSIS USING IQR")
for column in ["BMI", "MentHlth", "PhysHlth"]:
    Q1 = df[column].quantile(0.25)
    Q3 = df[column].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    outliers = df[
        (df[column] < lower_bound) |
        (df[column] > upper_bound)
    ]
    print(f"\n{column}")
    print("Q1:", Q1)
    print("Q3:", Q3)
    print("IQR:", IQR)
    print("Lower Bound:", lower_bound)
    print("Upper Bound:", upper_bound)
    print("Outliers:", len(outliers))
print("\nDUPLICATE ANALYSIS")
print("Exact Duplicate Rows:", df.duplicated().sum())
feature_columns = df.drop(
    columns=["Diabetes", "Diabetes_Label"]
).columns.tolist()
feature_duplicates = df.duplicated(
    subset=feature_columns
).sum()
print("Duplicate Feature Rows:", feature_duplicates)
print("\nVALID VALUE AND RANGE CHECKS")
print("BMI <= 0:", (df["BMI"] <= 0).sum())
print("BMI > 100:", (df["BMI"] > 100).sum())
print("Age Outside 1-13:", (~df["Age"].between(1, 13)).sum())
print("MentHlth Outside 0-30:", (~df["MentHlth"].between(0, 30)).sum())
print("PhysHlth Outside 0-30:", (~df["PhysHlth"].between(0, 30)).sum())
print("Invalid Target Values:", (~df["Diabetes"].isin([0, 1])).sum())
print("\nCONFLICTING TARGET LABEL ANALYSIS")
feature_groups = df.groupby(
    feature_columns,
    dropna=False
)["Diabetes"].nunique()
conflicting_groups = feature_groups[feature_groups > 1]
group_sizes = df.groupby(
    feature_columns,
    dropna=False
).size()
conflicting_rows = group_sizes.loc[
    conflicting_groups.index
].sum() if not conflicting_groups.empty else 0
print("Conflicting Feature Groups:", len(conflicting_groups))
print("Rows in Conflicting Groups:", conflicting_rows)
conflicting_records = df[
    df.groupby(feature_columns)["Diabetes"].transform("nunique") > 1
].copy()
conflicting_records = conflicting_records.sort_values(
    feature_columns
)
conflicting_file = graph_folder / "conflicting_label_records.csv"
conflicting_records.to_csv(conflicting_file, index=False)
print("\nSample Conflicting Records:")
print(conflicting_records.head(10))
print("\nConflicting records saved at:", conflicting_file)
print("\nADDITIONAL FEATURE ANALYSIS")
for column in [
    "Smoker",
    "HeartDiseaseorAttack",
    "DiffWalk",
    "HighBP",
    "HighChol",
    "PhysActivity"
]:
    print(f"\n{column} vs Diabetes")
    print(
        pd.crosstab(
            df[column],
            df["Diabetes"],
            margins=True
        )
    )
print("\nEDA COMPLETED SUCCESSFULLY")
print("Graphs saved at:", graph_folder)