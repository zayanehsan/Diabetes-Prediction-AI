# Explainable AI-Based Diabetes Prediction System

An Explainable Artificial Intelligence (XAI) project that predicts diabetes using health and lifestyle indicators. The system compares multiple machine learning models, addresses class imbalance, and uses SHAP to explain the factors influencing individual predictions. A Streamlit dashboard provides an interactive interface for generating predictions and viewing explanations.

## Project Overview

Diabetes is a major health concern, and identifying individuals who may be at risk can help support awareness and early medical consultation.

This project uses machine learning to classify individuals into two categories:

- **0:** No diabetes
- **1:** Diabetes

The system also provides explanations of model predictions using SHAP, helping users understand which input features influenced a prediction.

**Important:** This project is an educational machine learning system, not a medical diagnostic tool. Predictions should not replace professional medical advice or clinical testing.

## Objectives

- Develop a machine learning system for diabetes prediction.
- Explore and preprocess a real-world health dataset.
- Compare multiple classification algorithms.
- Investigate the effect of class imbalance using Random Over-Sampling.
- Evaluate models using appropriate classification metrics.
- Select a decision threshold using validation data.
- Apply SHAP for global and individual prediction explanations.
- Develop an interactive Streamlit dashboard.

## Dataset

**Dataset:** CDC BRFSS 2015 Diabetes Health Indicators

**Source:** [Kaggle – Diabetes Health Indicators Dataset](https://www.kaggle.com/datasets/alexteboul/diabetes-health-indicators-dataset)

The dataset contains health-related information, including:

- High blood pressure
- High cholesterol
- BMI
- Smoking status
- Physical activity
- Fruit and vegetable consumption
- General health
- Mental and physical health
- Age
- Education
- Income
- Other health indicators

### Dataset Preprocessing

The original dataset contains 253,680 records and 22 columns.

The following preprocessing steps were performed:

1. The original target column, `Diabetes_012`, was converted into a binary classification target.
2. Records indicating prediabetes were excluded.
3. The target was mapped as:
   - `0` → No diabetes
   - `2` → Diabetes
4. Exact duplicate records were removed.
5. Records with identical features but conflicting target labels were retained and documented as a dataset limitation.
6. Missing values and feature ranges were examined.
7. Outliers were investigated using the Interquartile Range (IQR) method. Potential outliers were not automatically removed because they may represent valid observations.
8. Identical feature groups were kept together during the train-test split to prevent feature-group overlap between the training and test sets.

### Final Dataset

After excluding prediabetes records and removing exact duplicate rows:

| Description | Records |
|---|---:|
| Total records | 225,152 |
| No diabetes | 190,055 |
| Diabetes | 35,097 |
| Input features | 21 |
| Target column | 1 |

### Train-Test Split

The processed dataset was divided into:

- **Training data:** 70%
- **Testing data:** 30%

A group-aware stratified splitting approach was used to maintain class proportions while preventing identical feature groups from appearing in both training and testing sets.

## Machine Learning Models

Three classification algorithms were implemented and evaluated:

1. Logistic Regression
2. Random Forest
3. XGBoost

Each algorithm was evaluated in two configurations:

- Baseline model
- Model with Random Over-Sampling (ROS)

This resulted in six model experiments.

### Handling Class Imbalance

The dataset contains significantly more non-diabetic records than diabetic records.

Random Over-Sampling was used to increase the representation of the minority class in the training data.

The sampling strategy was set to `0.5`, meaning that the minority class was increased to 50% of the majority class size.

Oversampling was applied only to the training data through an imbalanced-learn pipeline. The test data remained unchanged.

## Model Evaluation

The models were evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- Confusion Matrix

### Comparison of Six Model Experiments

| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 84.91% | 55.08% | 17.42% | 26.47% | 80.89% |
| Logistic Regression + ROS | 80.69% | 40.82% | 53.11% | 46.16% | 80.93% |
| Random Forest | 84.75% | 52.96% | 19.09% | 28.06% | 79.11% |
| Random Forest + ROS | 83.72% | 46.51% | 29.39% | 36.01% | 79.05% |
| XGBoost | 85.25% | 58.24% | 19.10% | 28.77% | 81.84% |
| XGBoost + ROS | 80.71% | 41.34% | 56.60% | 47.78% | 81.80% |

### Observations

- Baseline models achieved higher accuracy but had relatively low recall for the diabetes class.
- Random Over-Sampling improved recall across all three algorithms.
- XGBoost with Random Over-Sampling achieved the highest F1-score among the six experiments.
- The results demonstrate the trade-off between identifying more positive cases and maintaining precision.

## Decision Threshold Optimization

The default classification threshold of 0.50 was further investigated.

A separate validation set was created from the original training data. Different thresholds were evaluated using validation data, and the threshold with the highest validation F1-score was selected.

**Selected threshold: 0.45**

The final threshold-selected XGBoost model was evaluated on the original untouched test set.

### Final Model Results

| Metric | Result |
|---|---:|
| Accuracy | 78.50% |
| Precision | 38.50% |
| Recall | 63.52% |
| F1-score | 47.94% |
| ROC-AUC | 81.75% |

The threshold of 0.45 was selected because it achieved the highest F1-score on the validation set.

The final threshold-selected model is a separate experiment from the six-model comparison. It was trained using the training portion of the original training data after creating a validation split.

## Explainable AI Using SHAP

SHAP (SHapley Additive exPlanations) was used to make the model's predictions more interpretable.

Two types of explanations were generated:

### 1. Global Explainability

SHAP summary and feature importance plots were generated to identify which features had the greatest influence on the model's predictions across the sampled observations.

Some of the influential features included:

- General Health
- High Blood Pressure
- BMI
- Age
- High Cholesterol
- Sex
- Income

These are model-learned associations and should not be interpreted as proof of causation.

### 2. Individual Prediction Explainability

SHAP waterfall plots were generated to explain individual predictions.

The waterfall plot shows how different feature values contribute positively or negatively to the model's output relative to its baseline output.

This helps users understand why the model produced a particular prediction.

**Note:** SHAP values in this project explain the XGBoost model's raw output, not direct percentage-point changes in predicted probability.

## Streamlit Dashboard

An interactive dashboard was developed using Streamlit.

The dashboard allows users to:

- Enter health and lifestyle information.
- Generate a diabetes prediction.
- View the model's predicted probability.
- View the classification result using the selected threshold.
- Explore individual prediction explanations through SHAP waterfall plots.
- Review feature contributions.

The dashboard is designed for educational and demonstration purposes.

## Project Structure

```text
Diabetes_AI_Project/
│
├── Code/
│   ├── EDA.py
│   ├── Preprocessing.py
│   │
│   ├── Model_Training/
│   │   ├── logistic_regression.py
│   │   ├── logistic_regression_oversampled.py
│   │   ├── random_forest.py
│   │   ├── random_forest_oversampled.py
│   │   ├── xgboost_model.py
│   │   └── xgboost_model_oversampled.py
│   │
│   ├── Model_Evaluation/
│   │   ├── compare_models.py
│   │   ├── threshold_analysis.py
│   │   └── final_threshold_selection.py
│   │
│   └── Explainability/
│       └── shap_analysis.py
│
├── Dataset/
│   └── Original_Dataset.zip
│
├── Processed_Data/
│   ├── train.csv
│   └── test.csv
│
├── Models/
│   ├── logistic_regression.pkl
│   ├── logistic_regression_oversampled.pkl
│   ├── random_forest.pkl
│   ├── random_forest_oversampled.pkl
│   ├── xgboost_model.pkl
│   ├── xgboost_oversampled.pkl
│   └── xgboost_threshold_selected.pkl
│
├── Results/
│   ├── EDA/
│   ├── Model_Results/
│   └── Explainability/
│
├── dashboard/
│   └── app.py
│
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/zayanehsan/Diabetes-Prediction-AI.git
```

### 2. Navigate to the Project Directory

```bash
cd Diabetes-Prediction-AI
```

### 3. Create a Virtual Environment

```bash
python -m venv .venv
```

### 4. Activate the Virtual Environment

**Windows:**

```bash
.venv\Scripts\activate
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the Streamlit Dashboard

```bash
streamlit run dashboard/app.py
```

The dashboard will open in your default web browser.

## Technologies Used

- **Python** – Main programming language
- **Pandas** – Data manipulation and preprocessing
- **NumPy** – Numerical operations
- **Scikit-learn** – Machine learning algorithms and evaluation
- **Imbalanced-learn** – Random Over-Sampling
- **XGBoost** – Gradient boosting classification
- **SHAP** – Model explainability
- **Matplotlib** – Data visualization
- **Seaborn** – Exploratory data analysis visualizations
- **Streamlit** – Interactive dashboard
- **Joblib** – Model serialization

## Limitations and Responsible AI

- The dataset is based on the CDC BRFSS 2015 survey and may not represent current health conditions or every population equally.
- The model identifies statistical patterns and does not establish medical causation.
- The dataset contains class imbalance and some conflicting labels among records with identical features.
- The model's predicted probability is not clinically calibrated.
- A lower decision threshold can increase recall but may also increase false-positive predictions.
- Personal health information should be handled securely and should not be shared without consent.
- The system must not be used as a replacement for professional diagnosis, medical testing, or treatment decisions.

## Future Improvements

- Evaluate the system on more recent and diverse datasets.
- Perform formal demographic fairness analysis.
- Investigate probability calibration.
- Explore additional machine learning and deep learning algorithms.
- Improve the dashboard with additional visualizations and user guidance.
- Validate model performance on an independent external dataset.

## Contributors

**Project:** Explainable AI-Based Diabetes Prediction System

**GitHub Repository:** [Diabetes Prediction AI](https://github.com/zayanehsan/Diabetes-Prediction-AI)

---

**Disclaimer:** This project is developed for academic and educational purposes only. It does not provide medical diagnoses or professional healthcare recommendations.