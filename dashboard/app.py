import streamlit as st
import pandas as pd
import joblib
import shap
import matplotlib.pyplot as plt
from pathlib import Path
project_folder = Path(__file__).resolve().parents[1]
model_path = project_folder / "Models" / "xgboost_threshold_selected.pkl"
THRESHOLD = 0.45
st.set_page_config(
    page_title="Diabetes AI | Prediction System",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded"
)
@st.cache_resource
def load_model():
    return joblib.load(model_path)
model = load_model()
age_options = {
    1: "18–24 years",
    2: "25–29 years",
    3: "30–34 years",
    4: "35–39 years",
    5: "40–44 years",
    6: "45–49 years",
    7: "50–54 years",
    8: "55–59 years",
    9: "60–64 years",
    10: "65–69 years",
    11: "70–74 years",
    12: "75–79 years",
    13: "80 years or older"
}
education_options = {
    1: "Never attended school / Kindergarten only",
    2: "Grades 1–8",
    3: "Grades 9–11",
    4: "Grade 12 / GED",
    5: "College 1–3 years",
    6: "College 4 or more years"
}
income_options = {
    1: "Less than $10,000",
    2: "$10,000–$14,999",
    3: "$15,000–$19,999",
    4: "$20,000–$24,999",
    5: "$25,000–$34,999",
    6: "$35,000–$49,999",
    7: "$50,000–$74,999",
    8: "$75,000 or more"
}
health_options = {
    1: "Excellent",
    2: "Very Good",
    3: "Good",
    4: "Fair",
    5: "Poor"
}
binary_features = {
    "HighBP": "High blood pressure",
    "HighChol": "High cholesterol",
    "CholCheck": "Cholesterol check in last 5 years",
    "Smoker": "Smoked at least 100 cigarettes",
    "Stroke": "History of stroke",
    "HeartDiseaseorAttack": "Heart disease or heart attack",
    "PhysActivity": "Physical activity",
    "Fruits": "Consumes fruit at least once daily",
    "Veggies": "Consumes vegetables at least once daily",
    "HvyAlcoholConsump": "Heavy alcohol consumption",
    "AnyHealthcare": "Has healthcare coverage",
    "NoDocbcCost": "Could not see doctor due to cost",
    "DiffWalk": "Difficulty walking or climbing stairs"
}
feature_names = {
    "HighBP": "High blood pressure",
    "HighChol": "High cholesterol",
    "CholCheck": "Cholesterol check",
    "BMI": "Body Mass Index",
    "Smoker": "Smoking history",
    "Stroke": "History of stroke",
    "HeartDiseaseorAttack": "Heart disease or heart attack",
    "PhysActivity": "Physical activity",
    "Fruits": "Daily fruit consumption",
    "Veggies": "Daily vegetable consumption",
    "HvyAlcoholConsump": "Heavy alcohol consumption",
    "AnyHealthcare": "Healthcare coverage",
    "NoDocbcCost": "Unable to see doctor due to cost",
    "GenHlth": "General health",
    "MentHlth": "Poor mental health days",
    "PhysHlth": "Poor physical health days",
    "DiffWalk": "Difficulty walking",
    "Sex": "Sex",
    "Age": "Age group",
    "Education": "Education level",
    "Income": "Annual household income"
}
st.markdown("""
<style>
.stApp {
    background-color: #F4F7FA;
}
.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1250px;
}
.hero {
    background: linear-gradient(120deg, #102A43, #176B70);
    padding: 35px;
    border-radius: 18px;
    color: white;
    margin-bottom: 25px;
}
.hero h1 {
    color: white;
    font-size: 34px;
    margin-bottom: 8px;
}
.hero p {
    color: #D9EEEE;
    font-size: 16px;
}
div[data-testid="stMetric"] {
    background: white;
    border: 1px solid #E1E8EF;
    padding: 18px;
    border-radius: 12px;
}
div.stButton > button {
    background: #176B70;
    color: white;
    border-radius: 9px;
    border: none;
    min-height: 48px;
    font-weight: 600;
}
div.stButton > button:hover {
    background: #12565A;
    color: white;
}
[data-testid="stSidebar"] {
    background-color: #EAF1F5;
}
</style>
""", unsafe_allow_html=True)
with st.sidebar:
    st.title("🩺 Diabetes AI")
    st.caption("Explainable prediction system")
    st.divider()
    st.markdown("### About this project")
    st.write(
        "An AI-powered system using XGBoost "
        "to estimate diabetes likelihood from "
        "health indicators."
    )
    st.divider()
    st.markdown("### Model Information")
    st.write("**Algorithm:** XGBoost")
    st.write("**Oversampling:** RandomOverSampler")
    st.write("**Selected threshold:** 0.45")
    st.write("**Input features:** 21")
    st.divider()
    st.caption("Educational and research use only.")
st.markdown("""
<div class="hero">
    <h1>Diabetes Prediction System</h1>
    <p>
        Understand health indicators through machine learning
        and explainable artificial intelligence.
    </p>
</div>
""", unsafe_allow_html=True)
st.warning(
    "This application is designed for educational and research "
    "purposes. It is not a medical diagnosis or a substitute "
    "for professional medical advice."
)
st.header("Patient Information")
st.write(
    "Enter the information below to generate a model prediction."
)
with st.form("diabetes_form"):
    st.subheader("1. Personal Information")
    col1, col2 = st.columns(2)
    with col1:
        sex = st.selectbox(
            "Sex",
            [0, 1],
            format_func=lambda x: "Female" if x == 0 else "Male"
        )
        age = st.selectbox(
            "Age Group",
            list(age_options.keys()),
            format_func=lambda x: f"{age_options[x]} ({x})"
        )
        education = st.selectbox(
            "Education Level",
            list(education_options.keys()),
            format_func=lambda x: education_options[x]
        )
        income = st.selectbox(
            "Annual Household Income",
            list(income_options.keys()),
            format_func=lambda x: income_options[x]
        )
        st.caption(
            "Income categories are based on the original US BRFSS "
            "dataset and represent annual household income in USD."
        )
    with col2:
        bmi = st.number_input(
            "Body Mass Index (BMI)",
            min_value=12,
            max_value=98,
            value=25
        )
        genhlth = st.selectbox(
            "General Health",
            list(health_options.keys()),
            format_func=lambda x: health_options[x]
        )
        menthlth = st.slider(
            "Days of Poor Mental Health in Last 30 Days",
            0, 30, 0
        )
        physhlth = st.slider(
            "Days of Poor Physical Health in Last 30 Days",
            0, 30, 0
        )
    st.divider()
    st.subheader("2. Medical History")
    medical_labels = list(binary_features.keys())
    medical_values = {}
    left, right = st.columns(2)
    for index, feature in enumerate(medical_labels):
        with (left if index % 2 == 0 else right):
            medical_values[feature] = st.selectbox(
                binary_features[feature],
                [0, 1],
                format_func=lambda x: "No" if x == 0 else "Yes",
                key=feature
            )
    st.divider()
    submitted = st.form_submit_button(
        "Generate Diabetes Prediction",
        use_container_width=True
    )
if submitted:
    input_data = pd.DataFrame([{
        "HighBP": medical_values["HighBP"],
        "HighChol": medical_values["HighChol"],
        "CholCheck": medical_values["CholCheck"],
        "BMI": bmi,
        "Smoker": medical_values["Smoker"],
        "Stroke": medical_values["Stroke"],
        "HeartDiseaseorAttack": medical_values["HeartDiseaseorAttack"],
        "PhysActivity": medical_values["PhysActivity"],
        "Fruits": medical_values["Fruits"],
        "Veggies": medical_values["Veggies"],
        "HvyAlcoholConsump": medical_values["HvyAlcoholConsump"],
        "AnyHealthcare": medical_values["AnyHealthcare"],
        "NoDocbcCost": medical_values["NoDocbcCost"],
        "GenHlth": genhlth,
        "MentHlth": menthlth,
        "PhysHlth": physhlth,
        "DiffWalk": medical_values["DiffWalk"],
        "Sex": sex,
        "Age": age,
        "Education": education,
        "Income": income
    }])
    input_data = input_data[[
        "HighBP",
        "HighChol",
        "CholCheck",
        "BMI",
        "Smoker",
        "Stroke",
        "HeartDiseaseorAttack",
        "PhysActivity",
        "Fruits",
        "Veggies",
        "HvyAlcoholConsump",
        "AnyHealthcare",
        "NoDocbcCost",
        "GenHlth",
        "MentHlth",
        "PhysHlth",
        "DiffWalk",
        "Sex",
        "Age",
        "Education",
        "Income"
    ]]
    probability = model.predict_proba(input_data)[0][1]
    prediction = int(probability >= THRESHOLD)
    st.divider()
    st.header("3. Prediction Results")
    result_col1, result_col2 = st.columns(2)
    with result_col1:
        st.metric(
            "Estimated Diabetes Probability",
            f"{probability * 100:.2f}%"
        )
    with result_col2:
        st.metric(
            "Selected Classification Threshold",
            f"{THRESHOLD * 100:.0f}%"
        )
    st.progress(float(probability))
    if prediction == 1:
        st.error(
            "DIABETES CLASS — The model classified this "
            "input into the diabetes category."
        )
    else:
        st.success(
            "NO DIABETES CLASS — The model classified this "
            "input into the no-diabetes category."
        )
    st.caption(
        "The displayed probability is the model's estimate, "
        "not a clinically calibrated risk or medical diagnosis."
    )
    st.divider()
    st.header("4. Explainable AI - Why This Prediction?")
    st.write(
        "SHAP explains how each input feature contributed "
        "to this individual model output."
    )
    with st.spinner("Generating SHAP explanation..."):
        classifier = model.named_steps["classifier"]
        explainer = shap.TreeExplainer(classifier)
        shap_values = explainer(input_data)
        raw_values = shap_values.values[0]
        base_value = shap_values.base_values[0]
        display_labels = []
        for feature in input_data.columns:
            value = input_data.iloc[0][feature]
            if feature == "Sex":
                description = "Male" if value == 1 else "Female"
            elif feature == "Age":
                description = age_options[int(value)]
            elif feature == "Education":
                description = education_options[int(value)]
            elif feature == "Income":
                description = income_options[int(value)]
            elif feature == "GenHlth":
                description = health_options[int(value)]
            elif feature in binary_features:
                description = "Yes" if value == 1 else "No"
            elif feature == "BMI":
                description = str(value)
            elif feature in ["MentHlth", "PhysHlth"]:
                description = f"{int(value)} days"
            else:
                description = str(value)
            display_labels.append(
                f"{feature_names[feature]} ({description})"
            )
        explanation = shap.Explanation(
            values=raw_values,
            base_values=base_value,
            data=None,
            feature_names=display_labels
        )
    tab1, tab2 = st.tabs([
        "Individual SHAP Explanation",
        "Feature Contributions"
    ])
    with tab1:
        st.subheader("Individual SHAP Waterfall Plot")
        shap.plots.waterfall(
            explanation,
            max_display=21,
            show=False
        )
        fig = plt.gcf()
        fig.set_size_inches(14, 10)
        fig.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)
        st.info(
            "Pink bars push the raw model output towards the "
            "diabetes class. Blue bars push it away."
        )
    with tab2:
        contributions = pd.DataFrame({
            "Feature": display_labels,
            "SHAP Value": raw_values
        })
        contributions["Direction"] = contributions[
            "SHAP Value"
        ].apply(
            lambda x: "Towards Diabetes"
            if x > 0 else "Away from Diabetes"
        )
        contributions = contributions.sort_values(
            by="SHAP Value",
            key=abs,
            ascending=False
        )
        st.subheader("Most Influential Features")
        st.dataframe(
            contributions,
            use_container_width=True,
            hide_index=True
        )
        positive_features = contributions[
            contributions["SHAP Value"] > 0
        ].head(5)
        negative_features = contributions[
            contributions["SHAP Value"] < 0
        ].head(5)
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("#### Towards Diabetes")
            if len(positive_features) > 0:
                for _, row in positive_features.iterrows():
                    st.write(
                        f"**{row['Feature']}**: "
                        f"+{row['SHAP Value']:.3f}"
                    )
            else:
                st.write("No positive contributions.")
        with col2:
            st.markdown("#### Away from Diabetes")
            if len(negative_features) > 0:
                for _, row in negative_features.iterrows():
                    st.write(
                        f"**{row['Feature']}**: "
                        f"{row['SHAP Value']:.3f}"
                    )
            else:
                st.write("No negative contributions.")


st.divider()
st.caption(
    "Explainable AI-Based Diabetes Prediction System | "
    "University Project | Educational and Research Use Only"
)