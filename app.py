import streamlit as st
import pandas as pd
import joblib
import numpy as np
import os

# --- Configuration ---
st.set_page_config(page_title="Health Prediction Dashboard", layout="wide")

# --- Apply Light Background, Centered Title, and Centered Clickable Row Styling ---
st.markdown(
    """
    <style>
    .stApp {
        background-color: #f0f2f6; /* Light grey background */
    }
     /* Centered Title Styling */
    .centered-title {
        text-align: center;
        font-size: 2.5em; /* Larger font size */
        font-weight: bold;
        margin-bottom: 20px; /* Add space below title */
    }
    /* Style for the clickable row container */
    .clickable-row-container {
        display: flex;
        justify-content: center; /* Center horizontally */
        margin: 15px 0; /* Vertical spacing */
    }
    /* Style for the clickable text itself */
    .clickable-row {
        cursor: pointer;
        padding: 1em 2em; /* Padding around text */
        border: 1px solid #ccc; /* Optional border */
        border-radius: 10px;
        background-color: white; /* White background for the row */
        font-size: 1.3em;
        font-weight: bold;
        text-align: center;
        width: 70%; /* Adjust width */
        max-width: 500px;
        box-shadow: 2px 2px 5px rgba(0,0,0,0.1); /* Optional shadow */
        transition: background-color 0.2s ease; /* Smooth hover effect */
    }
    /* Hover effect */
    .clickable-row:hover {
        background-color: #e6e6e6; /* Slightly darker on hover */
    }
    </style>
    """,
    unsafe_allow_html=True
)

# --- 1. Artifact Loading ---
@st.cache_resource
def load_all_artifacts():
    """Loads all models, features, and preprocessing tools."""
    artifacts = {}
    # --- HEART DISEASE ARTIFACTS ---
    try:
        artifacts['heart_model'] = joblib.load('best_heart_model.joblib')
        artifacts['heart_features'] = pd.read_json('feature_names.json', typ='series').tolist()
    except Exception as e:
        st.error(f"Heart Model FAILED. Error: {e}")
        st.stop()

    # --- DIABETES ARTIFACTS ---
    try:
        artifacts['diabetes_model'] = joblib.load('best_diabetes_model.joblib')
        artifacts['diabetes_features'] = pd.read_json('diabetes_feature_names.json', typ='series').tolist()
        artifacts['diabetes_scaler'] = joblib.load('diabetes_scaler.joblib')
        artifacts['diabetes_medians'] = joblib.load('diabetes_medians.joblib')
    except Exception as e:
        artifacts['diabetes_model'] = None # Mark as unavailable
        
    return artifacts

artifacts = load_all_artifacts()

# --- 2. Dynamic Prediction Function ---
def make_prediction(model_key, input_data_dict):
    """Feeds data to the selected model and returns prediction/probability."""
    model = artifacts.get(f'{model_key}_model')
    features = artifacts.get(f'{model_key}_features')
    
    if not model or not features:
        st.error(f"Cannot make prediction: Model/features for '{model_key}' not loaded.")
        return None, None
        
    input_df = pd.DataFrame([input_data_dict], columns=features)
    
    # Preprocessing specific to Diabetes model
    if model_key == 'diabetes' and artifacts.get('diabetes_model') is not None:
        medians = artifacts['diabetes_medians']; scaler = artifacts['diabetes_scaler']
        cols_to_impute = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
        for col in cols_to_impute:
             if col in input_df.columns and input_df[col].iloc[0] == 0: input_df[col] = medians[col]
        try:
            input_scaled = scaler.transform(input_df)
            prediction = model.predict(input_scaled)[0]; probabilities = model.predict_proba(input_scaled)[0]
        except Exception as e: st.error(f"Error during prediction: {e}"); return None, None
    else: # Heart Disease model
        try:
            prediction = model.predict(input_df)[0]; probabilities = model.predict_proba(input_df)[0]
        except Exception as e: st.error(f"Error during prediction: {e}"); return None, None
            
    return prediction, probabilities[1] # Return prediction and prob of disease (class 1)


# --- 3. Main Dashboard Layout (Using Clickable Rows) ---

# Centered Title
st.markdown("<h1 class='centered-title'>🏥 Health Prediction Dashboard</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align: center;'>Select a prediction model below.</p>", unsafe_allow_html=True)

# Use session state
if 'selected_model' not in st.session_state:
    st.session_state['selected_model'] = None

# --- Clickable Rows for Model Selection ---
# We use st.columns and markdown to create clickable areas

# Row 1: Heart Disease
cols_heart = st.columns([1, 6, 1]) # Use columns for centering the clickable area
with cols_heart[1]: # Use the middle column
    st.markdown('<div class="clickable-row-container">', unsafe_allow_html=True)
    if st.button("🫀 Predict Heart Disease", key="heart_select_button", use_container_width=True): # Use button styled as row
         st.session_state['selected_model'] = 'Heart Disease'
         st.rerun()
    st.markdown('</div>', unsafe_allow_html=True)

# Row 2: Diabetes
cols_diabetes = st.columns([1, 6, 1]) # Use columns for centering the clickable area
with cols_diabetes[1]: # Use the middle column
    diabetes_disabled = artifacts.get('diabetes_model') is None
    st.markdown('<div class="clickable-row-container">', unsafe_allow_html=True)
    if st.button("🩸 Predict Diabetes", key="diabetes_select_button", disabled=diabetes_disabled, use_container_width=True): # Use button styled as row
         st.session_state['selected_model'] = 'Diabetes'
         st.rerun()
    st.markdown('</div>', unsafe_allow_html=True)
    if diabetes_disabled:
         st.warning("Diabetes model artifacts failed to load. Diabetes prediction is unavailable.")


# --- 4. Conditional Input Forms ---
# Only show the form corresponding to the selected row

if st.session_state['selected_model'] == 'Heart Disease':
    # --- 4A. HEART DISEASE INTERFACE ---
    st.header("Heart Disease Risk Assessment")
    st.markdown("Enter 13 metrics for the **Random Forest Classifier** (Accuracy: **88.52%**).")
    
    with st.form("heart_form_main"):
        col1, col2, col3 = st.columns(3)
        input_data_heart = {}
        # ... (Heart disease form input fields - same as before) ...
        with col1:
            input_data_heart['age'] = st.number_input('Age (years)', 20, 100, 58, key='h_age_main')
            # ... rest of col1 inputs ...
            input_data_heart['sex'] = st.selectbox('Sex (1=Male, 0=Female)', options=[1, 0], key='h_sex_main')
            input_data_heart['cp'] = st.selectbox('Chest Pain Type (0-3)', options=[0, 1, 2, 3], key='h_cp_main')
            input_data_heart['trestbps'] = st.number_input('Resting BP (mm Hg)', 90, 200, 130, key='h_bp_main')
            input_data_heart['chol'] = st.number_input('Cholesterol (mg/dL)', 100, 600, 250, key='h_chol_main')
        with col2:
            input_data_heart['fbs'] = st.selectbox('Fasting Sugar > 120?', options=[0, 1], key='h_fbs_main')
            # ... rest of col2 inputs ...
            input_data_heart['restecg'] = st.selectbox('Resting ECG Result (0, 1, 2)', options=[0, 1, 2], key='h_ecg_main')
            input_data_heart['thalach'] = st.number_input('Max HR Achieved (bpm)', 70, 202, 160, key='h_hr_main')
            input_data_heart['exang'] = st.selectbox('Exercise Angina? (1=Yes, 0=No)', options=[0, 1], key='h_exang_main')
            input_data_heart['oldpeak'] = st.number_input('Oldpeak (ST Depression)', 0.0, 7.0, 1.0, step=0.1, key='h_oldpeak_main')
        with col3:
            input_data_heart['slope'] = st.selectbox('Slope of Peak ST (0, 1, 2)', options=[0, 1, 2], key='h_slope_main')
            # ... rest of col3 inputs ...
            input_data_heart['ca'] = st.selectbox('Number of Major Vessels (0-3)', options=[0, 1, 2, 3], key='h_ca_main')
            input_data_heart['thal'] = st.selectbox('Thallium Test (1, 2, 3)', options=[1, 2, 3], key='h_thal_main')

        submitted_heart = st.form_submit_button("Run Heart Disease Prediction")

    # Display results
    if submitted_heart:
        prediction, prob_disease = make_prediction('heart', input_data_heart)
        if prediction is not None:
            st.subheader("Prediction Result:")
            # ... (Result display code as before) ...
            col1_res, col2_res = st.columns(2)
            with col1_res:
                if prediction == 1: st.error("⚠️ **POSSIBLE HEART DISEASE**")
                else: st.success("✅ **NO HEART DISEASE INDICATION**")
            with col2_res:
                st.metric(label="Risk Probability (Heart Disease)", value=f"{prob_disease*100:.2f}%")
                st.progress(prob_disease)


elif st.session_state['selected_model'] == 'Diabetes':
    # --- 4B. DIABETES INTERFACE ---
    st.header("Diabetes Risk Assessment (Pima Indians)")
    
    if artifacts.get('diabetes_model') is None:
        st.error("Diabetes model artifacts could not be loaded.")
    else:
        st.markdown("Enter 8 Pima metrics for the Diabetes prediction model.")
        
        with st.form("diabetes_form_main"):
            col1, col2 = st.columns(2)
            input_data_diabetes = {}
            # ... (Diabetes form input fields - same as before) ...
            with col1:
                 input_data_diabetes['Pregnancies'] = st.number_input('Pregnancies', 0, 17, 1, key='d_preg_main')
                 # ... rest of col1 inputs ...
                 input_data_diabetes['Glucose'] = st.number_input('Glucose (mg/dL) (0=Missing)', 0, 200, 120, key='d_glucose_main')
                 input_data_diabetes['BloodPressure'] = st.number_input('Blood Pressure (mm Hg) (0=Missing)', 0, 122, 70, key='d_bp_main')
                 input_data_diabetes['SkinThickness'] = st.number_input('Skin Thickness (mm) (0=Missing)', 0, 99, 20, key='d_skin_main')

            with col2:
                 input_data_diabetes['Insulin'] = st.number_input('Insulin (mu U/ml) (0=Missing)', 0, 846, 79, key='d_insulin_main')
                 # ... rest of col2 inputs ...
                 input_data_diabetes['BMI'] = st.number_input('BMI (0=Missing)', 0.0, 67.1, 32.0, step=0.1, key='d_bmi_main')
                 input_data_diabetes['DiabetesPedigreeFunction'] = st.number_input('Diabetes Pedigree Func', 0.0, 2.42, 0.47, step=0.01, key='d_dpf_main')
                 input_data_diabetes['Age'] = st.number_input('Age (years)', 21, 81, 30, key='d_age_main')

            submitted_diabetes = st.form_submit_button("Run Diabetes Prediction")

        # Display results
        if submitted_diabetes:
            prediction, prob_disease = make_prediction('diabetes', input_data_diabetes)
            if prediction is not None:
                st.subheader("Prediction Result:")
                # ... (Result display code as before) ...
                col1_res, col2_res = st.columns(2)
                with col1_res:
                    if prediction == 1: st.error("⚠️ **POSSIBLE DIABETES**")
                    else: st.success("✅ **NO DIABETES INDICATION**")
                with col2_res:
                    st.metric(label="Risk Probability (Diabetes)", value=f"{prob_disease*100:.2f}%")
                    st.progress(prob_disease)

# --- 5. Optional Footer ---
st.write(" ") # Add space before expander
with st.expander("ℹ️ About the Models", expanded=False):
     st.markdown("""
        * **Heart Disease Model:** Random Forest (Accuracy: ~88.5%).
        * **Diabetes Model:** Model trained on Pima Indians dataset.
        * **Disclaimer:** Educational tool only. Not medical advice.
    """)