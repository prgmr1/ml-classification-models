import streamlit as st
import pandas as pd
import numpy as np
import os
import sys
import joblib
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay, accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, matthews_corrcoef
import matplotlib.pyplot as plt

st.set_page_config(page_title="Model Evaluation Workspace", layout="wide")
st.title("Advanced Machine Learning Evaluation Pipeline (Inference Only)")

# Directory where pre-trained .pkl model artifacts are stored
MODEL_DIR = "model"
if not os.path.exists(MODEL_DIR):
    os.makedirs(MODEL_DIR)

# Initialize Leaderboard Cache using Streamlit Session State
if 'leaderboard' not in st.session_state:
    st.session_state.leaderboard = {}

# -------------------------------------------------------------
# A. Dataset Upload Option (CSV)
# -------------------------------------------------------------
st.sidebar.header("1. Dataset Upload Box")
uploaded_file = st.sidebar.file_uploader("Upload Test CSV Data File", type=["csv"])
target_column = st.sidebar.text_input("Specify Target / Label Column Name:", value="target")
separator = st.sidebar.text_input("Specify CSV Separator (default is ';'):", value=";")

# -------------------------------------------------------------
# B. Model Selection Dropdown (Looking for saved .pkl files)
# -------------------------------------------------------------
st.sidebar.header("2. Classification Architecture")
available_models = [f for f in os.listdir(MODEL_DIR) if f.endswith('.pkl')]

if not available_models:
    st.sidebar.error("No pre-trained model files (.pkl) detected inside your `/model ` directory!")
    selected_model_file = None
else:
    selected_model_file = st.sidebar.selectbox("Choose pre-trained classification model:", sorted(available_models))

# Clear leaderboard option
if st.sidebar.button("Reset Global Leaderboard"):
    st.session_state.leaderboard = {}
    st.rerun()

# -------------------------------------------------------------
# Main Application Flow Engine
# -------------------------------------------------------------
if st.button("Execute Model Prediction Pipeline", type="primary") and uploaded_file is not None:
    # Required raw columns expected from the Bank Marketing dataset
    BANK_MARKETING_COLUMNS = {'age', 'job', 'marital', 'education', 'default', 'housing', 'loan', 'contact', 'month', 'poutcome'}
    df = pd.read_csv(uploaded_file, sep=separator)

    uploaded_cols = set(df.columns)
    missing_bank_cols = BANK_MARKETING_COLUMNS - uploaded_cols

    if missing_bank_cols:
        st.error(
        f"⛔ **Invalid Dataset Uploaded!**\n\n"
        f"This application only accepts Bank Marketing datasets. "
        f"Your CSV is missing expected Bank Marketing columns: `{list(missing_bank_cols)}`"
        )
        st.stop()
    
    # Structural Constraint Validation Checks
    n_rows, n_cols = df.shape
    features_count = n_cols - 1
    
    st.subheader("Dataset Preview Matrix")
    st.dataframe(df.head(5), use_container_width=True)
    
    # Check project threshold constraints
    if features_count < 12 or n_rows < 500:
        st.warning(f"Your dataset has {features_count} features and {n_rows} rows. Minimum criteria requires 12 features & 500 rows.")
    else:
        st.success(f"Data Constraints Validated: {features_count} Features and {n_rows} Instances detected.")
        
    if not selected_model_file:
        st.error("Please ensure a valid model artifact is selected in the sidebar.")
        st.stop()
        
    if target_column not in df.columns:
        st.error(f"Target column '{target_column}' missing from uploaded CSV file! Please verify.")
        st.stop()
        
    # Isolate Features and Labels
    X_data = df.drop(columns=[target_column])
    y_data = df[target_column]
    y_data = y_data.map({"no": 0, "yes": 1})
   # 
    #if st.button("Execute Model Prediction Pipeline"):
    try:
        # 1. Load the pre-trained model dictionary package safely
        model_path = os.path.join(MODEL_DIR, selected_model_file)
        artifact = joblib.load(model_path)
        
        trained_model = artifact
        # Retrieve expected feature names from the model object
        if hasattr(artifact, "feature_names_in_"):
            expected_features = list(artifact.feature_names_in_)
        elif isinstance(artifact, dict) and "training_features" in artifact:
            expected_features = list(artifact["training_features"])
            trained_model = artifact["model_object"]
        else:
            st.error("The loaded model artifact does not contain expected feature names. Please ensure the model was saved correctly.")
            st.stop()

        # One-Hot Encode and Align Columns with Model Expectations
        # Convert raw text columns into dummy variables
        X_encoded = pd.get_dummies(X_data)
    
        # Reindex ensures all expected features exist and extra features are dropped
        X_processed = X_encoded.reindex(columns=expected_features, fill_value=0)
        
        # 2. DEFENSIVE CHECK: Handle different/incorrect uploaded datasets
        uploaded_features = list(X_processed.columns)
        if list(uploaded_features) != list(expected_features):
            st.error("❌ **Pipeline Disruption: Feature Schema Mismatch!**")
            
            # Show differences clearly to user
            missing_in_upload = set(expected_features) - set(uploaded_features)
            extra_in_upload = set(uploaded_features) - set(expected_features)
            
            if missing_in_upload:
                st.write(f"Missing columns required by model: `{list(missing_in_upload)}`")
            if extra_in_upload:
                st.write(f"Unexpected extra columns uploaded: `{list(extra_in_upload)}`")
            st.stop()
            
        # 3. Model Inference Phase (Fast, low memory overhead)
        with st.spinner("Processing pre-trained inference predictions..."):
            y_pred = trained_model.predict(X_processed)
            
            # Check if model supports probability predictions for ROC AUC
            if hasattr(trained_model, "predict_proba"):
                y_prob = trained_model.predict_proba(X_processed)[:, 1]
                # Handle multiclass structures gracefully if needed
                if len(np.unique(y_data)) > 2:
                    y_prob = trained_model.predict_proba(X_processed)
            else:
                y_prob = y_pred

        # 4. Generate Performance Evaluations Metrics
        y_test_array = np.array(y_data)
        y_pred_array = np.array(y_pred)
        
        # Determine averaging strategy based on classification target
        is_multiclass = len(np.unique(y_test_array)) > 2
        avg_strategy = 'macro' if is_multiclass else 'binary'
        auc_multiclass = 'ovr' if is_multiclass else 'raise'

        acc = accuracy_score(y_test_array, y_pred_array)
        prec = precision_score(y_test_array, y_pred_array, average=avg_strategy, zero_division=0)
        rec = recall_score(y_test_array, y_pred_array, average=avg_strategy, zero_division=0)
        f1 = f1_score(y_test_array, y_pred_array, average=avg_strategy, zero_division=0)
        
        try:
            mcc = matthews_corrcoef(y_test_array, y_pred_array)
        except:
            mcc = 0.0
            
        try:
            auc = roc_auc_score(y_test_array, y_prob, multi_class=auc_multiclass)
        except:
            auc = 0.0  # Fallback if classes are missing in test segment

        # 5. Save results to Session Leaderboard Cache
        model_display_name = selected_model_file.replace('.pkl', '').replace('_', ' ').title()
        st.session_state.leaderboard[model_display_name] = {
            'Accuracy': acc,
            'Precision': prec,
            'Recall': rec,
            'F1-Score': f1,
            'ROC AUC': auc,
            'MCC': mcc
        }
        
        # -------------------------------------------------------------
        # C. Display of Evaluation Metrics
        # -------------------------------------------------------------
        st.markdown("---")
        st.subheader(f"📊 Current Run Metrics: {model_display_name}")
        
        m_col1, m_col2, m_col3, m_col4, m_col5, m_col6 = st.columns(6)
        m_col1.metric("Accuracy", f"{acc:.4f}")
        m_col2.metric("Precision", f"{prec:.4f}")
        m_col3.metric("Recall", f"{rec:.4f}")
        m_col4.metric("F1-Score", f"{f1:.4f}")
        m_col5.metric("ROC AUC", f"{auc:.4f}")
        m_col6.metric("MCC", f"{mcc:.4f}")
        
        # -------------------------------------------------------------
        # D. Confusion Matrix & Classification Report
        # -------------------------------------------------------------
        report_col, cm_col = st.columns(2)
        
        with report_col:
            st.subheader("📋 Classification Report")
            st.code(classification_report(y_test_array, y_pred_array, zero_division=0))
            
        with cm_col:
            st.subheader("🎯 Model Confusion Matrix")
            cm = confusion_matrix(y_test_array, y_pred_array)
            fig, ax = plt.subplots(figsize=(5, 4))
            display_plot = ConfusionMatrixDisplay(confusion_matrix=cm)
            display_plot.plot(cmap=plt.cm.Blues, ax=ax, values_format='d')
            st.pyplot(fig)
                
    except Exception as error_msg:
        st.error(f"Pipeline Interruption: {error_msg}")
        st.exception(error_msg)

# -------------------------------------------------------------
# Continuous Global Leaderboard Ranking Dashboard
# -------------------------------------------------------------
st.markdown("---")
st.subheader("🏆 Global Model Performance Leaderboard")

if st.session_state.leaderboard:
    # Convert state collection dict into interactive formatted Dataframe
    leaderboard_df = pd.DataFrame.from_dict(st.session_state.leaderboard, orient='index')
    # Sort leaderboard by highest Accuracy score
    leaderboard_df = leaderboard_df.sort_values(by="Accuracy", ascending=False)
    
    st.dataframe(leaderboard_df.style.format("{:.4f}").highlight_max(axis=0, color="#d4edda"), use_container_width=True)
else:
    st.info("No active architecture evaluation metrics cached inside the global leaderboard yet. Run a model pipeline to update metrics.")
