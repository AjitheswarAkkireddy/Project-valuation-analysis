from flask import Flask, request, render_template
import joblib
import pandas as pd
import numpy as np
import json
from datetime import datetime

# Initialize the Flask application
app = Flask(__name__)

# --- Load Model and Artifacts ---
try:
    model = joblib.load('xgboost_valuation_model.pkl')
    with open('model_artifacts.json', 'r') as f:
        artifacts = json.load(f)
    
    # Unpack artifacts
    top_countries = artifacts['top_countries']
    top_industries = artifacts['top_industries']
    model_columns = artifacts['model_columns']
    all_countries_for_dropdown = artifacts['all_countries']
    all_industries_for_dropdown = artifacts['all_industries']

except FileNotFoundError:
    print("="*50)
    print("ERROR: Model or artifacts not found.")
    print("Please run the training script first to generate:")
    print("1. xgboost_valuation_model.pkl")
    print("2. model_artifacts.json")
    print("="*50)
    exit()

# --- App Routes ---
@app.route('/')
def home():
    """Renders the home page with input form."""
    return render_template('index.html', 
                           countries=all_countries_for_dropdown, 
                           industries=all_industries_for_dropdown)

@app.route('/predict', methods=['POST'])
def predict():
    """Receives form data, makes a prediction, and returns the result."""
    try:
        # --- 1. Get User Input ---
        form_data = request.form
        
        # --- 2. Feature Engineering (Replicate from training) ---
        # Create a DataFrame from the form data
        input_df = pd.DataFrame([form_data])
        
        # Convert data types
        input_df['Ano'] = pd.to_numeric(input_df['Ano'])
        input_df['Mês'] = pd.to_numeric(input_df['Mês'])
        input_df['Investor_Count'] = pd.to_numeric(input_df['Investor_Count'])

        # Create 'Days_Since_Joined'
        date_joined = datetime(int(form_data['Ano']), int(form_data['Mês']), 1)
        latest_date = datetime(2022, 9, 1) # Based on dataset name
        input_df['Days_Since_Joined'] = (latest_date - date_joined).days

        # --- 3. Preprocessing (Replicate from training) ---
        # Consolidate rare categories
        input_df['Country_Consolidated'] = input_df['Country'].apply(
            lambda x: x if x in top_countries else 'Other'
        )
        input_df['Industry_Consolidated'] = input_df['Industry'].apply(
            lambda x: x if x in top_industries else 'Other'
        )
        
        # One-Hot Encode using get_dummies
        input_processed = pd.get_dummies(input_df[['Country_Consolidated', 'Industry_Consolidated']])
        
        # Add the numerical features back
        numerical_features = ['Ano', 'Mês', 'Investor_Count', 'Days_Since_Joined']
        input_processed[numerical_features] = input_df[numerical_features]

        # Ensure the column order and presence matches the training data
        final_input = input_processed.reindex(columns=model_columns, fill_value=0)

        # --- 4. Make Prediction ---
        # Predict in log scale
        log_prediction = model.predict(final_input)
        
        # Convert back to original dollar scale
        final_prediction = np.expm1(log_prediction)
        
        # Format for display
        predicted_valuation = round(final_prediction[0], 2)

        return render_template('result.html', valuation=predicted_valuation)

    except Exception as e:
        print(f"An error occurred during prediction: {e}")
        return render_template('error.html', error_message=str(e))

# --- Run the App ---
if __name__ == '__main__':
    app.run(debug=True)
