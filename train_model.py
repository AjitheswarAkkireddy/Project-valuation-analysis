# ===================================================================
# 1. IMPORTS
# ===================================================================
import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_percentage_error
import joblib # For saving the model
import json   # For saving metadata

# ===================================================================
# 2. DATA LOADING
# ===================================================================
print("--- Loading Data ---")
try:
    base_dados = pd.read_csv('unicorns till sep 2022.csv')
    print("Dataset loaded successfully.")
except FileNotFoundError:
    print("Error: 'unicorns till sep 2022.csv' not found. Please ensure the file is in the correct directory.")
    exit()

# ===================================================================
# 3. DATA CLEANING & FEATURE ENGINEERING
# ===================================================================
print("\n--- Starting Data Cleaning & Feature Engineering ---")
INVESTOR_COLUMN_NAME = 'Investors'
base_dados['Valuation ($B)'] = pd.to_numeric(base_dados['Valuation ($B)'].apply(lambda x: str(x).replace('$', '')))
base_dados['Date Joined'] = pd.to_datetime(base_dados['Date Joined'], errors='coerce')
base_dados['Mês'] = pd.DatetimeIndex(base_dados['Date Joined']).month
base_dados['Ano'] = pd.DatetimeIndex(base_dados['Date Joined']).year
latest_date = base_dados['Date Joined'].max()
base_dados['Days_Since_Joined'] = (latest_date - base_dados['Date Joined']).dt.days
print("Created date-based features.")

if INVESTOR_COLUMN_NAME in base_dados.columns:
    base_dados[INVESTOR_COLUMN_NAME] = base_dados[INVESTOR_COLUMN_NAME].fillna('')
    base_dados['Investor_Count'] = base_dados[INVESTOR_COLUMN_NAME].apply(lambda x: len(x.split(',')) if x else 0)
    base_dados.drop(columns=[INVESTOR_COLUMN_NAME], inplace=True)
    print("Created 'Investor_Count' and dropped original investor column.")

base_dados.loc[base_dados['Industry'] == 'Artificial intelligence', 'Industry'] = 'Artificial Intelligence'
base_dados.loc[base_dados['Industry'] == 'Finttech', 'Industry'] = 'Fintech'
print("Cleaned industry names.")

# ===================================================================
# 4. MODELING PREPARATION (OUTLIER & FEATURE HANDLING)
# ===================================================================
print("\n--- Preparing Data for a High-Performance Model ---")
threshold = 20
df_normal = base_dados[base_dados['Valuation ($B)'] < threshold].copy()
print(f"Isolated companies valued under ${threshold}B to train a more focused model.")

# *** IMPORTANT: Store the lists of top categories for the web app ***
top_10_industries = df_normal['Industry'].value_counts().nlargest(10).index.tolist()
df_normal['Industry_Consolidated'] = df_normal['Industry'].where(df_normal['Industry'].isin(top_10_industries), 'Other')

top_10_countries = df_normal['Country'].value_counts().nlargest(10).index.tolist()
df_normal['Country_Consolidated'] = df_normal['Country'].where(df_normal['Country'].isin(top_10_countries), 'Other')
print("Consolidated rare 'Industry' and 'Country' categories.")

features = ['Country_Consolidated', 'Industry_Consolidated', 'Ano', 'Mês', 'Investor_Count', 'Days_Since_Joined']
target = 'Valuation ($B)'
model_data = df_normal[features + [target]].copy().dropna()
model_data[target] = np.log1p(model_data[target])
print("Applied log transformation to the target variable.")

X = pd.get_dummies(model_data[features], columns=['Country_Consolidated', 'Industry_Consolidated'])
y = model_data[target]

# *** IMPORTANT: Store the final list of model columns for the web app ***
model_columns = X.columns.tolist()

# ===================================================================
# 5. XGBOOST MODEL TRAINING & EVALUATION
# ===================================================================
X_train, X_test, y_train_log, y_test_log = train_test_split(X, y, test_size=0.2, random_state=42)
print(f"\nData split into {len(X_train)} training samples and {len(X_test)} testing samples.")

print("--- Training with a More Advanced XGBoost Model ---")
xgb_model = xgb.XGBRegressor(
    objective='reg:squarederror', n_estimators=1000, learning_rate=0.05,
    early_stopping_rounds=10, random_state=42, n_jobs=-1
)
xgb_model.fit(X_train, y_train_log, eval_set=[(X_test, y_test_log)], verbose=False)
print("Model training complete.")

print("\n--- Evaluating the Final XGBoost Model ---")
log_predictions_xgb = xgb_model.predict(X_test)
final_predictions_xgb = np.expm1(log_predictions_xgb)
y_test_original = np.expm1(y_test_log)
final_mse_xgb = mean_squared_error(y_test_original, final_predictions_xgb)
final_r2_xgb = r2_score(y_test_original, final_predictions_xgb)
final_mape_xgb = mean_absolute_percentage_error(y_test_original, final_predictions_xgb)

print("\n--- FINAL RESULTS ---")
print(f"Final Mean Squared Error (XGBoost): {final_mse_xgb:.4f}")
print(f"Final R-squared (XGBoost): {final_r2_xgb:.4f}")
print(f"Final Mean Absolute Percentage Error (MAPE): {final_mape_xgb:.2%}")

# ===================================================================
# 6. SAVE MODEL AND ARTIFACTS FOR DEPLOYMENT
# ===================================================================
print("\n--- Saving Model and Artifacts for Web App ---")

# Save the trained model to a .pkl file
joblib.dump(xgb_model, 'xgboost_valuation_model.pkl')
print("Model saved to 'xgboost_valuation_model.pkl'")

# Save the lists of categories and column order needed for the app
model_artifacts = {
    "top_industries": top_10_industries,
    "top_countries": top_10_countries,
    "model_columns": model_columns,
    "all_countries": sorted(base_dados['Country'].unique().tolist()),
    "all_industries": sorted(base_dados['Industry'].unique().tolist())
}
with open('model_artifacts.json', 'w') as f:
    json.dump(model_artifacts, f, indent=2)
print("Model artifacts (categories, columns) saved to 'model_artifacts.json'")
print("\n✅ Ready for deployment! You can now run the app.py file.")
