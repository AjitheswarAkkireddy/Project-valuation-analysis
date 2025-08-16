Project Valuation Analysis 🏢📊

This project analyzes the valuation of startups (Unicorns) across different industries, countries, and years.
It uses Machine Learning (XGBoost) to predict company valuations and provides interactive visualizations.

📂 Project Structure

projectapp.py → Flask web app for predictions

train_model.py → Training the XGBoost model

xgboost_valuation_model.pkl → Saved ML model

templates/ → HTML frontend (index, result, error pages)

static/ → Graphs and visualization images

unicorns till sep 2022.csv → Dataset used

⚙️ Tech Stack

Python 🐍

Flask (Web Framework)

XGBoost (Machine Learning Model)

Matplotlib / Seaborn (Visualizations)

HTML + CSS (Frontend)

📊 Features

✅ Predicts company valuation using input features
✅ Displays graphs like:

Unicorns by Year

Industry Distribution

Country Distribution

Top Cities for Unicorns
✅ Interactive Web UI

🚀 How to Run

Clone the repository:

git clone https://github.com/AjitheswarAkkireddy/Project-valuation-analysis.git
cd Project-valuation-analysis


Install dependencies:

pip install -r requirements.txt


Run the app:

python projectapp.py


Open in browser:

http://127.0.0.1:5000/

📷 Sample Visualizations


📌 Author

👤 Ajitheswar Akkireddy
