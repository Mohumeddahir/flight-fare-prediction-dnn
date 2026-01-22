# Flight Fare Prediction with Deep Learning

This project explores supervised learning models for predicting airline ticket prices using a public Kaggle dataset (EaseMyTrip).

The goal is to compare:
- Random Forest
- XGBoost
- A Deep Neural Network (TensorFlow/Keras) with dense layers and regularization

on two settings:
- Full dataset (economy + business fares) [clean_Dataset.csv.zip]
- Economy-only subset [economy.csv.zip]

## What the project does

- Cleans and encodes tabular flight data (airline, cities, departure/arrival time, stops, class, duration, days left). 
- Adds an engineered feature "inverse_days_left" to capture last-minute booking effects. 
- Trains and evaluates the three models using MAE, RMSE, and R². 
- Summarizes performance in comparison tables and simple plots.

## How to run

1. Install dependencies (example):
   ```bash
   pip install pandas scikit-learn xgboost tensorflow matplotlib shap
2. Open in Google Colab

You can also run the project directly in Google Colab:

1. Go to https://colab.research.google.com and open the notebook from GitHub (flight-fare-prediction-dnn/flight_fare_prediction.ipynb`) or upload it manually.
2. Upload the dataset you want to use (CleanDataset.csv for full data or your economy-only CSV) via the Colab sidebar or "Files" tab.
3. In the first data-loading cell, update the path to match the file you uploaded, for example:
   ```python
   # Full dataset
   df_data = pd.read_csv("CleanDataset.csv")

   # or, if you are using an economy-only CSV
   df_data = pd.read_csv("economy_dataset.csv")
4. Run on each cell or you can Run all the cells at once by pressing "Run All"
