import joblib
import pandas as pd

model = joblib.load("credit_risk_model.pkl")
print("Model loaded successfully")