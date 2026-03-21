import joblib
import numpy as np

model = joblib.load("models/loan_model.pkl")

def predict(data):

    data = np.array(data).reshape(1, -1)

    prob = model.predict_proba(data)[0][1]

    if prob > 0.5:
        return "High Risk", prob
    else:
        return "Low Risk", prob