from flask import Flask, request, jsonify
import joblib
import numpy as np

app = Flask(__name__)

model = joblib.load("models/loan_model.pkl")

@app.route("/")
def home():
    return "Credit Risk API Running"

@app.route("/predict", methods=["POST"])
def predict():

    data = request.json["features"]
    features = np.array(data).reshape(1, -1)

    prediction = model.predict(features)

    return jsonify({
        "prediction": int(prediction[0])
    })

if __name__ == "__main__":
    app.run(debug=True)