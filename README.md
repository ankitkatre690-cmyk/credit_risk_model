# 🏦 Credit Risk Prediction System

An end-to-end Machine Learning project that predicts whether a loan application will be approved or rejected, along with explainability using SHAP.

---

## 🚀 Project Overview

This project aims to assess the **creditworthiness of loan applicants** using historical data. It leverages Machine Learning models and provides a user-friendly interface for real-time predictions.

---

## 🎯 Features

* ✅ Data preprocessing & feature engineering
* ✅ Logistic Regression model for classification
* ✅ Model saving using `joblib`
* ✅ Interactive web app using Streamlit
* ✅ SHAP-based model explainability
* ✅ Probability-based prediction output

---

## 🧠 Tech Stack

* Python
* Pandas, NumPy
* Scikit-learn
* Streamlit
* SHAP
* Joblib

---

## 📂 Project Structure

```
credit-risk-model/
│
├── app/
│   └── app.py
│
├── data/
│   └── loan_data.csv
│
├── models/
│   ├── loan_model.pkl
│   └── features.pkl
│
├── notebooks/
│   └── eda.ipynb
│
├── src/
│   ├── train.py
│   ├── predict.py
│   └── preprocessing.py
│
├── streamlit_app.py
├── requirements.txt
└── README.md
```

---

## ⚙️ Installation

 Install dependencies:

```
pip install -r requirements.txt
```

---

## ▶️ Run the Project

### 🔹 Train the Model

```
python src/train.py
```

---

### 🔹 Run Streamlit App

```
streamlit run streamlit_app.py
```

Then open:

```
http://localhost:8501
```

---

## 📊 Model Details

* Algorithm: Logistic Regression
* Problem Type: Binary Classification
* Target Variable: Loan_Status (Approved / Rejected)

---

## 🔍 Explainability (SHAP)

The project uses SHAP to explain model predictions:

* Feature contribution visualization
* Transparency in decision-making
* Helps understand why a loan was approved/rejected

---

## 📈 Example Output

* ✅ Loan Approved (Probability: 0.78)
* ❌ Loan Rejected (Probability: 0.01)

![alt text](image.png)
![alt text](image-1.png)
---

## 💼 Use Cases

* Banking & financial institutions
* Loan approval systems
* Risk assessment platforms

---

## 🚀 Future Improvements

* Add Random Forest / XGBoost
* Deploy on cloud (Streamlit Cloud / Render)
* Improve UI with all feature inputs
* Add model comparison dashboard

---

## 👨‍💻 Author

**Ankit Katre**
Data Science & Machine Learning Enthusiast

---

## ⭐ If you like this project

Give it a ⭐ on GitHub!
