import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score

from imblearn.over_sampling import SMOTE

from preprocessing import preprocess


def train():

    df = pd.read_csv("data/loan_data.csv")

    df = preprocess(df)

    X = df.drop("loan_status", axis=1)
    y = df["loan_status"]

    # handle imbalance
    smote = SMOTE()
    X_res, y_res = smote.fit_resample(X, y)

    X_train, X_test, y_train, y_test = train_test_split(
        X_res, y_res, test_size=0.2, random_state=42
    )

    # models
    models = {
        "logistic": LogisticRegression(max_iter=1000),
        "rf": RandomForestClassifier(n_estimators=50)
    }

    best_model = None
    best_score = 0

    for name, model in models.items():
        model.fit(X_train, y_train)
        preds = model.predict_proba(X_test)[:, 1]
        score = roc_auc_score(y_test, preds)

        print(f"{name} ROC-AUC:", score)

        if score > best_score:
            best_score = score
            best_model = model

    joblib.dump(best_model, "models/loan_model.pkl")


if __name__ == "__main__":
    train()