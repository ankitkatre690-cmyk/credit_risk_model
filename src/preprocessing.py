import pandas as pd

def preprocess(df):
    df.fillna(method='ffill', inplace=True)
    df = pd.get_dummies(df, drop_first=True)
    return df