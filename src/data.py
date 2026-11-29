import pandas as pd

def load_split(path="data/creditcard.csv", test_frac=0.2):
    df = pd.read_csv(path).sort_values("Time")
    cut = int(len(df) * (1 - test_frac))
    train, test = df.iloc[:cut], df.iloc[cut:]
    return (train.drop(columns=["Class"]), train["Class"],
            test.drop(columns=["Class"]), test["Class"])