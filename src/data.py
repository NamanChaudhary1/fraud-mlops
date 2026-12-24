import pandas as pd

def load_split(path="data/creditcard.csv", test_frac=0.2, *, validate=False):
    df = pd.read_csv(path)
    if validate:
        from src.validate import validate_transactions

        validate_transactions(df)
    df = df.sort_values("Time", kind="stable")
    cut = int(len(df) * (1 - test_frac))
    train, test = df.iloc[:cut], df.iloc[cut:]
    if validate:
        for name, partition in (("training", train), ("test", test)):
            if partition["Class"].nunique() != 2:
                raise ValueError(f"The {name} split must contain both classes")
    return (train.drop(columns=["Class"]), train["Class"],
            test.drop(columns=["Class"]), test["Class"])
