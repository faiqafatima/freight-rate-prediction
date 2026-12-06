import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

CATS = ["pickup", "delivery", "equipment"]
NUMS = ["distance", "weight", "market_index", "quote_signal", "quote_est",
        "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon", "day_of_week"]


def prepare(df):
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df["weight"] = df["weight"].abs()
    df["day_of_week"] = df["date"].dt.dayofweek
    df["quote_est"] = df["distance"] * df["quote_signal"]
    for c in CATS:
        df[c] = df[c].astype("category")
    return df


def mae(y, p):
    return np.mean(np.abs(y - p))


def mape(y, p):
    return np.mean(np.abs(y - p) / y) * 100


def fit_predict(train, hold, per_mile):
    model = HistGradientBoostingRegressor(categorical_features="from_dtype", random_state=0)
    if per_mile:
        model.fit(train[CATS + NUMS], np.log(train["posted_rate"] / train["distance"]))
        return np.exp(model.predict(hold[CATS + NUMS])) * hold["distance"]
    model.fit(train[CATS + NUMS], np.log(train["posted_rate"]))
    return np.exp(model.predict(hold[CATS + NUMS]))


def show(name, y, p):
    print(name, "MAE:", round(mae(y, p), 1), "MAPE:", round(mape(y, p), 1))


if __name__ == "__main__":
    df = prepare(pd.read_csv("data/train_test.csv"))
    train = df[df["date"] < "2025-09-01"]
    hold = df[df["date"] >= "2025-09-01"]
    y = hold["posted_rate"]

    show("Baseline         ", y, hold["quote_est"])
    show("Model log rate   ", y, fit_predict(train, hold, per_mile=False))
    show("Model rate/mile  ", y, fit_predict(train, hold, per_mile=True))
