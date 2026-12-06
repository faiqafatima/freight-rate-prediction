import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

CATS = ["pickup", "delivery", "equipment"]
NUMS = ["distance", "weight", "market_index", "quote_signal",
        "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon", "day_of_week"]


def prepare(df):
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df["weight"] = df["weight"].abs()
    df["day_of_week"] = df["date"].dt.dayofweek
    for c in CATS:
        df[c] = df[c].astype("category")
    return df


def mae(y, p):
    return np.mean(np.abs(y - p))


def mape(y, p):
    return np.mean(np.abs(y - p) / y) * 100


if __name__ == "__main__":
    df = prepare(pd.read_csv("data/train_test.csv"))
    train = df[df["date"] < "2025-09-01"]
    hold = df[df["date"] >= "2025-09-01"]

    baseline = hold["distance"] * hold["quote_signal"]
    print("Baseline  MAE:", round(mae(hold["posted_rate"], baseline), 1),
          "MAPE:", round(mape(hold["posted_rate"], baseline), 1))

    model = HistGradientBoostingRegressor(categorical_features="from_dtype", random_state=0)
    model.fit(train[CATS + NUMS], np.log1p(train["posted_rate"]))
    pred = np.expm1(model.predict(hold[CATS + NUMS]))
    print("Model     MAE:", round(mae(hold["posted_rate"], pred), 1),
          "MAPE:", round(mape(hold["posted_rate"], pred), 1))
