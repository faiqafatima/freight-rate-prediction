import os
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from train import prepare, CATS, NUMS

train_raw = pd.read_csv("data/train_test.csv")
val_raw = pd.read_csv("data/validation.csv")
dec_raw = pd.read_csv("data/december_chart_inputs.csv")
dec_columns = list(dec_raw.columns)

# December: fill the inputs the model needs
lane = pd.concat([train_raw, val_raw])
lane = lane[(lane["pickup"] == "Lexington") & (lane["delivery"] == "Fort Wayne")]
for col in ["pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"]:
    dec_raw[col] = lane[col].iloc[0]
dec_raw["quote_signal"] = lane["quote_signal"].median()
daily_index = val_raw.groupby(pd.to_datetime(val_raw["date"]))["market_index"].mean()
dec_raw["market_index"] = pd.to_datetime(dec_raw["date"]).map(daily_index)
print("December market_index missing:", dec_raw["market_index"].isna().sum())

train = prepare(train_raw)
val = prepare(val_raw)
dec = prepare(dec_raw)

# same category list in all three tables
for c in CATS:
    cats = sorted(set(train[c]) | set(val[c]) | set(dec[c]))
    for d in (train, val, dec):
        d[c] = pd.Categorical(d[c], categories=cats)

# train on ALL labeled data, predict rate per mile, multiply by distance
model = HistGradientBoostingRegressor(categorical_features="from_dtype", random_state=0)
model.fit(train[CATS + NUMS], np.log(train["posted_rate"] / train["distance"]))


def predict(df):
    return np.exp(model.predict(df[CATS + NUMS])) * df["distance"]


val_out = pd.DataFrame({"load_id": val_raw["load_id"], "predicted_rate": predict(val).round(2)})
dec_raw["predicted_rate"] = predict(dec).round(2)

os.makedirs("outputs", exist_ok=True)
val_out.to_csv("outputs/validation_predictions.csv", index=False)
dec_raw[dec_columns].to_csv("outputs/december_predictions.csv", index=False)
print(val_out["predicted_rate"].describe())
print(dec_raw[["date", "predicted_rate"]].head(10))
