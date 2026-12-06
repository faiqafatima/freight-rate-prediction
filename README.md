# Freight Rate Prediction

Predicts the posted rate of freight loads (Spotter ML Engineer assessment).

## Approach

- Train on Jan-Oct 2025, hold out Sep-Oct 2025 to compare models (time-based split, no random split)
- Fix negative weights (absolute value), keep missing values (the model handles them)
- Predict rate per mile (log), then multiply by distance
- Model: HistGradientBoostingRegressor (scikit-learn)
- Final model is trained on all labeled data

Hold-out results (Sep-Oct 2025):

| Model                              | MAE    | MAPE  |
| ---------------------------------- | ------ | ----- |
| Baseline (distance x quote_signal) | $246.0 | 12.1% |
| Log rate                           | $145.8 | 6.2%  |
| Rate per mile (final)              | $129.2 | 5.6%  |

More notes are in `docs/findings.md`.

## Run

Put the Spotter files in `data/` as `train_test.csv`, `validation.csv`, `validation_predictions_template.csv`, `december_chart_inputs.csv` (the data is not in this repo).

```
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python src\train.py
python src\predict.py
python score.py --predictions outputs\validation_predictions.csv --december-predictions outputs\december_predictions.csv --output-dir outputs
```

- `src/train.py` compares the baseline and models on the hold-out
- `src/predict.py` trains the final model and writes `outputs/validation_predictions.csv` and `outputs/december_predictions.csv`
- `score.py` validates the files and creates `outputs/candidate_december.png`
