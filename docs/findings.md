# Findings
- Train Jan-Oct 2025, validation Nov-Dec 2025 -> split by time, not randomly
- Negative weights (292 train, 145 validation) -> sign errors, use absolute value
- Missing weight and market_index in both files -> model handles missing values directly
- Rate per mile has extremes (317 above $5, 266 below $0.80); 845 loads under 150 miles explain some -> not deleted
- December not in training data -> no seasonality learned, rely on market_index and quote_signal
