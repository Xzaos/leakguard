from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

RNG = np.random.default_rng(5000)
N = 500

dates = pd.date_range("2018-01-01", periods=N, freq="B")
log_returns = RNG.normal(0.0005, 0.01, N)
price = 100 * np.exp(np.cumsum(log_returns))
df = pd.DataFrame({"price": price, "log_ret": log_returns}, index=dates)

# Fix 1: use shift(1) to lag features, no lookahead
df["lagged_ret"] = df["log_ret"].shift(1).fillna(0)
df["momentum_5"] = df["log_ret"].rolling(5).mean().fillna(0)
df["momentum_10"] = df["log_ret"].rolling(10).mean().fillna(0)

# Fix 4: leaky feature removed — only genuine lagged features used
feature_cols = ["lagged_ret", "momentum_5", "momentum_10"]

# Align features (t) with next-bar return (t+1) by slicing, avoiding shift(-1)
X = df[feature_cols].iloc[:-1]
y = pd.Series(df["log_ret"].values[1:], index=df.index[:-1])

# Fix 3: shuffle=False for time-series split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, shuffle=False
)

scaler = StandardScaler()

# Fix 2: scaler fitted on training data only
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

model = Ridge(alpha=1.0)
model.fit(X_train_scaled, y_train)
preds = model.predict(X_test_scaled)

strategy_returns = np.sign(preds) * y_test.values
sharpe = strategy_returns.mean() / (strategy_returns.std() + 1e-9) * np.sqrt(252)
print(f"Clean Sharpe: {sharpe:.2f}")
