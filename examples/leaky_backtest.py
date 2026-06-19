from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

RNG = np.random.default_rng(42)
N = 500

dates = pd.date_range("2018-01-01", periods=N, freq="B")
log_returns = RNG.normal(0.0005, 0.01, N)
price = 100 * np.exp(np.cumsum(log_returns))
df = pd.DataFrame({"price": price, "log_ret": log_returns}, index=dates)

target = df["log_ret"].shift(-1).fillna(0)

# LEAKAGE: shift(-1) looks one bar into the future
df["future_ret"] = df["log_ret"].shift(-1).fillna(0)

df["momentum_5"] = df["log_ret"].rolling(5).mean().fillna(0)
df["momentum_10"] = df["log_ret"].rolling(10).mean().fillna(0)

# LEAKAGE: near-perfect correlation with target (feature = target + noise)
df["leaky_feature"] = target + np.random.default_rng(42).normal(0, 0.05, N)

feature_cols = ["future_ret", "momentum_5", "momentum_10", "leaky_feature"]
X = df[feature_cols].values
y = target.values

scaler = StandardScaler()

# LEAKAGE: scaler fit on full dataset before train/test split
X_scaled = scaler.fit_transform(X)

# LEAKAGE: shuffle=True on time-series price data
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, shuffle=True, random_state=42
)

weights = np.array([0.02, 0.2, 0.2, 0.4])
preds = X_test @ weights

strategy_returns = np.sign(preds) * y_test
sharpe = strategy_returns.mean() / (strategy_returns.std() + 1e-9) * np.sqrt(252)
print(f"Leaky Sharpe: {sharpe:.2f}")
