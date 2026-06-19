# leakguard

Static + runtime leakage detection for quantitative backtests. Fails CI when a
pipeline contains a known leakage pattern, so a bad result never gets promoted
to "research finding."

## Why
Most "great" backtests are great because they cheat: a scaler fitted on the full
sample, a feature built from a future bar, a shuffled split on time-series data.
leakguard is a linter and a runtime guard that catches these mechanically.

## What it detects
- **Lookahead bias** — future bars feeding features (negative shifts).
- **Preprocessing leakage** — transforms fitted before the temporal split.
- **Train/test contamination** — index overlap, shuffled splits on ordered data.
- **Target leakage** — features near-perfectly correlated with the target.

## Quickstart
```bash
pip install -e .
leakguard scan examples/leaky_backtest.py     # exits 1, reports issues
leakguard scan examples/clean_backtest.py      # exits 0
```

## The "leakage was the alpha" demo
examples/leaky_backtest.py reports a Sharpe of ~3.5. After fixing every issue
leakguard flags, the same strategy reports ~0.5. The edge was the leakage.

## CI integration
See .github/workflows/ci.yml. Add leakguard scan src/ to your pipeline to block
merges that introduce leakage.

## Failure modes & assumptions
- Static analysis is pattern-based: it catches common idioms, not every possible
  leak. It is a tripwire, not a proof of correctness.
- The target-leakage check uses a correlation threshold; legitimately strong
  features near the threshold should be reviewed, not auto-trusted.
