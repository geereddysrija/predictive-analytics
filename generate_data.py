
import numpy as np
import pandas as pd

np.random.seed(42)

# ── Date range: 48 months ─────────────────────────────────
dates = pd.date_range("2020-01-01", periods=48, freq="MS")
t     = np.arange(48)

# ── Helper: seasonal wave ─────────────────────────────────
def seasonal(amp, phase=0):
    return amp * np.sin(2 * np.pi * (t + phase) / 12)

# ── Revenue ($K) ──────────────────────────────────────────
revenue = (
    200                          # base
    + 2.8 * t                    # upward trend
    + seasonal(35, phase=-2)     # summer peak
    + seasonal(18, phase=4)      # secondary peak
    + np.random.normal(0, 8, 48) # noise
)

# ── Units sold ────────────────────────────────────────────
units = (
    1200
    + 12 * t
    + seasonal(200, phase=-2)
    + np.random.normal(0, 60, 48)
).astype(int)

# ── Customer count ────────────────────────────────────────
customers = (
    500
    + 5 * t
    + seasonal(60, phase=-1)
    + np.random.normal(0, 15, 48)
).astype(int)

# ── Marketing spend ($K) — leading indicator ──────────────
marketing = (
    30
    + 0.4 * t
    + seasonal(10, phase=-3)
    + np.random.normal(0, 3, 48)
)

# ── Website traffic (sessions K) ─────────────────────────
traffic = (
    50
    + 0.9 * t
    + seasonal(20, phase=-2)
    + np.random.normal(0, 5, 48)
)

# ── Customer satisfaction (1-5) ───────────────────────────
satisfaction = np.clip(
    3.5 + 0.015 * t + seasonal(0.3, phase=1) + np.random.normal(0, 0.1, 48),
    1, 5
).round(2)

# ── Average order value ───────────────────────────────────
avg_order = (
    revenue * 1000 / np.maximum(units, 1)
).round(2)

# ── Churn rate (%) ────────────────────────────────────────
churn = np.clip(
    8 - 0.05 * t + seasonal(2, phase=2) + np.random.normal(0, 0.5, 48),
    0, 20
).round(2)

# ── Assemble ──────────────────────────────────────────────
df = pd.DataFrame({
    "date":           dates,
    "revenue_k":      revenue.round(2),
    "units_sold":     units,
    "customers":      customers,
    "marketing_k":    marketing.round(2),
    "traffic_k":      traffic.round(2),
    "satisfaction":   satisfaction,
    "avg_order_value":avg_order,
    "churn_rate":     churn,
})

df.to_csv("data/historical.csv", index=False)
print(f"Saved {len(df)} rows → data/historical.csv")
print(df.head(6).to_string())
