

# ── 0. Imports ────────────────────────────────────────────────────────────
import warnings
warnings.filterwarnings("ignore")

import os, sys
import numpy  as np
import pandas as pd
import matplotlib.pyplot  as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches  as mpatches
import matplotlib.ticker   as mtick
from   matplotlib.lines import Line2D

from sklearn.linear_model    import LinearRegression, Ridge
from sklearn.preprocessing   import PolynomialFeatures, StandardScaler
from sklearn.ensemble        import RandomForestRegressor, GradientBoostingRegressor
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
from sklearn.metrics         import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline        import Pipeline
from sklearn.inspection      import permutation_importance

from statsmodels.tsa.arima.model        import ARIMA
from statsmodels.tsa.holtwinters        import ExponentialSmoothing
from statsmodels.tsa.stattools          import adfuller, acf, pacf
from statsmodels.graphics.tsaplots      import plot_acf, plot_pacf

# ── Plot theme 
plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor":   "#F8FAFC",
    "axes.spines.top":  False,
    "axes.spines.right":False,
    "axes.grid":        True,
    "grid.color":       "#E2E8F0",
    "grid.linewidth":   0.75,
    "font.family":      "DejaVu Sans",
    "axes.titlepad":    12,
})

BLUE   = "#378ADD";  GREEN  = "#1D9E75";  AMBER  = "#BA7517"
RED    = "#E24B4A";  PURPLE = "#7F77DD";  CORAL  = "#D85A30"
DARK   = "#1e293b";  GREY   = "#94a3b8"
PALETTE = [BLUE, GREEN, AMBER, RED, PURPLE, CORAL]

FORECAST_MONTHS = 6          # how many months ahead to predict
TRAIN_RATIO     = 0.80       # 80 % train / 20 % test split

# ─────────────────────────────────────────────────────────────────────────
# STEP 1 — Load & preview
# ─────────────────────────────────────────────────────────────────────────
print("\n" + "="*65)
print("  PREDICTIVE ANALYTICS  —  Historical Data Forecasting")
print("="*65)

DATA_PATH = os.path.join(os.path.dirname(__file__), "data", "historical.csv")
if not os.path.exists(DATA_PATH):
    print(f"\n  File not found: {DATA_PATH}")
    print("   Run  python generate_data.py  first.\n");  sys.exit(1)

df = pd.read_csv(DATA_PATH, parse_dates=["date"])
df = df.sort_values("date").reset_index(drop=True)
df.set_index("date", inplace=True)

print(f"\n  Loaded {len(df)} rows × {df.shape[1]} columns")
print(f"   Date range : {df.index[0].date()} → {df.index[-1].date()}")
print("\nFirst 6 rows:")
print(df.head(6).to_string())
print("\nDescriptive statistics:")
print(df.describe().round(2).to_string())

TARGET = "revenue_k"
print(f"\n  Forecasting target : {TARGET}")

# ─────────────────────────────────────────────────────────────────────────
# STEP 2 — Data cleaning & preprocessing
# ─────────────────────────────────────────────────────────────────────────
print("\n" + "-"*50)
print("STEP 2 — Data Cleaning & Preprocessing")
print("-"*50)

print(f"\nMissing values:\n{df.isnull().sum().to_string()}")

# Outlier detection via IQR
def flag_outliers(series):
    Q1, Q3 = series.quantile(0.25), series.quantile(0.75)
    IQR = Q3 - Q1
    return ((series < Q1 - 1.5*IQR) | (series > Q3 + 1.5*IQR)).sum()

print("\nOutliers per column (IQR method):")
for col in df.columns:
    n = flag_outliers(df[col])
    print(f"  {col:<22}: {n} outlier(s)")

# Feature engineering
df["month"]       = df.index.month
df["month_sin"]   = np.sin(2 * np.pi * df["month"] / 12)
df["month_cos"]   = np.cos(2 * np.pi * df["month"] / 12)
df["t"]           = np.arange(len(df))          # time index
df["lag_1"]       = df[TARGET].shift(1)
df["lag_2"]       = df[TARGET].shift(2)
df["lag_3"]       = df[TARGET].shift(3)
df["rolling_3m"]  = df[TARGET].rolling(3).mean()
df["rolling_6m"]  = df[TARGET].rolling(6).mean()
df["pct_change"]  = df[TARGET].pct_change() * 100
df["marketing_lag1"] = df["marketing_k"].shift(1)

df_clean = df.dropna().copy()
print(f"\nAfter feature engineering: {len(df_clean)} usable rows "
      f"(dropped {len(df) - len(df_clean)} due to lag/rolling NaN)")

FEATURE_COLS = ["t","month_sin","month_cos",
                "marketing_k","traffic_k","satisfaction",
                "lag_1","lag_2","lag_3",
                "rolling_3m","marketing_lag1"]

X = df_clean[FEATURE_COLS].values
y = df_clean[TARGET].values

# Train / test split (time-based)
split = int(len(X) * TRAIN_RATIO)
X_train, X_test = X[:split], X[split:]
y_train, y_test = y[:split], y[split:]
dates_train = df_clean.index[:split]
dates_test  = df_clean.index[split:]

print(f"\nTrain: {len(X_train)} samples ({dates_train[0].date()} → {dates_train[-1].date()})")
print(f"Test : {len(X_test)}  samples ({dates_test[0].date()}  → {dates_test[-1].date()})")

# Scale
scaler    = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s  = scaler.transform(X_test)

# ─────────────────────────────────────────────────────────────────────────
# CHART 1 — EDA overview (4-panel)
# ─────────────────────────────────────────────────────────────────────────
fig = plt.figure(figsize=(16, 10))
fig.suptitle("Step 1 — Exploratory Data Analysis", fontsize=15, fontweight="bold")
gs  = gridspec.GridSpec(2, 2, figure=fig, hspace=0.38, wspace=0.32)

# (a) Revenue over time
ax = fig.add_subplot(gs[0, :])
ax.fill_between(df.index, df[TARGET], alpha=0.18, color=BLUE)
ax.plot(df.index, df[TARGET], color=BLUE, lw=2.2, label="Monthly Revenue")
# Add 6-month rolling mean
rm = df[TARGET].rolling(6).mean()
ax.plot(df.index, rm, color=AMBER, lw=2, ls="--", label="6-month rolling avg")
ax.set_title("Historical Revenue ($K) with Rolling Average", fontsize=12)
ax.set_ylabel("Revenue ($K)"); ax.legend(fontsize=10)
ax.axvspan(dates_test[0], dates_test[-1], alpha=0.07, color=GREEN, label="Test window")

# (b) Correlation matrix
ax2 = fig.add_subplot(gs[1, 0])
corr_cols = [TARGET,"units_sold","customers","marketing_k","traffic_k","satisfaction","churn_rate"]
corr = df[corr_cols].corr()
im = ax2.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
ax2.set_xticks(range(len(corr_cols)))
ax2.set_yticks(range(len(corr_cols)))
ax2.set_xticklabels([c.replace("_"," ") for c in corr_cols], rotation=35, ha="right", fontsize=8)
ax2.set_yticklabels([c.replace("_"," ") for c in corr_cols], fontsize=8)
for i in range(len(corr_cols)):
    for j in range(len(corr_cols)):
        v = corr.values[i,j]
        ax2.text(j, i, f"{v:.2f}", ha="center", va="center",
                 fontsize=7, color="white" if abs(v) > 0.5 else DARK,
                 fontweight="bold" if abs(v) > 0.7 else "normal")
plt.colorbar(im, ax=ax2, shrink=0.8)
ax2.set_title("Feature Correlation Matrix", fontsize=11)

# (c) Seasonal decomposition (manual)
ax3 = fig.add_subplot(gs[1, 1])
monthly_avg = df.groupby("month")[TARGET].mean()
ax3.bar(monthly_avg.index, monthly_avg.values, color=PURPLE, edgecolor="white", width=0.65)
ax3.set_xlabel("Month"); ax3.set_ylabel("Avg Revenue ($K)")
ax3.set_title("Average Revenue by Month (Seasonality)", fontsize=11)
ax3.set_xticks(range(1,13))
ax3.set_xticklabels(["J","F","M","A","M","J","J","A","S","O","N","D"])

plt.show()

# ─────────────────────────────────────────────────────────────────────────
# CHART 2 — Stationarity & ACF/PACF
# ─────────────────────────────────────────────────────────────────────────
rev_series = df[TARGET].dropna()

adf_result = adfuller(rev_series)
print(f"\nADF Stationarity Test:")
print(f"  ADF Statistic : {adf_result[0]:.4f}")
print(f"  p-value       : {adf_result[1]:.4f}")
print(f"  Stationary    : {'YES' if adf_result[1] < 0.05 else 'NO (differencing needed)'}")

rev_diff = rev_series.diff().dropna()
adf_diff = adfuller(rev_diff)
print(f"\nADF on 1st-differenced series:")
print(f"  p-value       : {adf_diff[1]:.4f}")
print(f"  Stationary    : {' YES' if adf_diff[1] < 0.05 else ' NO'}")

fig, axes = plt.subplots(2, 2, figsize=(14, 7))
fig.suptitle("Step 2 — Stationarity & Autocorrelation Analysis", fontsize=14, fontweight="bold")

axes[0,0].plot(rev_series.index, rev_series.values, color=BLUE, lw=1.8)
axes[0,0].set_title(f"Original Series  (ADF p={adf_result[1]:.3f})", fontsize=11)
axes[0,0].set_ylabel("Revenue ($K)")

axes[0,1].plot(rev_diff.index, rev_diff.values, color=GREEN, lw=1.8)
axes[0,1].axhline(0, color=GREY, lw=1, ls="--")
axes[0,1].set_title(f"1st Difference  (ADF p={adf_diff[1]:.4f}   Stationary)", fontsize=11)
axes[0,1].set_ylabel("Δ Revenue ($K)")

plot_acf(rev_series, lags=24, ax=axes[1,0], color=BLUE, title="ACF — Original Series")
plot_pacf(rev_series, lags=24, ax=axes[1,1], color=PURPLE, title="PACF — Original Series", method="ywm")

plt.tight_layout()
plt.show()

# ─────────────────────────────────────────────────────────────────────────
# STEP 3 — Train all models
# ─────────────────────────────────────────────────────────────────────────
print("\n" + "-"*50)
print("STEP 3 — Training Models")
print("-"*50)

def metrics(y_true, y_pred, name=""):
    mae  = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2   = r2_score(y_true, y_pred)
    mape = np.mean(np.abs((y_true - y_pred) / (y_true + 1e-9))) * 100
    if name:
        print(f"\n  [{name}]")
        print(f"    MAE  : {mae:.2f}")
        print(f"    RMSE : {rmse:.2f}")
        print(f"    R²   : {r2:.4f}")
        print(f"    MAPE : {mape:.2f}%")
    return dict(MAE=mae, RMSE=rmse, R2=r2, MAPE=mape)

# --- Model A: Linear Regression ---
print("\n▶  Linear Regression")
lr = LinearRegression()
lr.fit(X_train_s, y_train)
pred_lr_train = lr.predict(X_train_s)
pred_lr_test  = lr.predict(X_test_s)
m_lr = metrics(y_test, pred_lr_test, "Linear Regression")

# --- Model B: Polynomial Regression (degree 2) ---
print("\n▶  Polynomial Regression (degree=2)")
poly_pipe = Pipeline([
    ("poly", PolynomialFeatures(degree=2, include_bias=False)),
    ("ridge", Ridge(alpha=1.0))
])
poly_pipe.fit(X_train_s, y_train)
pred_poly_test = poly_pipe.predict(X_test_s)
m_poly = metrics(y_test, pred_poly_test, "Polynomial Regression (deg 2)")

# --- Model C: Random Forest ---
print("\n▶  Random Forest Regressor")
rf = RandomForestRegressor(n_estimators=300, max_depth=6,
                           min_samples_split=3, random_state=42, n_jobs=-1)
rf.fit(X_train_s, y_train)
pred_rf_train = rf.predict(X_train_s)
pred_rf_test  = rf.predict(X_test_s)
m_rf = metrics(y_test, pred_rf_test, "Random Forest")

# --- Model D: Gradient Boosting ---
print("\n▶  Gradient Boosting Regressor")
gb = GradientBoostingRegressor(n_estimators=200, learning_rate=0.08,
                                max_depth=3, random_state=42)
gb.fit(X_train_s, y_train)
pred_gb_test = gb.predict(X_test_s)
m_gb = metrics(y_test, pred_gb_test, "Gradient Boosting")

# --- Model E: ARIMA ---
print("\n▶  ARIMA(1,1,1) × seasonal")
train_ts = df[TARGET].iloc[:split + (len(df) - len(df_clean))]
test_ts  = df[TARGET].iloc[split + (len(df) - len(df_clean)):]

arima_model  = ARIMA(train_ts, order=(1,1,1), seasonal_order=(1,1,0,12))
arima_fitted = arima_model.fit()
pred_arima   = arima_fitted.forecast(steps=len(test_ts))
m_arima = metrics(test_ts.values[:len(pred_arima)],
                  pred_arima.values[:len(test_ts)], "ARIMA(1,1,1)(1,1,0,12)")

# --- Model F: Holt-Winters ETS ---
print("\n▶  Holt-Winters Exponential Smoothing")
hw_model  = ExponentialSmoothing(train_ts,
                                  trend="add", seasonal="add",
                                  seasonal_periods=12)
hw_fitted = hw_model.fit(optimized=True)
pred_hw   = hw_fitted.forecast(len(test_ts))
m_hw = metrics(test_ts.values[:len(pred_hw)],
                pred_hw.values[:len(test_ts)], "Holt-Winters ETS")

# ─────────────────────────────────────────────────────────────────────────
# CHART 3 — Model comparison (bar chart of all metrics)
# ─────────────────────────────────────────────────────────────────────────
model_names = ["Linear\nRegression","Polynomial\nRegression",
               "Random\nForest","Gradient\nBoosting","ARIMA","Holt-Winters"]
all_metrics = [m_lr, m_poly, m_rf, m_gb, m_arima, m_hw]

fig, axes = plt.subplots(1, 4, figsize=(18, 5))
fig.suptitle("Step 3 — Model Performance Comparison (Test Set)",
             fontsize=14, fontweight="bold")

metric_defs = [
    ("MAE",  "Mean Absolute Error (lower=better)", False),
    ("RMSE", "Root Mean Squared Error (lower=better)", False),
    ("R2",   "R² Score (higher=better)", True),
    ("MAPE", "Mean Absolute % Error (lower=better)", False),
]
for ax, (key, label, higher_better) in zip(axes, metric_defs):
    vals = [m[key] for m in all_metrics]
    best_idx = np.argmax(vals) if higher_better else np.argmin(vals)
    colors = [GREEN if i == best_idx else BLUE for i in range(len(vals))]
    bars = ax.bar(model_names, vals, color=colors, edgecolor="white", width=0.6)
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(vals)*0.01,
                f"{v:.2f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_title(label, fontsize=10, fontweight="bold")
    ax.set_ylabel(key, fontsize=11)
    ax.tick_params(axis="x", labelsize=8)

# ★ best model indicator
axes[2].text(0.5, 1.04, "★ Green = Best model per metric",
             transform=axes[0].transAxes, fontsize=9,
             ha="center", color=GREEN, fontstyle="italic")
plt.tight_layout()
plt.show()

# Identify best ML model by RMSE
ml_rmses = {"Linear Regression": m_lr["RMSE"],
            "Polynomial Regression": m_poly["RMSE"],
            "Random Forest": m_rf["RMSE"],
            "Gradient Boosting": m_gb["RMSE"]}
best_ml_name = min(ml_rmses, key=ml_rmses.get)
print(f"\n  Best ML model: {best_ml_name}  (RMSE={ml_rmses[best_ml_name]:.2f})")

# ─────────────────────────────────────────────────────────────────────────
# CHART 4 — Actual vs Predicted (all ML models on test set)
# ─────────────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(2, 2, figsize=(15, 9))
fig.suptitle("Step 4 — Actual vs. Predicted (Test Period)",
             fontsize=14, fontweight="bold")

preds_ml = [
    ("Linear Regression",    pred_lr_test,   BLUE,   m_lr),
    ("Polynomial Regression",pred_poly_test, PURPLE, m_poly),
    ("Random Forest",        pred_rf_test,   GREEN,  m_rf),
    ("Gradient Boosting",    pred_gb_test,   CORAL,  m_gb),
]

for ax, (name, pred, col, m) in zip(axes.flat, preds_ml):
    ax.plot(dates_test, y_test,  "o-", color=DARK,   lw=2,   ms=5,  label="Actual",    alpha=0.85)
    ax.plot(dates_test, pred,    "s--",color=col,    lw=2,   ms=5,  label="Predicted", alpha=0.85)
    ax.fill_between(dates_test, y_test, pred, alpha=0.10, color=col)
    ax.set_title(f"{name}  |  R²={m['R2']:.3f}  RMSE={m['RMSE']:.1f}",
                 fontsize=10, fontweight="bold")
    ax.set_ylabel("Revenue ($K)", fontsize=10)
    ax.legend(fontsize=9)
    ax.xaxis.set_major_formatter(plt.matplotlib.dates.DateFormatter("%b\n%Y"))

plt.tight_layout()
plt.show()

# ─────────────────────────────────────────────────────────────────────────
# CHART 5 — Time-series models: ARIMA + Holt-Winters
# ─────────────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(2, 1, figsize=(14, 9))
fig.suptitle("Step 5 — Time-Series Models: ARIMA & Holt-Winters",
             fontsize=14, fontweight="bold")

for ax, (name, pred_ts, col, m) in zip(axes, [
    ("ARIMA(1,1,1)×(1,1,0,12)", pred_arima, AMBER, m_arima),
    ("Holt-Winters ETS (trend+seasonal)", pred_hw, PURPLE, m_hw),
]):
    ax.plot(train_ts.index, train_ts.values, color=BLUE,  lw=2.0, label="Train")
    ax.plot(test_ts.index,  test_ts.values,  color=DARK,  lw=2.0, label="Actual (test)")
    ax.plot(test_ts.index,  pred_ts.values,  color=col,   lw=2.2, ls="--", label=f"{name}")
    ax.fill_between(test_ts.index, test_ts.values, pred_ts.values,
                    alpha=0.13, color=col)
    ax.axvline(test_ts.index[0], color=GREY, lw=1.5, ls=":", alpha=0.8)
    ax.text(test_ts.index[0], ax.get_ylim()[0],
            " ◀ train | test ▶", fontsize=9, color=GREY, va="bottom")
    ax.set_title(f"{name}  |  MAE={m['MAE']:.1f}  RMSE={m['RMSE']:.1f}  R²={m['R2']:.3f}",
                 fontsize=11, fontweight="bold")
    ax.set_ylabel("Revenue ($K)"); ax.legend(fontsize=10)

plt.tight_layout()
plt.show()

# ─────────────────────────────────────────────────────────────────────────
# CHART 6 — Residuals analysis (best ML model + ARIMA)
# ─────────────────────────────────────────────────────────────────────────
best_pred = pred_gb_test if best_ml_name == "Gradient Boosting" else \
            pred_rf_test if best_ml_name == "Random Forest" else \
            pred_poly_test if "Poly" in best_ml_name else pred_lr_test

resid_ml    = y_test - best_pred
resid_arima = test_ts.values[:len(pred_arima)] - pred_arima.values[:len(test_ts)]

fig, axes = plt.subplots(2, 3, figsize=(16, 8))
fig.suptitle("Step 6 — Residual Analysis", fontsize=14, fontweight="bold")

for row, (name, resid, col) in enumerate([
    (best_ml_name, resid_ml, CORAL),
    ("ARIMA", resid_arima, AMBER)
]):
    axes[row,0].plot(dates_test[:len(resid)], resid, "o-", color=col, ms=5, lw=1.5)
    axes[row,0].axhline(0, color=GREY, lw=1.5, ls="--")
    axes[row,0].set_title(f"{name} — Residuals over time", fontsize=10)
    axes[row,0].set_ylabel("Residual ($K)")

    axes[row,1].hist(resid, bins=10, color=col, edgecolor="white", alpha=0.85)
    axes[row,1].axvline(0, color=GREY, lw=1.5, ls="--")
    axes[row,1].set_title(f"{name} — Residual Distribution", fontsize=10)
    axes[row,1].set_xlabel("Residual ($K)")

    axes[row,2].scatter(best_pred[:len(resid)] if row==0 else pred_arima.values[:len(resid)],
                        resid, color=col, alpha=0.7, s=50, edgecolors="white")
    axes[row,2].axhline(0, color=GREY, lw=1.5, ls="--")
    axes[row,2].set_title(f"{name} — Fitted vs Residual", fontsize=10)
    axes[row,2].set_xlabel("Fitted Value ($K)"); axes[row,2].set_ylabel("Residual ($K)")

plt.tight_layout()
plt.show()

# ─────────────────────────────────────────────────────────────────────────
# CHART 7 — Feature importance (Random Forest + permutation)
# ─────────────────────────────────────────────────────────────────────────
fi = rf.feature_importances_
perm_result = permutation_importance(rf, X_test_s, y_test, n_repeats=15,
                                      random_state=42, n_jobs=-1)
perm_fi = perm_result.importances_mean

feat_df = pd.DataFrame({
    "feature":    FEATURE_COLS,
    "rf_importance": fi,
    "perm_importance": np.maximum(perm_fi, 0),
}).sort_values("rf_importance", ascending=True)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
fig.suptitle("Step 7 — Feature Importance", fontsize=14, fontweight="bold")

ax1.barh(feat_df["feature"], feat_df["rf_importance"],
         color=BLUE, edgecolor="white")
ax1.set_title("Random Forest — Gini Importance", fontsize=11)
ax1.set_xlabel("Importance Score")

ax2.barh(feat_df["feature"], feat_df["perm_importance"],
         color=GREEN, edgecolor="white")
ax2.set_title("Permutation Importance (Model-Agnostic)", fontsize=11)
ax2.set_xlabel("Mean Decrease in R²")

plt.tight_layout()
plt.show()

print("\nTop 5 features (Random Forest):")
for _, row in feat_df.sort_values("rf_importance", ascending=False).head(5).iterrows():
    print(f"  {row['feature']:<20} {row['rf_importance']:.4f}")

# ─────────────────────────────────────────────────────────────────────────
# CHART 8 — Cross-validation (TimeSeriesSplit)
# ─────────────────────────────────────────────────────────────────────────
print("\n--- TimeSeriesSplit Cross-Validation ---")
tscv = TimeSeriesSplit(n_splits=5)

cv_scores = {}
for name, model in [("Linear Regression", lr),
                    ("Random Forest", rf),
                    ("Gradient Boosting", gb)]:
    scores = cross_val_score(model, scaler.fit_transform(X), y,
                             cv=tscv, scoring="neg_root_mean_squared_error")
    cv_scores[name] = -scores
    print(f"  {name:<25} CV RMSE: {(-scores).mean():.2f} ± {(-scores).std():.2f}")

fig, ax = plt.subplots(figsize=(11, 5))
fig.suptitle("Step 8 — TimeSeriesSplit Cross-Validation (5 folds)",
             fontsize=14, fontweight="bold")

x_pos   = np.arange(5)
offsets = [-0.25, 0, 0.25]
colors  = [BLUE, GREEN, CORAL]
for i, (name, scores) in enumerate(cv_scores.items()):
    ax.bar(x_pos + offsets[i], scores, 0.23,
           label=name, color=colors[i], edgecolor="white")
    for j, s in enumerate(scores):
        ax.text(x_pos[j] + offsets[i], s + 0.3,
                f"{s:.1f}", ha="center", fontsize=7.5)

ax.set_xticks(x_pos)
ax.set_xticklabels([f"Fold {i+1}" for i in range(5)], fontsize=11)
ax.set_ylabel("RMSE ($K)", fontsize=12)
ax.legend(fontsize=10)
plt.tight_layout()
plt.show()

# ─────────────────────────────────────────────────────────────────────────
# STEP 4 — Build future dates & forecast all features
# ─────────────────────────────────────────────────────────────────────────
print(f"\n--- Forecasting {FORECAST_MONTHS} months ahead ---")

last_date   = df.index[-1]
future_dates = pd.date_range(last_date + pd.offsets.MonthBegin(),
                              periods=FORECAST_MONTHS, freq="MS")

# Forecast supporting features (simple trend + seasonal extrapolation)
t_future = np.arange(len(df), len(df) + FORECAST_MONTHS)
def extrap(series, t_hist, t_fut):
    m, b = np.polyfit(t_hist, series, 1)
    trend = m * t_fut + b
    seasonal_comp = series[-12:].values if len(series) >= 12 else np.zeros(len(t_fut))
    return trend + np.tile(seasonal_comp, int(np.ceil(len(t_fut)/12)))[:len(t_fut)]

t_hist   = df_clean["t"].values
mk_fut   = extrap(df_clean["marketing_k"], t_hist, t_future)
tr_fut   = extrap(df_clean["traffic_k"],   t_hist, t_future)
sat_fut  = np.clip(extrap(df_clean["satisfaction"], t_hist, t_future), 1, 5)

# Recursive multi-step forecast using best ML model (GB)
best_model = gb

history_rev = list(df[TARGET].values)
preds_future_ml = []

for i in range(FORECAST_MONTHS):
    t_i    = len(df) + i
    month_i = future_dates[i].month
    row = np.array([[
        t_i,
        np.sin(2*np.pi*month_i/12),
        np.cos(2*np.pi*month_i/12),
        mk_fut[i], tr_fut[i], sat_fut[i],
        history_rev[-1],
        history_rev[-2],
        history_rev[-3],
        np.mean(history_rev[-3:]),
        mk_fut[i-1] if i > 0 else df_clean["marketing_lag1"].values[-1]
    ]])
    row_s = scaler.transform(row)
    pred  = best_model.predict(row_s)[0]
    preds_future_ml.append(pred)
    history_rev.append(pred)

# ARIMA + HW future forecasts
arima_full  = ARIMA(df[TARGET], order=(1,1,1), seasonal_order=(1,1,0,12))
arima_ff    = arima_full.fit()
pred_arima_future = arima_ff.forecast(steps=FORECAST_MONTHS)

hw_full   = ExponentialSmoothing(df[TARGET], trend="add",
                                  seasonal="add", seasonal_periods=12)
hw_ff     = hw_full.fit(optimized=True)
pred_hw_future = hw_ff.forecast(FORECAST_MONTHS)

# Ensemble: average of best-3
ensemble_future = np.mean([
    np.array(preds_future_ml),
    pred_arima_future.values,
    pred_hw_future.values
], axis=0)

print(f"\n{'Date':<15} {'GB ($K)':>10} {'ARIMA ($K)':>12} {'HW ($K)':>10} {'Ensemble ($K)':>14}")
print("-"*55)
for d, gb_p, ar_p, hw_p, en_p in zip(
        future_dates, preds_future_ml,
        pred_arima_future.values, pred_hw_future.values, ensemble_future):
    print(f"{str(d.date()):<15} {gb_p:>10.1f} {ar_p:>12.1f} {hw_p:>10.1f} {en_p:>14.1f}")

# ─────────────────────────────────────────────────────────────────────────
# CHART 9 — Main forecast chart (full history + all model forecasts)
# ─────────────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(16, 7))
fig.suptitle(f"Step 9 — {FORECAST_MONTHS}-Month Revenue Forecast  "
             f"(Jan 2024 – Jun 2024)", fontsize=14, fontweight="bold")

# Historical
ax.fill_between(df.index, df[TARGET], alpha=0.10, color=BLUE)
ax.plot(df.index, df[TARGET], color=BLUE, lw=2.2, label="Historical Revenue", zorder=5)

# Forecasts
ax.plot(future_dates, preds_future_ml,    "o--", color=GREEN,  lw=2.2, ms=7,
        markerfacecolor="white", markeredgewidth=2, label="Gradient Boosting")
ax.plot(future_dates, pred_arima_future.values, "s--", color=AMBER, lw=2.2, ms=7,
        markerfacecolor="white", markeredgewidth=2, label="ARIMA(1,1,1)")
ax.plot(future_dates, pred_hw_future.values,    "^--", color=PURPLE, lw=2.2, ms=7,
        markerfacecolor="white", markeredgewidth=2, label="Holt-Winters ETS")
ax.plot(future_dates, ensemble_future,    "D-",  color=RED,    lw=2.8, ms=8,
        markerfacecolor=RED, label="Ensemble (avg)", zorder=10)

# Uncertainty band (±1 std of the 3 forecasts)
unc = np.std([preds_future_ml, pred_arima_future.values, pred_hw_future.values], axis=0)
ax.fill_between(future_dates,
                ensemble_future - 1.5*unc,
                ensemble_future + 1.5*unc,
                alpha=0.15, color=RED, label="Uncertainty band (±1.5σ)")

# Vertical divider
ax.axvline(df.index[-1] + pd.Timedelta(days=15), color=GREY, lw=1.8,
           ls=":", alpha=0.9)
ax.text(df.index[-1] + pd.Timedelta(days=20),
        df[TARGET].max() * 0.95,
        "FORECAST →", color=GREY, fontsize=10, fontstyle="italic")

ax.set_ylabel("Revenue ($K)", fontsize=12)
ax.set_xlabel("Date", fontsize=12)
ax.legend(fontsize=10, framealpha=0.95, loc="upper left")
ax.xaxis.set_major_formatter(plt.matplotlib.dates.DateFormatter("%b %Y"))
plt.tight_layout()
plt.show()

# ─────────────────────────────────────────────────────────────────────────
# CHART 10 — Forecast close-up + confidence interval
# ─────────────────────────────────────────────────────────────────────────
# Show last 12 months + 6-month forecast
window_start = df.index[-12]
hist_window  = df[TARGET][df.index >= window_start]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
fig.suptitle("Step 10 — Forecast Close-Up & Scenario Analysis",
             fontsize=14, fontweight="bold")

# Left: close-up
ax1.plot(hist_window.index, hist_window.values,
         "o-", color=BLUE, lw=2.2, ms=6, label="Actual (last 12 months)")
ax1.plot(future_dates, ensemble_future,
         "D-", color=RED, lw=2.5, ms=8, label="Ensemble Forecast")
ax1.fill_between(future_dates,
                 ensemble_future - 1.5*unc,
                 ensemble_future + 1.5*unc,
                 alpha=0.18, color=RED, label="±1.5σ band")

for d, v in zip(future_dates, ensemble_future):
    ax1.annotate(f"${v:.0f}K",
                 xy=(d, v), xytext=(0, 12), textcoords="offset points",
                 fontsize=9, color=RED, fontweight="bold", ha="center")

ax1.axvline(df.index[-1] + pd.Timedelta(days=15),
            color=GREY, lw=1.5, ls=":", alpha=0.8)
ax1.set_ylabel("Revenue ($K)", fontsize=12)
ax1.set_title("6-Month Ensemble Forecast", fontsize=12)
ax1.legend(fontsize=10)
ax1.xaxis.set_major_formatter(plt.matplotlib.dates.DateFormatter("%b\n%Y"))

# Right: scenario (optimistic / base / pessimistic)
optimistic   = ensemble_future * 1.08
pessimistic  = ensemble_future * 0.92
ax2.plot(future_dates, optimistic,  "^-", color=GREEN, lw=2, ms=6, label="Optimistic (+8%)")
ax2.plot(future_dates, ensemble_future, "D-", color=RED,   lw=2.5, ms=7, label="Base Case")
ax2.plot(future_dates, pessimistic, "v-", color=AMBER, lw=2, ms=6, label="Pessimistic (-8%)")
ax2.fill_between(future_dates, pessimistic, optimistic,
                 alpha=0.12, color=GREY)
ax2.set_ylabel("Revenue ($K)", fontsize=12)
ax2.set_title("Scenario Analysis (Optimistic / Base / Pessimistic)", fontsize=12)
ax2.legend(fontsize=10)
ax2.xaxis.set_major_formatter(plt.matplotlib.dates.DateFormatter("%b\n%Y"))

plt.tight_layout()
plt.show()

# ─────────────────────────────────────────────────────────────────────────
# CHART 11 — Learning curves (train vs test RMSE vs training size)
# ─────────────────────────────────────────────────────────────────────────
train_sizes = range(10, len(X_train_s) + 1, 2)
train_rmses, test_rmses = [], []

for sz in train_sizes:
    rf_lc = RandomForestRegressor(n_estimators=100, random_state=42)
    rf_lc.fit(X_train_s[:sz], y_train[:sz])
    train_rmses.append(np.sqrt(mean_squared_error(y_train[:sz], rf_lc.predict(X_train_s[:sz]))))
    test_rmses.append(np.sqrt(mean_squared_error(y_test, rf_lc.predict(X_test_s))))

fig, ax = plt.subplots(figsize=(11, 5))
fig.suptitle("Step 11 — Learning Curves (Random Forest)",
             fontsize=14, fontweight="bold")
ax.plot(list(train_sizes), train_rmses, color=BLUE,  lw=2.2, label="Train RMSE")
ax.plot(list(train_sizes), test_rmses,  color=CORAL, lw=2.2, label="Test RMSE")
ax.fill_between(list(train_sizes), train_rmses, test_rmses, alpha=0.10, color=GREY)
ax.set_xlabel("Training Set Size (samples)", fontsize=12)
ax.set_ylabel("RMSE ($K)", fontsize=12)
ax.legend(fontsize=11)
plt.tight_layout()
plt.show()

# ─────────────────────────────────────────────────────────────────────────
# CHART 12 — Final summary dashboard
# ─────────────────────────────────────────────────────────────────────────
fig = plt.figure(figsize=(16, 9))
fig.suptitle("Step 12 — Predictive Analytics Summary Dashboard",
             fontsize=15, fontweight="bold")
gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.42, wspace=0.35)

# (a) Full history + ensemble forecast
ax_main = fig.add_subplot(gs[0, :2])
ax_main.fill_between(df.index, df[TARGET], alpha=0.12, color=BLUE)
ax_main.plot(df.index, df[TARGET], color=BLUE, lw=2, label="Historical")
ax_main.plot(future_dates, ensemble_future, "D-", color=RED, lw=2.5, ms=7, label="Forecast")
ax_main.fill_between(future_dates,
                     ensemble_future - 1.5*unc,
                     ensemble_future + 1.5*unc,
                     alpha=0.15, color=RED)
ax_main.axvline(df.index[-1] + pd.Timedelta(days=15),
                color=GREY, lw=1.5, ls=":")
ax_main.set_title("Revenue History + 6-Month Forecast", fontsize=11)
ax_main.set_ylabel("Revenue ($K)")
ax_main.legend(fontsize=9)

# (b) Model RMSE comparison
ax_rmse = fig.add_subplot(gs[0, 2])
rmse_vals = [m["RMSE"] for m in [m_lr, m_poly, m_rf, m_gb, m_arima, m_hw]]
short_names = ["LR","Poly","RF","GB","ARIMA","HW"]
bar_colors = [GREEN if v == min(rmse_vals) else BLUE for v in rmse_vals]
ax_rmse.bar(short_names, rmse_vals, color=bar_colors, edgecolor="white")
ax_rmse.set_title("Model RMSE (Test Set)", fontsize=11)
ax_rmse.set_ylabel("RMSE ($K)")
for i, v in enumerate(rmse_vals):
    ax_rmse.text(i, v + 0.2, f"{v:.1f}", ha="center", fontsize=8.5, fontweight="bold")

# (c) Forecast table
ax_tbl = fig.add_subplot(gs[1, :2])
ax_tbl.axis("off")
tbl_data = [[str(d.date()),
             f"${g:.1f}K", f"${a:.1f}K",
             f"${h:.1f}K", f"${e:.1f}K"]
            for d, g, a, h, e in zip(future_dates, preds_future_ml,
                                      pred_arima_future.values,
                                      pred_hw_future.values, ensemble_future)]
tbl = ax_tbl.table(
    cellText=tbl_data,
    colLabels=["Month","Grad. Boost","ARIMA","Holt-Winters","Ensemble"],
    cellLoc="center", loc="center", bbox=[0,0,1,1]
)
tbl.auto_set_font_size(False); tbl.set_fontsize(10)
for j in range(5):
    tbl[0,j].set_facecolor(DARK); tbl[0,j].set_text_props(color="white", fontweight="bold")
for i in range(len(tbl_data)):
    for j in range(5):
        tbl[i+1,j].set_facecolor("#F8FAFC" if i%2==0 else "white")
    tbl[i+1,4].set_text_props(fontweight="bold", color=RED)
ax_tbl.set_title("6-Month Forecast by Model", fontsize=11, fontweight="bold", pad=8)

# (d) Month-over-month growth forecast
ax_growth = fig.add_subplot(gs[1, 2])
mom_growth = np.diff(np.append([df[TARGET].iloc[-1]], ensemble_future)) / \
             np.append([df[TARGET].iloc[-1]], ensemble_future[:-1]) * 100
growth_colors = [GREEN if g >= 0 else RED for g in mom_growth]
ax_growth.bar([d.strftime("%b") for d in future_dates], mom_growth,
              color=growth_colors, edgecolor="white")
ax_growth.axhline(0, color=GREY, lw=1.2)
ax_growth.set_title("Forecast MoM Growth (%)", fontsize=11)
ax_growth.set_ylabel("%")
for i, v in enumerate(mom_growth):
    ax_growth.text(i, v + (0.1 if v >= 0 else -0.3),
                   f"{v:.1f}%", ha="center", fontsize=9, fontweight="bold")

plt.show()

# ─────────────────────────────────────────────────────────────────────────
# STEP 5 — Final terminal report + save outputs
# ─────────────────────────────────────────────────────────────────────────
print("\n" + "="*65)
print("  FINAL REPORT — MODEL EVALUATION SUMMARY")
print("="*65)
header = f"  {'Model':<28} {'MAE':>7} {'RMSE':>7} {'R²':>8} {'MAPE':>8}"
print(header)
print("  " + "-"*(len(header)-2))
for name, m in zip(model_names, all_metrics):
    clean = name.replace("\n"," ")
    print(f"  {clean:<28} {m['MAE']:>7.2f} {m['RMSE']:>7.2f} {m['R2']:>8.4f} {m['MAPE']:>7.2f}%")

print(f"\n   Best model by RMSE : {best_ml_name}")

print(f"\n{'='*65}")
print(f"  6-MONTH ENSEMBLE FORECAST  ({future_dates[0].date()} → {future_dates[-1].date()})")
print(f"{'='*65}")
for d, v, lo, hi in zip(future_dates, ensemble_future,
                          ensemble_future - 1.5*unc,
                          ensemble_future + 1.5*unc):
    print(f"  {d.strftime('%b %Y'):<12}  ${v:>7.1f}K    [${lo:>6.1f}K – ${hi:>6.1f}K]")

total_forecast = ensemble_future.sum()
print(f"\n  Total 6-month forecast : ${total_forecast:,.0f}K")
print(f"  vs last 6 months actual: ${df[TARGET].tail(6).sum():,.0f}K")

# ── Save outputs ──────────────────────────────────────────
out = os.path.join(os.path.dirname(__file__), "outputs")
os.makedirs(out, exist_ok=True)

forecast_df = pd.DataFrame({
    "date":           future_dates,
    "gb_forecast":    preds_future_ml,
    "arima_forecast": pred_arima_future.values,
    "hw_forecast":    pred_hw_future.values,
    "ensemble":       ensemble_future,
    "lower_bound":    ensemble_future - 1.5*unc,
    "upper_bound":    ensemble_future + 1.5*unc,
})
forecast_df.to_csv(os.path.join(out, "forecast.csv"), index=False)

perf_df = pd.DataFrame(all_metrics, index=[n.replace("\n"," ") for n in model_names])
perf_df.to_csv(os.path.join(out, "model_performance.csv"))

df_clean.to_csv(os.path.join(out, "historical_features.csv"))

print(f"\n  outputs/forecast.csv")
print(f" outputs/model_performance.csv")
print(f" outputs/historical_features.csv")
print("\nDone! All 12 charts displayed. Close any remaining windows to exit.\n")
