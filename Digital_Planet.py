
import pandas as pd
import wbdata
from datetime import datetime
# Assess to the data I need from world bank
INDICATORS = {
    "IT.CEL.SETS.P2": "mobile_subs_per100",          # Mobile cellular subscriptions (per 100 people)
    "SE.SEC.ENRR": "secondary_enrollment_pct",       # School enrollment, secondary (% gross)
    "GB.XPD.RSDV.GD.ZS": "rd_gdp_pct",               # Research and development expenditure (% of GDP)
    "GE.EST": "government_effectiveness",            # Government effectiveness (WGI)
}

def fetch_country(iso3: str) -> pd.DataFrame:
    df = wbdata.get_dataframe(INDICATORS, country=iso3).reset_index()

    df = df.rename(columns={"date": "year"})
    df["year"] = df["year"].astype(int)
    df = df[df["year"].between(2008, 2023)]
    df = df.sort_values("year")
    df = df.drop(columns=["country"], errors="ignore").reset_index(drop=True)

    return df
# Select countries
wb_tha = fetch_country("THA")
wb_egy = fetch_country("EGY")


# %% merge data
import pandas as pd
# get the response variables
dei_path = "/Users/vivien/Desktop/MSSP/job/test/Digital-Evolution-Overall.csv"
dei = pd.read_csv(dei_path, header=1)
dei = dei[
    (dei["ISO3C"].isin(["THA", "EGY"])) &
    (dei["Year"] >= 2008)
].copy()
dei = dei[[
    "ISO3C",
    "Year",
    "Digital Evolution Score",
    "Digital Evolution Momentum"
]]

dei = dei.rename(columns={
    "Year": "year",
    "Digital Evolution Score": "digital_evolution_score",
    "Digital Evolution Momentum": "digital_evolution_momentum"
})

dei_tha = dei[dei["ISO3C"] == "THA"].drop(columns="ISO3C")
dei_egy = dei[dei["ISO3C"] == "EGY"].drop(columns="ISO3C")

df_tha_y = wb_tha.merge(dei_tha, on="year", how="left")
df_egy_y = wb_egy.merge(dei_egy, on="year", how="left")


# %% data cleaning
# interpolation for missing values
df_tha_y["rd_gdp_pct"] = df_tha_y["rd_gdp_pct"].interpolate(limit_direction="both")
df_egy_y["rd_gdp_pct"] = df_egy_y["rd_gdp_pct"].interpolate(limit_direction="both")
df_egy_y["secondary_enrollment_pct"] = (df_egy_y["secondary_enrollment_pct"].interpolate(limit_direction="both"))
# check outliers (boxplots)
import seaborn as sns
import matplotlib.pyplot as plt

num_cols = df_tha_y.select_dtypes("number").columns

for c in num_cols:
    plt.figure(figsize=(3,2))
    sns.boxplot(x=df_tha_y[c])
    plt.title(f"THA - {c}")
    plt.show()
    
for c in num_cols:
    plt.figure(figsize=(3,2))
    sns.boxplot(x=df_egy_y[c])
    plt.title(f"EGY - {c}")
    plt.show()
# log transformation
import numpy as np

def apply_transformations(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    # log1p: per-100 subscriptions can be 0, so use log1p for safety
    df["log_mobile_subs"] = np.log1p(df["mobile_subs_per100"])
    return df

df_tha_y = apply_transformations(df_tha_y)
df_egy_y = apply_transformations(df_egy_y)

# Add country label
df_tha_y["country"] = "THA"
df_egy_y["country"] = "EGY"

panel_df = pd.concat([df_tha_y, df_egy_y], ignore_index=True)
panel_df = panel_df.sort_values(["country", "year"]).reset_index(drop=True)
# Create dummy (THA = 1, EGY = 0)
panel_df["thai_dummy"] = (panel_df["country"] == "THA").astype(int)


# %%
# check multicollinearity
import pandas as pd
from statsmodels.stats.outliers_influence import variance_inflation_factor

X_cols = [
    "log_mobile_subs",
    "secondary_enrollment_pct",
    "rd_gdp_pct",
    "government_effectiveness",
    "thai_dummy"
]

X = panel_df[X_cols].copy()

vif_df = pd.DataFrame()
vif_df["variable"] = X.columns
vif_df["VIF"] = [
    variance_inflation_factor(X.values, i)
    for i in range(X.shape[1])
]

print(vif_df.sort_values("VIF", ascending=False))

# %%
# Ridge Regression
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, mean_absolute_error

y_col = "digital_evolution_score"
panel_model = panel_df.copy()

# Train/Test split by time (2019）
train_end_year = 2019  

train_df = panel_model[panel_model["year"] <= train_end_year].copy()
test_df  = panel_model[panel_model["year"] >  train_end_year].copy()

X_train = train_df[X_cols]
y_train = train_df[y_col]
X_test  = test_df[X_cols]
y_test  = test_df[y_col]

print("Train rows:", train_df.shape[0], " Test rows:", test_df.shape[0])
# CV by YEAR to choose alpha
def year_based_folds(df, min_train_years=6, val_years=2):
    years = np.array(sorted(df["year"].unique()))
    folds = []
    for end in range(min_train_years, len(years) - val_years + 1):
        tr_years = years[:end]
        va_years = years[end:end + val_years]

        tr_idx = df.index[df["year"].isin(tr_years)]
        va_idx = df.index[df["year"].isin(va_years)]
        folds.append((tr_idx, va_idx))
    return folds

def cv_rmse_for_alpha(df, alpha, folds, X_cols, y_col):
    rmses = []
    for tr_idx, va_idx in folds:
        tr = df.loc[tr_idx]
        va = df.loc[va_idx]

        model = make_pipeline(
            StandardScaler(),
            Ridge(alpha=alpha, random_state=0)
        )
        model.fit(tr[X_cols], tr[y_col])
        pred = model.predict(va[X_cols])
        rmse = mean_squared_error(va[y_col], pred, squared=False)
        rmses.append(rmse)
    return float(np.mean(rmses))

alphas = [0.01, 0.1, 1, 10, 100, 1000]
folds = year_based_folds(train_df, min_train_years=6, val_years=2)

cv_results = []
for a in alphas:
    cv_results.append((a, cv_rmse_for_alpha(train_df, a, folds, X_cols, y_col)))

cv_results = sorted(cv_results, key=lambda x: x[1])
best_alpha, best_cv_rmse = cv_results[0]

print("\nCV results (alpha, mean RMSE):")
for a, rmse in cv_results:
    print(f"alpha={a:<7}  RMSE={rmse:.4f}")
print(f"\nBest alpha = {best_alpha} (CV RMSE = {best_cv_rmse:.4f})")

# Fit Ridge with the best alpha on TRAIN, evaluate on TEST
ridge_best = make_pipeline(
    StandardScaler(),
    Ridge(alpha=best_alpha, random_state=0)
)
ridge_best.fit(X_train, y_train)

test_pred = ridge_best.predict(X_test)
test_rmse = mean_squared_error(y_test, test_pred, squared=False)
test_mae  = mean_absolute_error(y_test, test_pred)

print(f"\nTest RMSE = {test_rmse:.4f}")
print(f"Test MAE  = {test_mae:.4f}")

# 6) Output (back-transformed to original X scale)
scaler = ridge_best.named_steps["standardscaler"]
ridge  = ridge_best.named_steps["ridge"]

coef_std = ridge.coef_
intercept_std = ridge.intercept_
mu = scaler.mean_
sd = scaler.scale_

coef_orig = coef_std / sd
intercept_orig = intercept_std - np.sum(coef_std * mu / sd)

coef_table = pd.DataFrame({
    "variable": X_cols,
    "coef_standardized": coef_std,
    "coef_original_scale": coef_orig
}).sort_values("coef_original_scale", key=lambda s: np.abs(s), ascending=False)

print("\nCoefficient table (best alpha):")
print(coef_table)
# Forecast next 3 years using AR(1) extrapolation for X
# I fit AR(1) with intercept: x_t = c + phi*x_{t-1} + e_t
def ar1_forecast_with_intercept(series, steps=3):
    s = pd.Series(series).dropna().astype(float).values
    if len(s) < 4:
        return np.repeat(s[-1], steps)

    x_prev = s[:-1]
    x_now  = s[1:]
    X = np.column_stack([np.ones(len(x_prev)), x_prev])
    c, phi = np.linalg.lstsq(X, x_now, rcond=None)[0]

    forecasts = []
    last = s[-1]
    for _ in range(steps):
        nxt = c + phi * last
        forecasts.append(nxt)
        last = nxt
    return np.array(forecasts, dtype=float)

def clip_feature(name, arr):
    arr = np.array(arr, dtype=float)
    if name in [ "urban_pop_pct"]:
        arr = np.clip(arr, 0, 100)
    if name == "secondary_enrollment_pct":
        arr = np.clip(arr, 0, None)
    if name == "rd_gdp_pct":
        arr = np.clip(arr, 0, None)

    return arr

last_year = int(panel_model["year"].max())  
future_years = [last_year + 1, last_year + 2, last_year + 3]  # next 3 years

future_rows = []
for ctry in sorted(panel_model["country"].unique()):
    df_c = panel_model[panel_model["country"] == ctry].sort_values("year").copy()

    future_dict = {"country": ctry, "year": future_years}

    for feat in X_cols:
        if feat == "thai_dummy":
            future_dict[feat] = [1 if ctry == "THA" else 0] * len(future_years)
        else:
            f = ar1_forecast_with_intercept(df_c[feat], steps=len(future_years))
            f = clip_feature(feat, f)
            future_dict[feat] = f

    future_df_c = pd.DataFrame(future_dict)
    future_rows.append(future_df_c)

future_X_df = pd.concat(future_rows, ignore_index=True)
ridge_final = make_pipeline(
    StandardScaler(),
    Ridge(alpha=best_alpha, random_state=0)
)
ridge_final.fit(panel_model[X_cols], panel_model[y_col])

future_X_df["y_forecast"] = ridge_final.predict(future_X_df[X_cols])
future_X_df_ridge = future_X_df.copy()
print("\nFuture 3-year forecasts:")
print(future_X_df[["country", "year", "y_forecast"]])
# Forecast trajectories plots (per country)
panel_model = panel_model.copy()
panel_model["y_fitted_all"] = ridge_final.predict(panel_model[X_cols])
# Add test predictions from ridge_best 
test_df = test_df.copy()
test_df["y_pred_test"] = ridge_best.predict(test_df[X_cols])

def plot_country_trajectory(ctry):
    d_hist = panel_model[panel_model["country"] == ctry].sort_values("year")
    d_test = test_df[test_df["country"] == ctry].sort_values("year")
    d_fut  = future_X_df[future_X_df["country"] == ctry].sort_values("year")

    plt.figure(figsize=(9, 4))

    plt.plot(d_hist["year"], d_hist[y_col], marker="o", label="Actual")
    plt.plot(d_hist["year"], d_hist["y_fitted_all"], linestyle="--", marker="o", label="Ridge fitted (all data)")

    if len(d_test) > 0:
        plt.plot(d_test["year"], d_test["y_pred_test"], linestyle="--", marker="o", label="Ridge predicted (test)")

    # Future forecast
    plt.plot(d_fut["year"], d_fut["y_forecast"], marker="o", label="Forecast (next 3 yrs)")

    plt.axvline(train_end_year + 0.5, linestyle=":", label="Train/Test split")
    plt.title(f"{ctry}: Digital Evolution Score Trajectory (Ridge, alpha={best_alpha})")
    plt.xlabel("Year")
    plt.ylabel("Digital Evolution Score")
    plt.legend()
    plt.tight_layout()
    plt.show()

plot_country_trajectory("THA")
plot_country_trajectory("EGY")


# %%
#random forest
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error

y_col = "digital_evolution_score"

X_cols = [
    "log_mobile_subs",
    "secondary_enrollment_pct",
    "rd_gdp_pct",
    "government_effectiveness",
    "thai_dummy",
]

train_end_year = 2019
forecast_years = [2024, 2025, 2026]

def year_based_folds(df, min_train_years=6, val_years=2):
    years = np.array(sorted(df["year"].unique()))
    folds = []
    for end in range(min_train_years, len(years) - val_years + 1):
        tr_years = years[:end]
        va_years = years[end:end + val_years]
        tr_idx = df.index[df["year"].isin(tr_years)]
        va_idx = df.index[df["year"].isin(va_years)]
        folds.append((tr_idx, va_idx))
    return folds


# AR(1) forecast helper
def ar1_forecast(series: pd.Series, steps: int = 3):
    s = series.dropna().astype(float)
    if len(s) == 0:
        return np.full(steps, np.nan)
    if len(s) < 4:
        return np.repeat(s.iloc[-1], steps)

    y = s.values
    y_lag, y_now = y[:-1], y[1:]
    X = np.column_stack([np.ones_like(y_lag), y_lag])
    a, b = np.linalg.lstsq(X, y_now, rcond=None)[0]

    preds, last = [], y[-1]
    for _ in range(steps):
        last = a + b * last
        preds.append(last)
    return np.array(preds)


def build_future_X(panel_model: pd.DataFrame, X_cols, years_future):
    rows = []
    for ctry, g in panel_model.groupby("country"):
        g = g.sort_values("year")

        fut = {"country": ctry, "year": years_future}
        for x in X_cols:
            if x == "thai_dummy":
                fut[x] = [1 if ctry == "THA" else 0] * len(years_future)
            else:
                fut[x] = ar1_forecast(g[x], steps=len(years_future)).tolist()

        rows.append(pd.DataFrame(fut))
    return pd.concat(rows, ignore_index=True)

def clean_rf_params(p: dict) -> dict:
    out = dict(p)
    out["n_estimators"] = int(out["n_estimators"])
    out["min_samples_leaf"] = int(out["min_samples_leaf"])

    md = out.get("max_depth", None)
    if md is None or (isinstance(md, float) and np.isnan(md)):
        out["max_depth"] = None
    else:
        out["max_depth"] = int(float(md))  # works for 3, 3.0, "3", "3.0"
    return out

panel_model = panel_df.copy()
panel_model = panel_model[["country", "year", y_col] + X_cols].dropna(subset=[y_col] + X_cols).copy()

train_df = panel_model[panel_model["year"] <= train_end_year].copy()
test_df  = panel_model[panel_model["year"] >  train_end_year].copy()

X_train, y_train = train_df[X_cols], train_df[y_col]
X_test,  y_test  = test_df[X_cols],  test_df[y_col]

print(f"Train rows: {len(train_df)}  Test rows: {len(test_df)}")

# Use CV for tuning RF hyperparams
folds = year_based_folds(train_df, min_train_years=6, val_years=2)

param_grid = [
    {"n_estimators": 300, "max_depth": 2,    "min_samples_leaf": 2},
    {"n_estimators": 300, "max_depth": 3,    "min_samples_leaf": 2},
    {"n_estimators": 500, "max_depth": 2,    "min_samples_leaf": 2},
    {"n_estimators": 500, "max_depth": 3,    "min_samples_leaf": 2},
    {"n_estimators": 500, "max_depth": None, "min_samples_leaf": 2},
]

cv_results = []
for params in param_grid:
    rmses = []
    for tr_idx, va_idx in folds:
        tr = train_df.loc[tr_idx]
        va = train_df.loc[va_idx]

        rf = RandomForestRegressor(
            random_state=0,
            n_estimators=params["n_estimators"],
            max_depth=params["max_depth"],
            min_samples_leaf=params["min_samples_leaf"],
        )
        rf.fit(tr[X_cols], tr[y_col])
        pred = rf.predict(va[X_cols])
        rmses.append(np.sqrt(mean_squared_error(va[y_col], pred)))

    cv_results.append({
        "n_estimators": params["n_estimators"],
        "max_depth": params["max_depth"],
        "min_samples_leaf": params["min_samples_leaf"],
        "cv_rmse_mean": float(np.mean(rmses)),
        "cv_rmse_std": float(np.std(rmses)),
    })

cv_df = pd.DataFrame(cv_results).sort_values("cv_rmse_mean").reset_index(drop=True)
print("\nCV results (RF):")
print(cv_df)

best_params = clean_rf_params(cv_df.iloc[0].to_dict())
print("\nBest params (cleaned):", best_params)
# Model fit
rf_best = RandomForestRegressor(
    random_state=0,
    n_estimators=best_params["n_estimators"],
    max_depth=best_params["max_depth"],
    min_samples_leaf=best_params["min_samples_leaf"],
)

rf_best.fit(X_train, y_train)
train_pred = rf_best.predict(X_train)
test_pred  = rf_best.predict(X_test)

print("\nRF Train RMSE:", np.sqrt(mean_squared_error(y_train, train_pred)))
print("RF Test  RMSE:", np.sqrt(mean_squared_error(y_test,  test_pred)))
print("RF Test  MAE :", mean_absolute_error(y_test, test_pred))

imp = pd.DataFrame({
    "variable": X_cols,
    "feature_importance": rf_best.feature_importances_
}).sort_values("feature_importance", ascending=False)

print("\nFeature importance table (RF, best params):")
print(imp)

rf_final = RandomForestRegressor(
    random_state=0,
    n_estimators=best_params["n_estimators"],
    max_depth=best_params["max_depth"],
    min_samples_leaf=best_params["min_samples_leaf"],
)

rf_final.fit(panel_model[X_cols], panel_model[y_col])
panel_model["y_fitted_all"] = rf_final.predict(panel_model[X_cols])


# Build future X (AR1) + forecast next 3 years
future_X_df_rf = build_future_X(panel_model, X_cols=X_cols, years_future=forecast_years)
future_X_df_rf = future_X_df_rf.dropna(subset=X_cols).copy()
future_X_df_rf["y_forecast"] = rf_final.predict(future_X_df_rf[X_cols])

print("\nFuture 3-year forecasts (RF):")
print( future_X_df_rf[["country", "year", "y_forecast"]].sort_values(["country", "year"]))

# 10) Plot trajectories per country
def plot_country_trajectory_rf(country_code: str):
    hist = panel_model[panel_model["country"] == country_code].sort_values("year").copy()
    fut  = future_X_df_rf[future_X_df_rf["country"] == country_code].sort_values("year").copy()

    hist_train = hist[hist["year"] <= train_end_year].copy()
    hist_test  = hist[hist["year"] >  train_end_year].copy()

    if len(hist_train) > 0:
        hist_train["y_fit_trainonly"] = rf_best.predict(hist_train[X_cols])
    if len(hist_test) > 0:
        hist_test["y_pred_test"] = rf_best.predict(hist_test[X_cols])

    plt.figure(figsize=(9, 4))
    plt.plot(hist["year"], hist[y_col], marker="o", label="Actual")
    plt.plot(hist["year"], hist["y_fitted_all"], linestyle="--", marker="o", label="RF fitted (all data)")

    if len(hist_train) > 0:
        plt.plot(hist_train["year"], hist_train["y_fit_trainonly"], linestyle=":", marker="o", label="RF fitted (train only)")
    if len(hist_test) > 0:
        plt.plot(hist_test["year"], hist_test["y_pred_test"], linestyle=":", marker="o", label="RF predicted (test)")

    plt.plot(fut["year"], fut["y_forecast"], marker="o", label="Forecast (next 3 yrs)")
    plt.axvline(train_end_year + 0.5, linestyle="--", label="Train/Test split")

    depth_txt = "None" if best_params["max_depth"] is None else str(best_params["max_depth"])
    plt.title(f"{country_code}: Digital Evolution Score (RF; n={best_params['n_estimators']}, depth={depth_txt}, leaf={best_params['min_samples_leaf']})")
    plt.xlabel("Year")
    plt.ylabel("Digital Evolution Score")
    plt.legend()
    plt.tight_layout()
    plt.show()


plot_country_trajectory_rf("THA")
plot_country_trajectory_rf("EGY")

# %%
# Policy simulation
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

RD_COL = "rd_gdp_pct"
policy_multiplier = 1.20   # +20%
years_future = [2024, 2025, 2026]

y_col = "digital_evolution_score"
X_cols = [
    "log_mobile_subs",
    "secondary_enrollment_pct",
    "rd_gdp_pct",
    "government_effectiveness",
    "thai_dummy",
]

ridge_final = ridge_best  

hist_df = panel_model[["country", "year", y_col] + X_cols].copy()

# baseline prediction (in-sample fitted)
hist_df["y_hat_baseline"] = ridge_final.predict(hist_df[X_cols])

# policy scenario: +20% R&D
hist_policy = hist_df.copy()
hist_policy[RD_COL] = hist_policy[RD_COL] * policy_multiplier
hist_df["y_hat_policy"] = ridge_final.predict(hist_policy[X_cols])

# delta (policy - baseline)
hist_df["delta_policy"] = hist_df["y_hat_policy"] - hist_df["y_hat_baseline"]

print("\nAverage effect by country (history period):")
print(hist_df.groupby("country")["delta_policy"].mean())

future_X_df = build_future_X(panel_model, X_cols=X_cols, years_future=years_future).copy()
future_X_df = future_X_df.dropna(subset=X_cols).copy()

# baseline future forecast
future_X_df["y_forecast_baseline"] = ridge_final.predict(future_X_df[X_cols])

# policy future forecast (+20% R&D)
future_policy = future_X_df.copy()
future_policy[RD_COL] = future_policy[RD_COL] * policy_multiplier
future_X_df["y_forecast_policy"] = ridge_final.predict(future_policy[X_cols])

future_X_df["delta_policy"] = future_X_df["y_forecast_policy"] - future_X_df["y_forecast_baseline"]

print("\nFuture 3-year effect by country:")
print(future_X_df.groupby("country")["delta_policy"].mean())

print("\nFuture forecasts (baseline vs policy):")
print(future_X_df[["country","year","y_forecast_baseline","y_forecast_policy","delta_policy"]]
      .sort_values(["country","year"]))

# Plot trajectories (THA & EGY)
def plot_policy_trajectory(country_code: str):
    h = hist_df[hist_df["country"] == country_code].sort_values("year").copy()
    f = future_X_df[future_X_df["country"] == country_code].sort_values("year").copy()

    plt.figure(figsize=(9, 4))

    # actual
    plt.plot(h["year"], h[y_col], marker="o", label="Actual")

    # fitted baseline vs policy (history)
    plt.plot(h["year"], h["y_hat_baseline"], linestyle="--", marker="o", label="Ridge fitted (baseline)")
    plt.plot(h["year"], h["y_hat_policy"], linestyle="--", marker="o", label="Ridge fitted (R&D +20%)")

    # forecast baseline vs policy (future)
    plt.plot(f["year"], f["y_forecast_baseline"], marker="o", label="Forecast baseline")
    plt.plot(f["year"], f["y_forecast_policy"], marker="o", label="Forecast (R&D +20%)")

    plt.axvline(2023.5, linestyle=":", label="Forecast start")
    plt.title(f"{country_code}: Policy simulation (R&D +20%)")
    plt.xlabel("Year")
    plt.ylabel("Digital Evolution Score")
    plt.legend()
    plt.tight_layout()
    plt.show()

plot_policy_trajectory("THA")
plot_policy_trajectory("EGY")
# %%
# Export final data
import numpy as np
import pandas as pd
# Historical data
final_df = panel_df.copy()
final_df["ridge_pred"] = np.nan
final_df["rf_pred"] = np.nan
# Future predictions from Ridge
ridge_future = future_X_df_ridge[["country", "year", "y_forecast"]].copy()
ridge_future = ridge_future.rename(columns={"y_forecast": "ridge_pred"})
# Future predictions from RF
rf_future = future_X_df_rf[["country", "year", "y_forecast"]].copy()
rf_future = rf_future.rename(columns={"y_forecast": "rf_pred"})
# Merge future predictions
future_pred = ridge_future.merge(rf_future, on=["country", "year"], how="outer")
hist_part = final_df[~final_df["year"].isin(future_pred["year"])].copy()
final_df = pd.concat([hist_part, future_pred], ignore_index=True)
final_df = final_df.sort_values(["country", "year"]).reset_index(drop=True)
final_df["ridge_pred"] = final_df["ridge_pred"].round(3)
final_df["rf_pred"] = final_df["rf_pred"].round(3)
# Export
final_df.to_csv("final_df.csv", index=False)
print("final_df.csv")
