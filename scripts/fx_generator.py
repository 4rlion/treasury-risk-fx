import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import matplotlib.pyplot as plt
import seaborn as sns

np.random.seed(42)

#Global Config
N_ROWS = 10000

ENTITIES = [
    "TechCorp",
    "AgriCo",
    "FinServe"
]

CURRENCIES = ["USD", "EUR", "JPY"]

BASE_CURRENCY = "PHP"

START_DATE = "2023-01-01"

SIMULATION_DAYS = 365

TARGET_HEDGE_RATIO = 0.70

MATURITY_BUCKETS = [
    "0-30d",
    "30-90d",
    "90-365d",
    "1Y+"
]

EXPOSURE_TYPES = [
    "transactional",
    "forecast",
    "translational"
]

# FX Model Params
FX_PARAMS = {
    "USD": {"mu": 0.02, "sigma": 0.05, "start": 55},
    "EUR": {"mu": 0.01, "sigma": 0.07, "start": 60},
    "JPY": {"mu": 0.015, "sigma": 0.06, "start": 0.40}
}

DOMESTIC_RATE = 0.05
FOREIGN_RATE = 0.02

# FX Market Sim
def simulate_fx_series(days, currency):

    params = FX_PARAMS[currency]

    mu = params["mu"]
    sigma = params["sigma"]
    s0 = params["start"]

    path = [s0]

    for _ in range(1, days):

        noise = np.random.normal()

        st = path[-1] * np.exp(
            (mu - 0.5 * sigma**2) * (1/365)
            + sigma * np.sqrt(1/365) * noise
        )

        path.append(st)

    return path

# FX Market Dataset Generation
dates = [
    datetime.strptime(START_DATE, "%Y-%m-%d") + timedelta(days=i)
    for i in range(SIMULATION_DAYS)
]

fx_data = []

for curr in CURRENCIES:

    series = simulate_fx_series(SIMULATION_DAYS, curr)

    df_temp = pd.DataFrame({
        "valuation_date": dates,
        "currency": curr,
        "spot_rate": series,
        "implied_volatility": FX_PARAMS[curr]["sigma"]
    })

    fx_data.append(df_temp)

rates_df = pd.concat(fx_data, ignore_index=True)

rates_df.head()

# Base Market Exposure Generation
rows = []

for date in dates:

    for entity in ENTITIES:

        for curr in CURRENCIES:

            num_tx = np.random.poisson(lam=3)

            if num_tx == 0:
                continue

            amounts = np.random.lognormal(
                mean=10,
                sigma=1.5,
                size=num_tx
            )

            for amt in amounts:

                rows.append({
                    "valuation_date": date,
                    "legal_entity_id": entity,
                    "currency": curr,
                    "gross_exposure_fc": round(amt,2),
                    "maturity_bucket": np.random.choice(MATURITY_BUCKETS),
                    "exposure_type": np.random.choice(EXPOSURE_TYPES)
                })

exposures_df = pd.DataFrame(rows)

exposures_df.head()

# Merge Both
df = pd.merge(
    exposures_df,
    rates_df,
    on=["valuation_date","currency"],
    how="left"
)

df["base_currency"] = BASE_CURRENCY

df.head()

def bucket_to_days(bucket):

    if bucket == "0-30d":
        return np.random.randint(1,30)

    if bucket == "30-90d":
        return np.random.randint(30,90)

    if bucket == "90-365d":
        return np.random.randint(90,365)

    return np.random.randint(365,720)

df["days_to_maturity"] = df["maturity_bucket"].apply(bucket_to_days)

df["tenor_weight"] = df["days_to_maturity"] / 365

# Features: Time Sensitivity
def bucket_to_days(bucket):

    if bucket == "0-30d":
        return np.random.randint(1,30)

    if bucket == "30-90d":
        return np.random.randint(30,90)

    if bucket == "90-365d":
        return np.random.randint(90,365)

    return np.random.randint(365,720)

df["days_to_maturity"] = df["maturity_bucket"].apply(bucket_to_days)

df["tenor_weight"] = df["days_to_maturity"] / 365

# Convert Exposure to Base?
df["gross_exposure_base"] = (
    df["gross_exposure_fc"] *
    df["spot_rate"]
)

# Hedge Policy Sim
df["hedge_ratio"] = TARGET_HEDGE_RATIO + np.random.normal(
    0,
    0.05,
    len(df)
)

df["hedge_ratio"] = df["hedge_ratio"].clip(0,1)

df["hedge_notional_fc"] = (
    df["gross_exposure_fc"] *
    df["hedge_ratio"]
)

# Forward Rate Calculation (methinks)
df["forward_rate_matched"] = df["spot_rate"] * (
    1 + DOMESTIC_RATE - FOREIGN_RATE
)

df["hedge_notional_base"] = (
    df["hedge_notional_fc"] *
    df["forward_rate_matched"]
)

# Features: Risk
df["net_exposure_base"] = (
    df["gross_exposure_base"] -
    df["hedge_notional_base"]
)
df["coverage_ratio"] = (
    df["hedge_notional_base"] /
    df["gross_exposure_base"]
)
df["fx_delta_1pct"] = (
    df["net_exposure_base"] * 0.01
)
df["vol_adjusted_exposure"] = (
    df["net_exposure_base"] *
    df["implied_volatility"]
)
df["duration_weighted_exposure"] = (
    df["net_exposure_base"] *
    df["tenor_weight"]
)
df["VaR_95"] = (
    1.65 *
    df["implied_volatility"] *
    abs(df["net_exposure_base"])
)
df["stress_loss_10pct"] = (
    df["net_exposure_base"] * 0.10
)

# Structure
columns = [

"valuation_date",
"legal_entity_id",
"currency",
"base_currency",
"maturity_bucket",
"exposure_type",

"gross_exposure_fc",
"gross_exposure_base",

"hedge_notional_fc",
"hedge_notional_base",

"spot_rate",
"forward_rate_matched",
"implied_volatility",

"days_to_maturity",
"tenor_weight",

"net_exposure_base",
"coverage_ratio",
"fx_delta_1pct",
"vol_adjusted_exposure",
"duration_weighted_exposure",
"VaR_95",
"stress_loss_10pct"

]

df = df[columns]

# Exportingers
df.to_csv(
    "data/processed/final_synthetic_treasury_dataset.csv",
    index=False
)

print("Dataset generated successfully.")

# For Checking Purposes
sns.histplot(df["gross_exposure_base"])
plt.title("Exposure Distribution")
plt.show()

plt.figure(figsize=(10,4))
plt.plot(rates_df["valuation_date"], rates_df["spot_rate"])
plt.title("FX Spot Rate Simulation")
plt.show()
