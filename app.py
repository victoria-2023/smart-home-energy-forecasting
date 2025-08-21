
import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
from sklearn.linear_model import LinearRegression

st.set_page_config(page_title="Smart Home Energy Forecasting", page_icon="🔌", layout="wide")

st.title("🔌 Smart Home Energy Forecasting + EV Charging Optimizer")
st.write("Forecast next-day household demand and optimize EV charging for price and CO₂ — in minutes.")

# ---------------- Sidebar Controls ----------------
st.sidebar.header("⚙️ Controls")
ev_required_kwh = st.sidebar.slider("EV required energy (kWh)", 0.0, 80.0, 28.0, 1.0)
ev_charge_power_kw = st.sidebar.slider("Charger power (kW)", 1.0, 22.0, 7.0, 0.5)
deadline_hour = st.sidebar.slider("Ready by (hour, 0–23)", 0, 23, 7, 1)

st.sidebar.markdown("---")
st.sidebar.subheader("Objective weighting")
price_weight = st.sidebar.slider("Price weight", 0.0, 1.0, 0.7, 0.05)
co2_weight = 1.0 - price_weight
st.sidebar.caption(f"CO₂ weight = **{co2_weight:.2f}**")

st.sidebar.markdown("---")
days_hist = st.sidebar.slider("Days of history (simulate if none uploaded)", 7, 90, 30, 1)
random_seed = st.sidebar.number_input("Random seed", 0, 9999, 42)

st.sidebar.markdown("---")
st.sidebar.subheader("Optional: Upload historical CSV")
st.sidebar.caption("Columns required: ts (ISO datetime), demand_kw, solar_kw, temp_c, price_eur_per_kwh")
uploaded = st.sidebar.file_uploader("Upload CSV", type=["csv"])

# ---------------- Data Loading / Simulation ----------------
np.random.seed(random_seed)

def simulate_history(days_hist):
    start = datetime(2025, 7, 1, 0, 0, 0)
    periods = days_hist * 24
    idx = pd.date_range(start=start, periods=periods, freq="H")
    hours = np.arange(periods)
    daily_cycle = 8 * np.sin(2 * np.pi * (hours % 24) / 24)
    seasonal = 20 + 2 * np.sin(2 * np.pi * hours / (24 * 30))
    temp = seasonal + daily_cycle + np.random.normal(0, 1.5, size=periods)
    hod = (hours % 24)
    demand_base = (
        0.6
        + 0.5 * np.exp(-((hod - 7) / 2.0) ** 2)
        + 0.7 * np.exp(-((hod - 19) / 2.5) ** 2)
    )
    temp_effect = 0.02 * (np.abs(temp - 20))
    noise = np.random.normal(0, 0.1, size=periods)
    demand_kw = demand_base + temp_effect + noise
    demand_kw = np.clip(demand_kw, 0.2, None)

    def solar_profile(h):
        return 1.8 * np.exp(-((h - 13) / 3.5) ** 2)

    solar_kw = np.array([solar_profile(h) for h in hod])
    solar_kw *= np.random.uniform(0.85, 1.15, size=periods)

    tou_prices = 0.11 + 0.07 * np.exp(-((hod - 3) / 3.0) ** 2)
    tou_prices += 0.15 * np.exp(-((hod - 19) / 2.5) ** 2)
    tou_prices += 0.02 * np.random.rand(periods)

    hist = pd.DataFrame({
        "ts": idx,
        "demand_kw": demand_kw,
        "solar_kw": solar_kw,
        "temp_c": temp,
        "price_eur_per_kwh": tou_prices
    })
    return hist

if uploaded:
    hist = pd.read_csv(uploaded, parse_dates=["ts"])
else:
    try:
        # Try to read the bundled sample first to give the user a concrete starting point
        hist = pd.read_csv("historical_simulated.csv", parse_dates=["ts"])
        if len(hist) < 24 * 7:
            hist = simulate_history(days_hist)
    except Exception:
        hist = simulate_history(days_hist)

# Feature engineering
hist = hist.sort_values("ts").reset_index(drop=True)
hist["hour"] = hist["ts"].dt.hour
hist["dow"] = hist["ts"].dt.dayofweek
hist["lag_24"] = hist["demand_kw"].shift(24)
hist["lag_1"] = hist["demand_kw"].shift(1)
hist = hist.dropna().reset_index(drop=True)

# Train model
features = ["hour", "dow", "temp_c", "price_eur_per_kwh", "lag_1", "lag_24"]
X = hist[features]
y = hist["demand_kw"]
model = LinearRegression().fit(X, y)

# Forecast next day
last_day_start = hist["ts"].iloc[-1].replace(hour=0, minute=0, second=0, microsecond=0)
forecast_start = last_day_start + timedelta(days=1)
forecast_idx = pd.date_range(start=forecast_start, periods=24, freq="H")
hour_next = np.arange(24)
dow_next = np.repeat((forecast_idx[0].dayofweek), 24)

temp_last_day = hist[hist["ts"].dt.date == last_day_start.date()]["temp_c"].values[:24]
if len(temp_last_day) < 24:
    temp_last_day = hist["temp_c"].tail(24).values
temp_next = temp_last_day + np.random.normal(0, 0.8, size=24)

tou_next = (
    0.11 + 0.07 * np.exp(-((hour_next - 3) / 3.0) ** 2) +
    0.15 * np.exp(-((hour_next - 19) / 2.5) ** 2) +
    0.02 * np.random.rand(24)
)

lag_1_forecast = [hist["demand_kw"].iloc[-1]] + [None]*23
lag_24_forecast = hist[hist["ts"].dt.date == last_day_start.date()]["demand_kw"].values[:24]
if len(lag_24_forecast) < 24:
    lag_24_forecast = hist["demand_kw"].tail(24).values

preds = []
for h in range(24):
    xrow = pd.DataFrame({
        "hour": [hour_next[h]],
        "dow": [dow_next[h]],
        "temp_c": [temp_next[h]],
        "price_eur_per_kwh": [tou_next[h]],
        "lag_1": [lag_1_forecast[h] if lag_1_forecast[h] is not None else preds[-1]],
        "lag_24": [lag_24_forecast[h]]
    })
    yhat = float(model.predict(xrow)[0])
    preds.append(max(0.2, yhat))
    if h < 23:
        lag_1_forecast[h+1] = preds[-1]

# CO₂ intensity profile (g/kWh), simple diurnal proxy if not provided
grid_co2_intensity = np.array([350, 340, 330, 320, 310, 300, 280, 260, 240, 230, 220, 210, 210, 220, 230, 250, 280, 320, 360, 380, 390, 380, 360, 340])

forecast_df = pd.DataFrame({
    "ts": forecast_idx,
    "forecast_demand_kw": preds,
    "price_eur_per_kwh": tou_next,
    "grid_co2_g_per_kwh": grid_co2_intensity[:24],
    "hour": hour_next
})

# Solar next day
solar_next = 1.8 * np.exp(-((hour_next - 13) / 3.5) ** 2) * np.random.uniform(0.9, 1.1, size=24)
forecast_df["solar_kw"] = solar_next

# ---------------- Optimization ----------------
deadline_mask = forecast_df["hour"] <= deadline_hour
cand = forecast_df[deadline_mask].copy()

# Normalize price and CO2 for weighted ranking
p = cand["price_eur_per_kwh"].values
c = cand["grid_co2_g_per_kwh"].values
p_norm = (p - p.min()) / (p.max() - p.min() + 1e-6)
c_norm = (c - c.min()) / (c.max() - c.min() + 1e-6)

score = price_weight * p_norm + co2_weight * c_norm
cand = cand.assign(score=score)

# Greedy: pick hours with lowest score until energy target is met (bounded by charger power per hour)
order = np.argsort(cand["score"].values)
charge_opt = np.zeros(24)
remaining = ev_required_kwh
for i in order:
    h = int(cand.iloc[i]["hour"])
    if remaining <= 0:
        break
    kwh = min(ev_charge_power_kw, remaining)
    charge_opt[h] = kwh
    remaining -= kwh

# Baseline: charge ASAP
charge_base = np.zeros(24)
remaining_b = ev_required_kwh
for h in range(24):
    if h > deadline_hour or remaining_b <= 0:
        break
    kwh = min(ev_charge_power_kw, remaining_b)
    charge_base[h] = kwh
    remaining_b -= kwh

def cost_and_emissions(schedule_kwh, prices, co2_g_per_kwh):
    cost = float(np.sum(schedule_kwh * prices))
    emissions_g = float(np.sum(schedule_kwh * co2_g_per_kwh))
    return cost, emissions_g

cost_opt, co2_opt = cost_and_emissions(charge_opt, forecast_df["price_eur_per_kwh"].values, forecast_df["grid_co2_g_per_kwh"].values)
cost_base, co2_base = cost_and_emissions(charge_base, forecast_df["price_eur_per_kwh"].values, forecast_df["grid_co2_g_per_kwh"].values)

savings_eur = cost_base - cost_opt
savings_co2_g = co2_base - co2_opt

# ---------------- Outputs ----------------
left, right = st.columns([2,1])

with left:
    st.subheader("Next-day forecast, solar, and EV schedules")
    fig1 = plt.figure()
    plt.plot(forecast_df["ts"], forecast_df["forecast_demand_kw"], label="Forecast Demand (kW)")
    plt.plot(forecast_df["ts"], forecast_df["solar_kw"], label="Solar (kW)")
    plt.step(forecast_df["ts"], charge_base, where="mid", label="EV Baseline (kWh)")
    plt.step(forecast_df["ts"], charge_opt, where="mid", label="EV Optimized (kWh)")
    plt.legend()
    plt.title("Forecast + Solar + Charging")
    plt.xlabel("Time")
    plt.ylabel("kW / kWh")
    plt.xticks(rotation=45)
    plt.tight_layout()
    st.pyplot(fig1)

    st.subheader("Price and CO₂ profiles")
    fig2 = plt.figure()
    plt.plot(forecast_df["ts"], forecast_df["price_eur_per_kwh"])
    plt.title("Time-of-Use Price (€/kWh)")
    plt.xlabel("Time")
    plt.ylabel("€/kWh")
    plt.xticks(rotation=45)
    plt.tight_layout()
    st.pyplot(fig2)

    fig3 = plt.figure()
    plt.plot(forecast_df["ts"], forecast_df["grid_co2_g_per_kwh"])
    plt.title("Grid CO₂ intensity (g/kWh)")
    plt.xlabel("Time")
    plt.ylabel("g/kWh")
    plt.xticks(rotation=45)
    plt.tight_layout()
    st.pyplot(fig3)

with right:
    st.subheader("Summary")
    st.metric("EV energy target", f"{ev_required_kwh:.0f} kWh")
    st.metric("Deadline (hour)", f"{deadline_hour}")
    st.metric("Charger power", f"{ev_charge_power_kw:.1f} kW")
    st.markdown("---")
    st.metric("Baseline cost", f"€{cost_base:.2f}")
    st.metric("Optimized cost", f"€{cost_opt:.2f}")
    st.metric("Savings", f"€{savings_eur:.2f}")
    st.markdown("---")
    st.metric("Baseline CO₂", f"{int(co2_base)} g")
    st.metric("Optimized CO₂", f"{int(co2_opt)} g")
    st.metric("CO₂ savings", f"{int(savings_co2_g)} g")

# Download outputs
out = forecast_df.assign(ev_charge_opt_kwh=charge_opt, ev_charge_baseline_kwh=charge_base)
csv_bytes = out.to_csv(index=False).encode("utf-8")
st.download_button("Download forecast + schedules (CSV)", csv_bytes, file_name="next_day_forecast_and_schedules.csv")

st.markdown("---")
st.caption("Tip: Upload your own historical data to replace the simulator. Columns: ts, demand_kw, solar_kw, temp_c, price_eur_per_kwh.")
