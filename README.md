
# Smart Home Energy Forecasting — Streamlit App

This app forecasts next-day household electricity demand and optimizes EV charging to reduce cost and CO₂.

## Quickstart

```bash
python -m venv .venv
# activate:
#   Windows: .venv\Scripts\activate
#   macOS/Linux: source .venv/bin/activate

pip install -r requirements.txt
streamlit run app.py
```

### Features
- Simulated or user-uploaded historical data
- Lightweight ML forecaster (Linear Regression + time features)
- EV charging optimizer with **price vs. CO₂ weighting**
- Plots and downloadable CSV

### Data schema (upload option)
CSV columns required:
- `ts` (ISO datetime)
- `demand_kw` (float)
- `solar_kw` (float)
- `temp_c` (float)
- `price_eur_per_kwh` (float)
