"""
Generates data/bunawan_sample_data.csv

IMPORTANT: this is SYNTHETIC DEMO DATA so the dashboard runs out of the box.
It is NOT real PAGASA, MDRRMO, or ASELCO data. Replace the CSV with real,
permitted data (same columns) before reporting any findings.

Run:  python generate_data.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

rng = np.random.default_rng(42)

DATES = pd.date_range("2015-01-01", "2024-12-31", freq="D")

# name, feeder, lat, lon, elevation_m, dist_river_km, flood_susceptibility (0.7-1.3)
# Placeholder barangay names and approximate coordinates around Bunawan.
# Replace with the real barangays and coordinates.
BARANGAYS = [
    ("Barangay A", "Feeder 1", 8.1700, 125.9600, 22, 0.4, 1.30),
    ("Barangay B", "Feeder 1", 8.1550, 125.9750, 25, 0.8, 1.20),
    ("Barangay C", "Feeder 1", 8.1450, 125.9900, 30, 1.2, 1.05),
    ("Barangay D", "Feeder 2", 8.1300, 126.0050, 35, 1.5, 0.95),
    ("Barangay E", "Feeder 2", 8.1150, 125.9800, 20, 0.3, 1.30),
    ("Barangay F", "Feeder 2", 8.1000, 125.9650, 28, 0.9, 1.10),
    ("Barangay G", "Feeder 3", 8.0900, 125.9950, 45, 2.5, 0.75),
    ("Barangay H", "Feeder 3", 8.1850, 125.9900, 50, 3.0, 0.70),
    ("Barangay I", "Feeder 4", 8.2000, 125.9750, 38, 2.0, 0.85),
    ("Barangay J", "Feeder 4", 8.1250, 125.9450, 24, 0.6, 1.20),
]
FEEDER_CUSTOMERS = {"Feeder 1": 600, "Feeder 2": 450, "Feeder 3": 300, "Feeder 4": 350}

# Seasonality: wetter in Dec-Feb (northeast monsoon), drier in Apr-May.
WET_PROB = np.array([0.55, 0.50, 0.45, 0.35, 0.35, 0.40, 0.40, 0.40, 0.40, 0.45, 0.50, 0.60])
WET_SCALE = np.array([28, 24, 20, 14, 14, 14, 14, 14, 15, 18, 22, 32])

n_days = len(DATES)
months = DATES.month.values - 1

wet = rng.random(n_days) < WET_PROB[months]
station = np.where(wet, rng.gamma(0.8, WET_SCALE[months]), 0.0)
storm = rng.random(n_days) < 0.004  # rare extreme events
station = station + np.where(storm, rng.uniform(80, 180, n_days), 0.0)

frames = []
for name, feeder, lat, lon, elev, dist, susc in BARANGAYS:
    rain = station * rng.lognormal(0, 0.10, n_days)
    s = pd.Series(rain, index=DATES)
    rain_3d = s.rolling(3, min_periods=1).sum()
    rain_7d = s.rolling(7, min_periods=1).sum()
    df = pd.DataFrame(
        {
            "date": DATES,
            "barangay": name,
            "feeder": feeder,
            "lat": lat,
            "lon": lon,
            "elevation_m": elev,
            "dist_river_km": dist,
            "flood_susceptibility": susc,
            "rain_mm": s.values.round(1),
            "rain_3d_mm": rain_3d.values.round(1),
            "rain_7d_mm": rain_7d.values.round(1),
        }
    )
    frames.append(df)

data = pd.concat(frames, ignore_index=True)

# Risk index combines rainfall features, barangay susceptibility, and noise.
idx = (
    data["rain_mm"] / 60 + data["rain_3d_mm"] / 150 + data["rain_7d_mm"] / 250
) * data["flood_susceptibility"] * rng.lognormal(0, 0.15, len(data))
t_mod, t_high = np.quantile(idx, [0.80, 0.96])
data["risk_class"] = np.select(
    [idx >= t_high, idx >= t_mod], ["High", "Moderate"], default="Low"
)

# Flood incidents
p_flood = data["risk_class"].map({"Low": 0.004, "Moderate": 0.12, "High": 0.60}).values
data["flood_incident"] = (rng.random(len(data)) < p_flood).astype(int)

# Outages
p_out = data["risk_class"].map({"Low": 0.010, "Moderate": 0.10, "High": 0.45}).values
p_out = np.where(data["flood_incident"] == 1, np.maximum(p_out, 0.55), p_out)
has_out = rng.random(len(data)) < p_out
n_out = np.where(has_out, 1 + rng.poisson(0.4, len(data)), 0)
median_min = data["risk_class"].map({"Low": 60, "Moderate": 120, "High": 300}).values

outage_minutes = np.zeros(len(data), dtype=int)
customers = np.zeros(len(data), dtype=int)
cause = np.full(len(data), "No outage", dtype=object)
cust_base = data["feeder"].map(FEEDER_CUSTOMERS).values

for i in np.flatnonzero(n_out):
    k = n_out[i]
    outage_minutes[i] = int(rng.lognormal(np.log(median_min[i]), 0.5, k).sum())
    customers[i] = int(sum(rng.uniform(0.3, 1.0, k)) * cust_base[i])
    if data.at[i, "flood_incident"] == 1:
        cause[i] = rng.choice(
            ["Flood", "Fallen tree/debris", "Equipment failure"], p=[0.70, 0.20, 0.10]
        )
    elif data.at[i, "risk_class"] == "Low":
        cause[i] = rng.choice(["Fallen tree/debris", "Equipment failure"], p=[0.3, 0.7])
    else:
        cause[i] = rng.choice(
            ["Fallen tree/debris", "Equipment failure", "Flood"], p=[0.55, 0.30, 0.15]
        )

data["outage_count"] = n_out
data["outage_minutes"] = outage_minutes
data["customers_affected"] = customers
data["outage_cause"] = cause

data["date"] = data["date"].dt.strftime("%Y-%m-%d")
out = Path(__file__).parent / "data" / "bunawan_sample_data.csv"
out.parent.mkdir(exist_ok=True)
data.to_csv(out, index=False)
print(f"Wrote {len(data):,} rows to {out}")
print(data["risk_class"].value_counts(normalize=True).round(3).to_string())
