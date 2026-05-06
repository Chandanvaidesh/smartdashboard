import pandas as pd
from sklearn.linear_model import LinearRegression

# =========================
# STEP 1: LOAD EV DATA
# =========================
df = pd.read_csv("data.csv")

# =========================
# STEP 2: RENAME COLUMNS
# =========================
df.columns = [
    "vehicle_type","home","public","workplace",
    "day","evening","night",
    "daily","alternate","twice_week","once_week",
    "slow_power","slow_time","fast_power","fast_time"
]

df = df.drop(0)

# =========================
# STEP 3: CLEAN DATA
# =========================
cols_to_clean = ["home","public","workplace","day","evening","night",
                 "daily","alternate","twice_week","once_week",
                 "slow_power","fast_power"]

for col in cols_to_clean:
    df[col] = df[col].astype(str).str.strip()
    df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)

# =========================
# STEP 4: FEATURE ENGINEERING
# =========================
df["peak_demand_score"] = (
    df["evening"] * 0.5 +
    df["daily"] * 0.3 +
    df["fast_power"] * 0.2
)

areas = ["Whitefield", "Indiranagar", "Electronic City", "Yelahanka"]
df["area"] = [areas[i % len(areas)] for i in range(len(df))]

# =========================
# STEP 5: PEAK PREDICTION (FIXED)
# =========================
def predict_peak(row):
    if row["evening"] > 40:
        return "High Peak"
    elif row["night"] > 50:
        return "Night Shift"
    else:
        return "Balanced"

df["peak_prediction"] = df.apply(predict_peak, axis=1)

# =========================
# STEP 6: BASIC RECOMMENDATION
# =========================
def recommend(row):
    if row["evening"] > 40:
        return "Charge after 10 PM (Off-peak)"
    else:
        return "Flexible charging time"

df["recommendation"] = df.apply(recommend, axis=1)

# =========================
# STEP 7: INFRASTRUCTURE
# =========================
def infra_need(row):
    if row["public"] > 40:
        return "Need more public chargers"
    elif row["home"] > 50:
        return "Focus on residential load balancing"
    else:
        return "Balanced infrastructure"

df["infra_plan"] = df.apply(infra_need, axis=1)

# =========================
# GRID DATA + MODEL
# =========================
grid = pd.read_csv("bescom.csv")
grid.columns = grid.columns.str.strip()

grid["Year"] = grid["Year"].astype(str).str[:4]
grid["Year"] = pd.to_numeric(grid["Year"], errors="coerce")

grid["Energy Input in MU"] = pd.to_numeric(
    grid["Energy Input in MU"], errors="coerce"
).fillna(0)

X = grid[["Year"]]
Y = grid["Energy Input in MU"]

model = LinearRegression()
model.fit(X, Y)

avg_load = grid["Energy Input in MU"].mean()
grid_stress = grid["Energy Input in MU"].iloc[-1]

# =========================
# SMART RECOMMENDATION
# =========================
def smart_recommend(row):
    if row["evening"] > 40 and grid_stress > avg_load:
        return "STRICT: Avoid peak charging"
    elif row["evening"] > 40:
        return "Charge after 10 PM"
    else:
        return "Flexible charging"

df["smart_recommendation"] = df.apply(smart_recommend, axis=1)

# =========================
# SAVE FINAL DATA
# =========================
df.to_csv("processed_ev_data.csv", index=False)

print("✅ processed_ev_data.csv generated successfully")