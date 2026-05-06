from flask import Flask, jsonify
from flask_cors import CORS
import pandas as pd

app = Flask(__name__)
CORS(app)  # ✅ FIX: allow frontend connection

# Load data
df = pd.read_csv("processed_ev_data.csv")

# =========================
# ROUTES
# =========================

@app.route("/data", methods=["GET"])
def get_data():
    return jsonify(df.to_dict(orient="records"))

@app.route("/area/<area>", methods=["GET"])
def get_area_data(area):
    filtered = df[df["area"].str.lower() == area.lower()]
    return jsonify(filtered[[
        "area",
        "peak_prediction",
        "recommendation",
        "smart_recommendation",
        "infra_plan"
    ]].to_dict(orient="records"))

@app.route("/summary", methods=["GET"])
def summary():
    result = {
        "total_records": len(df),
        "high_peak_count": int((df["peak_prediction"] == "High Peak").sum()),
        "night_shift_count": int((df["peak_prediction"] == "Night Shift").sum())
    }
    return jsonify(result)

# =========================
# RUN
# =========================
if __name__ == "__main__":
    app.run(debug=True)