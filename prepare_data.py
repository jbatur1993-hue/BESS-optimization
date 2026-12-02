import requests
import pandas as pd
import numpy as np
from pathlib import Path

# -----------------------------
# 1. API parameters
# -----------------------------

url = "https://api.energy-charts.info/price"

params = {
    "bzn": "SI",
    "start": "2026-11-01",
    "end": "2026-11-20"
}

# -----------------------------
# 2. Download data
# -----------------------------

response = requests.get(
    url,
    params=params,
    timeout=60
)

response.raise_for_status()

data = response.json()

license_info = data.get("license_info", "")

if "CC BY 4.0" not in license_info:
    raise ValueError("Expected CC BY 4.0 license not found.")

print("Available keys:", data.keys())
print("Unit:", data["unit"])
print("License:", data.get("license_info"))

# -----------------------------
# 3. Create DataFrame
# -----------------------------

df = pd.DataFrame({
    "timestamp": pd.to_datetime(
        data["unix_seconds"],
        unit="s",
        utc=True
    ),
    "price": data["price"]
})

df = df.sort_values("timestamp")
df = df.reset_index(drop=True)

# -----------------------------
# 4. Validate data
# -----------------------------

expected = pd.date_range(
    start="2026-10-31T23:00:00Z",
    periods=1920,
    freq="15min"
)

if not pd.DatetimeIndex(df["timestamp"]).equals(expected):
    raise ValueError(
        "Incorrect timestamps or missing intervals."
    )

invalid = df[~np.isfinite(df["price"])]

print("\n--- DATA QUALITY CHECK ---")
print("Total intervals:", len(df))
print("Invalid prices:", len(invalid))
print("Valid prices:", len(df) - len(invalid))

if not invalid.empty:
    print("\nInvalid price intervals:")
    print(invalid.to_string(index=False))

    print("\nFirst invalid timestamp:")
    print(invalid["timestamp"].min())

    print("\nLast invalid timestamp:")
    print(invalid["timestamp"].max())

    raise ValueError("Invalid price values.")

# -----------------------------
# 5. Save CSV
# -----------------------------

base_dir = Path(__file__).resolve().parent
data_dir = base_dir / "data"

data_dir.mkdir(exist_ok=True)

output_file = data_dir / "prices_SI_november_01_20_2026.csv"

df.to_csv(output_file, index=False)

(data_dir / "source_license.txt").write_text(
    f"Source URL: {response.url}\nLicense: {license_info}\n",
    encoding="utf-8"
)

# -----------------------------
# 6. Print summary
# -----------------------------

print("\n--- DATA SUMMARY ---\n")

print(df.head(10))

print("\nNumber of intervals:", len(df))
print("Minimum price:", df["price"].min())
print("Maximum price:", df["price"].max())
print("Mean price:", df["price"].mean())
print("Standard deviation:", df["price"].std())

print(
    "Negative price intervals:",
    (df["price"] < 0).sum()
)

print("\nFile saved to:")
print(output_file)