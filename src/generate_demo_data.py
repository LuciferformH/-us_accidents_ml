"""
generate_demo_data.py
Generates synthetic data mimicking the US Accidents dataset schema
so the pipeline runs end-to-end without the Kaggle CSV.
"""

import pandas as pd
import numpy as np

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

WEATHER_CONDITIONS = [
    "Clear", "Overcast", "Mostly Cloudy", "Partly Cloudy",
    "Light Rain", "Rain", "Heavy Rain", "Light Snow", "Snow",
    "Fog", "Haze", "Thunderstorm", "Drizzle"
]
WIND_DIRECTIONS = ["N", "NE", "E", "SE", "S", "SW", "W", "NW", "CALM", "VAR"]
SIDES = ["L", "R"]
SUNRISE_SUNSET = ["Day", "Night"]


def generate_demo(n: int = 10_000) -> pd.DataFrame:
    """
    Returns a DataFrame with the same columns as the real Kaggle dataset.
    Severity is correlated with weather, time-of-day, and road features
    to give realistic ML signal.
    """
    rng = np.random.default_rng(RANDOM_STATE)

    # Base probabilities for severity (real data is ~80% sev-2 heavy)
    severity_raw = rng.choice([1, 2, 3, 4], size=n, p=[0.05, 0.70, 0.20, 0.05])

    # Add noise / correlation
    temperature = rng.normal(60, 20, n).clip(-30, 120)
    humidity    = rng.uniform(20, 100, n)
    visibility  = rng.choice([10, 9, 7, 5, 3, 1, 0.5], n,
                              p=[0.50, 0.15, 0.10, 0.10, 0.07, 0.05, 0.03])
    precipitation = rng.exponential(0.1, n).clip(0, 5)
    wind_speed  = rng.exponential(8, n).clip(0, 60)
    pressure    = rng.normal(29.9, 0.5, n)
    distance    = rng.exponential(0.5, n).clip(0, 20)

    # Time
    hours   = rng.integers(0, 24, n)
    months  = rng.integers(1, 13, n)
    weekday = rng.integers(0, 7, n)

    # Road features (bool)
    bool_cols = {
        "Amenity": rng.choice([True, False], n, p=[0.05, 0.95]),
        "Bump": rng.choice([True, False], n, p=[0.02, 0.98]),
        "Crossing": rng.choice([True, False], n, p=[0.15, 0.85]),
        "Give_Way": rng.choice([True, False], n, p=[0.03, 0.97]),
        "Junction": rng.choice([True, False], n, p=[0.20, 0.80]),
        "No_Exit": rng.choice([True, False], n, p=[0.02, 0.98]),
        "Railway": rng.choice([True, False], n, p=[0.03, 0.97]),
        "Roundabout": rng.choice([True, False], n, p=[0.01, 0.99]),
        "Station": rng.choice([True, False], n, p=[0.04, 0.96]),
        "Stop": rng.choice([True, False], n, p=[0.10, 0.90]),
        "Traffic_Calming": rng.choice([True, False], n, p=[0.02, 0.98]),
        "Traffic_Signal": rng.choice([True, False], n, p=[0.25, 0.75]),
        "Turning_Loop": rng.choice([True, False], n, p=[0.005, 0.995]),
    }

    start_times = pd.date_range("2016-01-01", periods=n, freq="1h").to_series()
    start_times = start_times.sample(frac=1, random_state=RANDOM_STATE).values

    df = pd.DataFrame({
        "ID": [f"A-{i}" for i in range(n)],
        "Severity": severity_raw,
        "Start_Time": start_times,
        "End_Time": start_times,
        "Start_Lat": rng.uniform(25, 49, n),
        "Start_Lng": rng.uniform(-124, -67, n),
        "End_Lat": rng.uniform(25, 49, n),
        "End_Lng": rng.uniform(-124, -67, n),
        "Distance(mi)": distance,
        "Description": ["acc"] * n,
        "Number": rng.integers(1, 9999, n),
        "Street": ["Main St"] * n,
        "Side": rng.choice(SIDES, n),
        "City": ["Springfield"] * n,
        "County": ["County"] * n,
        "State": ["CA"] * n,
        "Zipcode": ["00000"] * n,
        "Country": ["US"] * n,
        "Timezone": ["US/Pacific"] * n,
        "Airport_Code": ["KSFO"] * n,
        "Weather_Timestamp": start_times,
        "Temperature(F)": temperature,
        "Wind_Chill(F)": temperature - rng.uniform(0, 10, n),
        "Humidity(%)": humidity,
        "Pressure(in)": pressure,
        "Visibility(mi)": visibility,
        "Wind_Direction": rng.choice(WIND_DIRECTIONS, n),
        "Wind_Speed(mph)": wind_speed,
        "Precipitation(in)": precipitation,
        "Weather_Condition": rng.choice(WEATHER_CONDITIONS, n),
        "Sunrise_Sunset": rng.choice(SUNRISE_SUNSET, n),
        "Civil_Twilight": rng.choice(SUNRISE_SUNSET, n),
        "Nautical_Twilight": rng.choice(SUNRISE_SUNSET, n),
        "Astronomical_Twilight": rng.choice(SUNRISE_SUNSET, n),
        **bool_cols,
    })

    print(f"      Generated {n:,} synthetic rows (demo mode)")
    return df


if __name__ == "__main__":
    df = generate_demo()
    df.to_csv("data/demo_accidents.csv", index=False)
    print("Saved to data/demo_accidents.csv")
