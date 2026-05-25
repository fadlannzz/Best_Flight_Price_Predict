import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
import joblib

# Load data
price = pd.read_csv("tiketcom_bestprice.csv", sep="|")
distanceNtime = pd.read_csv("distance_between_indonesian_airports.csv", sep="|")

# Rename columns
distanceNtime = distanceNtime.rename(columns={
    "airport_from": "origin",
    "airport_to": "destination"
})

# Fix airport codes
mapping = {
    "JKTC": "CGK"
}
price["origin"] = price["origin"].replace(mapping)

# Merge data
fulldata = pd.merge(price, distanceNtime, on=["origin", "destination"], how="left")

# Convert dates
fulldata["depart_date"] = pd.to_datetime(fulldata["depart_date"])
if "extract_timestamp" in fulldata.columns:
    fulldata["extract_timestamp"] = pd.to_datetime(fulldata["extract_timestamp"])
    fulldata["days_before_departure"] = (
        fulldata["depart_date"] - fulldata["extract_timestamp"]
    ).dt.days

# Feature engineering
fulldata["day"] = fulldata["depart_date"].dt.day
fulldata["month"] = fulldata["depart_date"].dt.month
fulldata["day_of_week"] = fulldata["depart_date"].dt.dayofweek
fulldata["is_weekend"] = fulldata["day_of_week"].isin([5, 6]).astype(int)

# Data cleaning
fulldata = fulldata.replace([float("inf"), -float("inf")], pd.NA)
fulldata = fulldata.dropna(subset=[
    "best_price",
    "distance_km",
    "flight_time_hour",
    "days_before_departure",
    "is_weekend"
])
fulldata = fulldata.drop_duplicates()

# Prepare data for model
y = fulldata["best_price"]
X = fulldata[
    ["distance_km", "flight_time_hour", "days_before_departure", "is_weekend"]
]

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Standardize
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Train model
rf = RandomForestRegressor(n_estimators=100, random_state=42)
rf.fit(X_train_scaled, y_train)

# Save model and scaler
joblib.dump(rf, 'random_forest_model.pkl')
joblib.dump(scaler, 'scaler.pkl')

# Also save the distance data for lookup
distanceNtime.to_csv('distance_lookup.csv', index=False)

print("Model trained and saved.")