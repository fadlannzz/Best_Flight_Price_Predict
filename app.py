from flask import Flask, request, render_template
import joblib
import pandas as pd
from datetime import datetime
import numpy as np

app = Flask(__name__)

# Load model and scaler
model = joblib.load('random_forest_model.pkl')
scaler = joblib.load('scaler.pkl')
distance_df = pd.read_csv('distance_lookup.csv')
airport_info_df = pd.read_csv('airport_info.csv')

# Create airport info dictionary
airport_info = {}
for _, row in airport_info_df.iterrows():
    airport_info[row['code']] = f"{row['code']} - {row['name']}, {row['location']}"

# Get unique airports for dropdowns
origins_codes = sorted(distance_df['origin'].unique())
destinations_codes = sorted(distance_df['destination'].unique())

# Create formatted airport lists with names for display
origins = [airport_info.get(code, code) for code in origins_codes]
destinations = [airport_info.get(code, code) for code in destinations_codes]

# Create mappings for form submission (from display to code)
origin_code_map = {airport_info.get(code, code): code for code in origins_codes}
destination_code_map = {airport_info.get(code, code): code for code in destinations_codes}

@app.route('/', methods=['GET', 'POST'])
def predict():
    prediction = None
    error = None
    selected_origin = None
    selected_destination = None
    if request.method == 'POST':
        origin_display = request.form.get('origin')
        destination_display = request.form.get('destination')
        depart_date_str = request.form.get('depart_date')

        if not all([origin_display, destination_display, depart_date_str]):
            error = "Please fill all fields."
        else:
            try:
                # Convert display names back to airport codes
                origin = origin_code_map.get(origin_display, origin_display)
                destination = destination_code_map.get(destination_display, destination_display)
                
                depart_date = datetime.strptime(depart_date_str, '%Y-%m-%d')
                current_date = datetime.now()
                days_before_departure = (depart_date - current_date).days

                if days_before_departure < 0:
                    error = "Departure date must be in the future."
                else:
                    is_weekend = 1 if depart_date.weekday() in [5, 6] else 0

                    # Apply airport code mapping
                    mapping = {
                        "JKTC": "CGK"
                    }
                    origin = mapping.get(origin, origin)
                    destination = mapping.get(destination, destination)

                    # Get distance and flight time
                    route = distance_df[(distance_df['origin'] == origin) & (distance_df['destination'] == destination)]
                    if route.empty:
                        error = f"Route not found for {origin} to {destination}."
                    else:
                        distance_km = route['distance_km'].values[0]
                        flight_time_hour = route['flight_time_hour'].values[0]

                        # Prepare features
                        features = np.array([[distance_km, flight_time_hour, days_before_departure, is_weekend]])
                        features_scaled = scaler.transform(features)

                        # Predict
                        prediction = model.predict(features_scaled)[0]
                        selected_origin = origin_display
                        selected_destination = destination_display
            except ValueError:
                error = "Invalid date format."

    return render_template(
        'index.html',
        prediction=prediction,
        error=error,
        origins=origins,
        destinations=destinations,
        selected_origin=selected_origin,
        selected_destination=selected_destination,
        airport_info=airport_info
    )

if __name__ == '__main__':
    app.run(debug=True)