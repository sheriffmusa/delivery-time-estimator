from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

# Page configuration
st.set_page_config(
    page_title="Delivery Time Estimator",
    page_icon="🚚",
    layout="centered",
)

# Model location
MODEL_PATH = Path(__file__).resolve().parent / "model.joblib"

# Available options
VEHICLES = ["Bike", "Car", "Van", "Bicycle"]
WEATHERS = ["Clear", "Cloudy", "Hazy", "Rainy", "Stormy"]
ZONES = ["Mainland", "Island", "Outskirt"]

LOCATION_TO_ZONE = {
    "Maryland": "Mainland",
    "Gbagada": "Mainland",
    "Oshodi": "Mainland",
    "Ketu": "Mainland",
    "Yaba": "Mainland",
    "Ikeja": "Mainland",
    "Ogba": "Mainland",
    "Festac": "Mainland",
    "Anthony": "Mainland",
    "Surulere": "Mainland",
    "Victoria Island": "Island",
    "Oniru": "Island",
    "Ajah": "Island",
    "Jakande": "Island",
    "Lekki Phase 1": "Island",
    "Ikoyi": "Island",
    "Ikate": "Island",
    "Ikorodu": "Outskirt",
    "Berger": "Outskirt",
    "Badagry": "Outskirt",
    "Sangotedo": "Outskirt",
    "Alagbado": "Outskirt",
    "Epe": "Outskirt",
    "Mowe": "Outskirt",
}


# Load the trained machine learning model
@st.cache_resource
def load_model():
    if MODEL_PATH.exists():
        return joblib.load(MODEL_PATH)
    return None


model = load_model()

# Application title
st.title("🚚 Delivery Time Estimator")
st.write("Enter route, vehicle, and weather details to estimate delivery time.")

# Check if the model exists
if model is None:
    st.error("Trained model not found. Please run train_model.py first.")
    st.stop()

# Location selection (kept outside the form so Zone updates immediately)
location = st.selectbox("Location", options=sorted(LOCATION_TO_ZONE.keys()))
zone = LOCATION_TO_ZONE[location]
st.info(f"Delivery Zone: {zone}")

# Delivery input form
with st.form("delivery_estimator_form"):
    vehicle = st.selectbox("Vehicle", options=VEHICLES)
    weather = st.selectbox("Weather", options=WEATHERS)
    distance_km = st.number_input(
        "Distance in km",
        min_value=0.1,
        max_value=200.0,
        value=12.0,
        step=0.5,
    )
    submitted = st.form_submit_button("Estimate Delivery Time", type="primary")

# Make prediction when the button is clicked
if submitted:
    input_df = pd.DataFrame(
        [
            {
                "Vehicle": vehicle,
                "Weather": weather,
                "Location": location,
                "Zone": zone,
                "Distance in km": float(distance_km),
            }
        ]
    )

    try:
        estimated_mins = float(model.predict(input_df)[0])
        estimated_mins = max(0.0, estimated_mins)  # Prevent negative predictions
        pace = estimated_mins / distance_km

        st.success(f"Estimated Delivery Time: {estimated_mins:.1f} minutes")
        st.caption(f"Implied pace: {pace:.2f} minutes/km")

        st.write("### Delivery Details")
        st.write(f"- **Vehicle:** {vehicle}")
        st.write(f"- **Weather:** {weather}")
        st.write(f"- **Location:** {location}")
        st.write(f"- **Zone:** {zone}")
        st.write(f"- **Distance:** {distance_km:.1f} km")
    except Exception as exc:
        st.error(f"Prediction failed: {exc}")