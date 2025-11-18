import streamlit as st
import pandas as pd
import numpy as np
import joblib
from sklearn.preprocessing import StandardScaler
# Import all required components for unpickling the model/pipeline
from sklearn.linear_model import LinearRegression 
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor
from sklearn.ensemble import GradientBoostingRegressor # Added GBR for completeness


# --- CRITICAL SETUP ASSUMPTIONS ---
# These lists must be EXACTLY what the model was trained on, in the correct order.

# 1. Define the full list of numerical columns (11 features based on the final X DataFrame)
NUMERICAL_COLS = [
    'battery_capacity_kWh', 
    'torque_nm', 
    'top_speed_kmh', 
    'acceleration_0_100_s', 
    'width_mm', 
    'length_mm', 
    'height_mm',
    'fast_charging_power_kw_dc', 
    'cargo_volume_l',            
    'number_of_cells',
    'towing_capacity_kg'         # This feature was included in your final X data.
]

# MOCK Categorical Features and their possible values (used for Streamlit options)
CATEGORICAL_MAPS = {
    'brand': ['Tesla', 'Volkswagen', 'Hyundai', 'Ford', 'Other'],
    'battery_type': ['NMC', 'LFP', 'Other'],
    'drivetrain': ['FWD', 'RWD', 'AWD'],
    'segment': ['A - City Car', 'C - Compact', 'F - Luxury', 'N - Passenger Van', 'Other'],
    'car_body_type': ['Sedan', 'SUV', 'Hatchback', 'Small Passenger Van', 'Other'],
    'fast_charge_port': ['CCS', 'Type 2', 'NACS']
}

# Generate a MOCK full column list (Numerical + One-Hot Encoded) 
# This list must match the order and number of features the model was trained on.
MOCK_FULL_COLUMN_LIST = NUMERICAL_COLS.copy()
for feature, values in CATEGORICAL_MAPS.items():
    for value in values:
        # Assuming one category ('Other', or the first alphabetical one, e.g., 'RWD') was dropped
        if value not in ['Other', 'RWD', 'A - City Car', 'NMC']: 
             # Simulating drop_first=True for the base category
             MOCK_FULL_COLUMN_LIST.append(f'{feature}_{value}')


# --- 2. MODEL LOADING ---
@st.cache_resource
def load_model_and_columns():
    """Loads the trained model and returns the feature column list."""
    try:
        # 💥 Model Filename: Using 'best_ev_range_model.joblib' as per your save file.
        model = joblib.load('best_ev_range_model.joblib')
        
        # NOTE: If your actual model used a different set of columns, 
        # replace MOCK_FULL_COLUMN_LIST with your actual feature order!
        return model, MOCK_FULL_COLUMN_LIST
    except FileNotFoundError:
        st.error("Error: 'best_ev_range_model.joblib' not found. Please ensure the file is in the application directory.")
        st.warning("Using a mock Linear Regression model for demonstration.")
        mock_model = LinearRegression()
        mock_model.fit(pd.DataFrame(np.random.rand(10, len(MOCK_FULL_COLUMN_LIST)), columns=MOCK_FULL_COLUMN_LIST), np.random.rand(10))
        return mock_model, MOCK_FULL_COLUMN_LIST
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None, None

model, FEATURE_COLUMNS = load_model_and_columns()

if model is None:
    st.stop()


# --- 3. INPUT TRANSFORMATION FUNCTION (CRITICAL) ---
def transform_input_to_array(raw_data: dict, feature_cols: list) -> np.ndarray:
    """
    Takes raw inputs and transforms them into the exact feature vector 
    (DataFrame row) required by the trained model.
    """
    # 1. Create a DataFrame with one row, initializing all known columns to 0
    input_df = pd.DataFrame(0, index=[0], columns=feature_cols)

    # 2. Fill in Numerical Features
    for col in NUMERICAL_COLS:
        input_df.loc[0, col] = raw_data[col]

    # 3. Fill in One-Hot Encoded Features
    # Note: This logic assumes 'RWD', 'A - City Car', 'NMC', and 'Other' were dropped (base categories)
    for feature, value in raw_data['categorical'].items():
        if value not in ['Other', 'RWD', 'A - City Car', 'NMC']: 
             one_hot_col = f'{feature}_{value}'
             if one_hot_col in feature_cols:
                 input_df.loc[0, one_hot_col] = 1

    return input_df.values


# --- 4. STREAMLIT UI (Simplified Layout) ---
st.set_page_config(
    page_title="EV Range Predictor",
    layout="centered", 
    page_icon="🔋"
)

st.title("🔋 EV Range Prediction App")
# Dynamically show the actual model used for prediction
st.markdown(f"Predict the WLTP Driving Range (km) using your best model: **{model.__class__.__name__}**.")

# Store raw inputs
raw_inputs = {'categorical': {}}

# Use a container for vertical stacking, similar to the example app
with st.container():
    
    st.header("Enter Vehicle Specifications")

    # --- NUMERICAL INPUTS ---
    st.subheader("Energy & Performance")
    raw_inputs['battery_capacity_kWh'] = st.number_input("1. Battery Capacity (kWh)", min_value=10.0, max_value=200.0, value=75.0, step=1.0)
    raw_inputs['fast_charging_power_kw_dc'] = st.number_input("2. DC Fast Charging Power (kW)", min_value=20.0, max_value=350.0, value=150.0, step=5.0)
    raw_inputs['torque_nm'] = st.number_input("3. Max Torque (Nm)", min_value=100, max_value=1500, value=450, step=10)
    raw_inputs['acceleration_0_100_s'] = st.number_input("4. 0-100 km/h (seconds) (Lower is faster)", min_value=2.0, max_value=20.0, value=7.0, step=0.1, format="%.1f")
    raw_inputs['top_speed_kmh'] = st.number_input("5. Top Speed (km/h)", min_value=100, max_value=300, value=180, step=5)

    st.subheader("Dimensions & Structure")
    raw_inputs['length_mm'] = st.number_input("6. Length (mm)", min_value=3000, max_value=6000, value=4700, step=50)
    raw_inputs['width_mm'] = st.number_input("7. Width (mm)", min_value=1500, max_value=2500, value=1900, step=10)
    raw_inputs['height_mm'] = st.number_input("8. Height (mm)", min_value=1300, max_value=2000, value=1650, step=10)
    raw_inputs['cargo_volume_l'] = st.number_input("9. Cargo Volume (L)", min_value=50, max_value=2000, value=500, step=10)
    raw_inputs['number_of_cells'] = st.number_input("10. Number of Battery Cells", min_value=50, max_value=1000, value=300, step=10)
    raw_inputs['towing_capacity_kg'] = st.number_input("11. Towing Capacity (kg)", min_value=0, max_value=3500, value=0, step=50) 

    # --- CATEGORICAL INPUTS ---
    st.subheader("Categorical Details")

    raw_inputs['categorical']['brand'] = st.selectbox("12. Brand", options=CATEGORICAL_MAPS['brand'], index=0)
    raw_inputs['categorical']['drivetrain'] = st.selectbox("13. Drivetrain", options=CATEGORICAL_MAPS['drivetrain'], index=0)
    raw_inputs['categorical']['segment'] = st.selectbox("14. Market Segment", options=CATEGORICAL_MAPS['segment'], index=1)
    raw_inputs['categorical']['car_body_type'] = st.selectbox("15. Car Body Type", options=CATEGORICAL_MAPS['car_body_type'], index=0)
    raw_inputs['categorical']['battery_type'] = st.selectbox("16. Battery Chemistry", options=CATEGORICAL_MAPS['battery_type'], index=0)
    raw_inputs['categorical']['fast_charge_port'] = st.selectbox("17. Fast Charge Port Type", options=CATEGORICAL_MAPS['fast_charge_port'], index=0)


# --- 5. PREDICTION BUTTON AND LOGIC ---

st.markdown("---")

# Predict Button
if st.button("Predict Driving Range (km)", type="primary"):
    
    with st.spinner('Calculating predicted range...'):
        try:
            # Transform the raw dictionary inputs into the correct numpy array format
            input_vector = transform_input_to_array(raw_inputs, FEATURE_COLUMNS)
            
            # 6. Prediction
            prediction = model.predict(input_vector)[0]
            
            # Ensure prediction is a positive number
            predicted_range = max(0, prediction)

            # 7. Display Result (using the success format similar to the example)
            st.success(f"🔋 Predicted WLTP Range is **{predicted_range:,.0f} km**.")
            st.markdown(f"**Prediction Model:** {model.__class__.__name__}")
            
            st.balloons()
            
        except Exception as e:
            st.error(f"An error occurred during prediction: {e}")
            st.warning("Please check your input values and verify that the model file is correctly loaded.")

st.sidebar.caption("Data Science Project: EV Range Prediction")