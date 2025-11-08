
import numpy as np
import pandas as pd
import streamlit as st
import joblib

st.set_page_config(page_title="Power Demand Prediction", page_icon="⚡", layout="centered")

@st.cache_resource
def load_artifacts():
    model = joblib.load('xmodel.pkl')
    scaler = joblib.load('scaler.pkl')
    feature_names = joblib.load('features.pkl')
    return model, scaler, feature_names

st.title('⚡ Power Demand Prediction (PDP)')
st.write('Adjust environmental and temporal conditions to predict expected power demand.')

st.write("---")

# Sidebar inputs
st.sidebar.header("Input Parameters")

Temperature = st.sidebar.slider('Temperature (°C)', -40.0, 85.0, 25.0)
Humidity = st.sidebar.slider('Humidity % RH (non-condensing)', 10.0, 90.0, 30.0)
WindSpeed = st.sidebar.slider('Wind Speed (KM/h)', 0.0, 118.0, 10.0)
GeneralDiffuseFlows = st.sidebar.slider('General Diffuse Flows (W/m²)', 50.0, 500.0, 200.0)
diffuseflows = st.sidebar.slider('Diffuse Flows (W/m²)', 50.0, 500.0, 200.0)

st.sidebar.write("---")
hour = st.sidebar.slider('Hour', 0, 23, 12)
dayofweek = st.sidebar.slider('Day of Week (0=Mon,6=Sun)', 0, 6, 2)
month = st.sidebar.slider('Month', 1, 12, 6)
year = st.sidebar.slider('Year', 2000, 2027, 2025)
weekend = st.sidebar.selectbox('Weekend', [0,1], index=0)
lag_1 = st.sidebar.number_input('Lag 1', value=0.0)

# Prepare input
data = {
    'Temperature': Temperature,
    'Humidity': Humidity,
    'Wind Speed': WindSpeed,
    'general diffuse flows': GeneralDiffuseFlows,
    'diffuse flows': diffuseflows,
    'hour': hour,
    'dayofweek': dayofweek,
    'Month': month,
    'year': year,
    'is_weekend': weekend,
    'lag_1': lag_1
}

input_data = pd.DataFrame([data])

model, scaler, feature_names = load_artifacts()

# Scale required numeric features
scaled_data = scaler.transform(input_data[['Temperature','Humidity','Wind Speed',
                                           'general diffuse flows','diffuse flows','lag_1']])

input_data[['Temperature','Humidity','Wind Speed',
            'general diffuse flows','diffuse flows','lag_1']] = scaled_data

# Prediction button
if st.button("Predict Power Demand"):
    prediction = model.predict(input_data[feature_names])[0]
    st.success(f'🔌 **Predicted Power Demand:** {prediction:.2f} kW')

    # Generate hourly prediction chart
st.write("### Power Demand Across the Day (with same conditions)")

hourly_data = input_data.copy()

    # Create a DataFrame for all 24 hours
hours = list(range(24))
hourly_data = pd.concat([input_data] * 24, ignore_index=True)
hourly_data['hour'] = hours

    # Scale numeric columns again for prediction
hourly_scaled = scaler.transform(hourly_data[['Temperature','Humidity','Wind Speed',
                                                  'general diffuse flows','diffuse flows','lag_1']])
hourly_data[['Temperature','Humidity','Wind Speed',
                 'general diffuse flows','diffuse flows','lag_1']] = hourly_scaled

    # Predict for each hour
hourly_data['Predicted Demand (kW)'] = model.predict(hourly_data[feature_names])

    # Display line chart
st.line_chart(hourly_data[['hour', 'Predicted Demand (kW)']].set_index('hour'))
st.write("The chart above shows the predicted power demand for each hour of the day based on the selected conditions.")
# About section
if st.button("About"):
    st.info("""
    **Power Demand Prediction (PDP)** is an interactive web application designed to forecast power consumption based on various environmental and temporal factors. 
    It leverages machine learning techniques to provide accurate predictions, helping users make informed decisions about energy usage.

    **Technologies Used:**
    - Python
    - Streamlit
    - Scikit-learn
    - XGBoost
    - Pandas & NumPy

    **Developer:**
    Waf Solutions
    """)
    st.write("---")
    st.markdown("<small>Developed by **Waf Solutions**</small>", unsafe_allow_html=True)





