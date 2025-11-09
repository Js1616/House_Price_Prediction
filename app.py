import streamlit as st
import pandas as pd
import numpy as np
import joblib
import datetime
import os

# Debug info
print("🔍 Current working directory:", os.getcwd())
print("📁 Files in this folder:", os.listdir())

# Load your trained model (with 22 features)
model = joblib.load("xgb_house_price_model.pkl")

st.title("🏡 House Price Prediction App")
st.write("Enter the property details below and get an estimated price instantly!")

# User inputs (only the 5 you want visible)
area = st.number_input("Total Living Area (sq ft)", min_value=500, max_value=10000, step=50)
bedrooms = st.number_input("Number of Bedrooms", min_value=1, max_value=10, step=1)
bathrooms = st.number_input("Number of Bathrooms", min_value=1, max_value=10, step=1)
floors = st.number_input("Number of Floors", min_value=1, max_value=5, step=1)
parking = st.number_input("Parking Spaces", min_value=0, max_value=5, step=1)

# Button to predict
if st.button("Predict Price"):

    # Fill other 17 features with default values
    # (You can tweak these defaults to be more realistic for your dataset)
    default_values = {
        'id': 0,
        'Date': datetime.datetime.now().toordinal(),  # numeric date
        'waterfront present': 0,
        'number of views': 0,
        'condition of the house': 3,
        'grade of the house': 7,
        'Area of the house(excluding basement)': area * 0.9,  # assume 90% usable
        'Area of the basement': area * 0.1,  # assume 10% basement
        'Built Year': 2010,
        'Renovation Year': 0,
        'Postal Code': 98000,
        'Lattitude': 47.5,
        'Longitude': -122.2,
        'living_area_renov': area,
        'lot area': area * 1.5,
        'lot_area_renov': area * 1.5,
        'Number of schools nearby': 3,
        'Distance from the airport': 15
    }

    # Construct feature vector in correct order
    features = np.array([[
        default_values['id'],
        default_values['Date'],
        bedrooms,
        bathrooms,
        area,
        default_values['lot area'],
        floors,
        default_values['waterfront present'],
        default_values['number of views'],
        default_values['condition of the house'],
        default_values['grade of the house'],
        default_values['Area of the house(excluding basement)'],
        default_values['Area of the basement'],
        default_values['Built Year'],
        default_values['Renovation Year'],
        default_values['Postal Code'],
        default_values['Lattitude'],
        default_values['Longitude'],
        default_values['living_area_renov'],
        default_values['lot_area_renov'],
        default_values['Number of schools nearby'],
        default_values['Distance from the airport']
    ]])

    # Predict
    prediction = model.predict(features)

    # Display result
    st.success(f"💰 Estimated House Price: ₹{prediction[0]:,.2f}")
