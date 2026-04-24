import streamlit as st
import numpy as np
import pickle

# Load model and scaler
model = pickle.load(open("house_model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))

st.title("House Price Prediction")

# Inputs (VERY IMPORTANT ORDER)
sqft = st.number_input("Square Footage")
bed = st.number_input("Bedrooms")
bath = st.number_input("Bathrooms")
year = st.number_input("Year Built")
lot = st.number_input("Lot Size")
garage = st.number_input("Garage Size")
neigh = st.number_input("Neighborhood Quality")

if st.button("Predict"):
    
    data = np.array([[sqft, bed, bath, year, lot, garage, neigh]])
    
    # Apply SAME preprocessing as training
    data = np.log1p(data)
    data = scaler.transform(data)
    
    pred = model.predict(data)
    
    # Reverse log
    pred = np.expm1(pred)
    
    st.success(f"Predicted Price: {pred[0]:,.2f}")