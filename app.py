import streamlit as st
import pandas as pd
import joblib

# Load model files
model = joblib.load("xgboost_house_price_model.pkl")
scaler = joblib.load("scaler.pkl")
model_columns = joblib.load("model_columns.pkl")

st.title("🏠 House Price Prediction App")

st.write("Enter house details below:")

# Example inputs (we will improve later)
overall_qual = st.number_input("Overall Quality (1-10)", min_value=1, max_value=10)
gr_liv_area = st.number_input("Ground Living Area (sq ft)", min_value=200)
garage_cars = st.number_input("Garage Cars", min_value=0, max_value=5)

if st.button("Predict Price"):

    input_data = pd.DataFrame([[overall_qual, gr_liv_area, garage_cars]],
                              columns=["OverallQual", "GrLivArea", "GarageCars"])

    # Add missing columns as 0
    for col in model_columns:
        if col not in input_data.columns:
            input_data[col] = 0

    input_data = input_data[model_columns]

    scaled_input = scaler.transform(input_data)

    prediction = model.predict(scaled_input)

    st.success(f"Predicted House Price: ₹ {round(prediction[0],2)}")
