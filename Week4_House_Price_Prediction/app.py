import streamlit as st
import pandas as pd
import joblib

# Load trained model
model = joblib.load("house_price_model.pkl")

# Page configuration
st.set_page_config(page_title="House Price Prediction")

st.title("🏠 House Price Prediction System")
st.write("Enter house details to predict its price.")

# User inputs
area = st.number_input("Area (sq ft)", min_value=500, max_value=15000, value=5000)
bedrooms = st.number_input("Bedrooms", min_value=1, max_value=10, value=3)
bathrooms = st.number_input("Bathrooms", min_value=1, max_value=5, value=2)
stories = st.number_input("Stories", min_value=1, max_value=4, value=2)
parking = st.number_input("Parking spaces", min_value=0, max_value=3, value=1)

mainroad = st.selectbox("Main road", ["yes", "no"])
guestroom = st.selectbox("Guest room", ["yes", "no"])
basement = st.selectbox("Basement", ["yes", "no"])
hotwaterheating = st.selectbox("Hot water heating", ["yes", "no"])
airconditioning = st.selectbox("Air conditioning", ["yes", "no"])
prefarea = st.selectbox("Preferred area", ["yes", "no"])
furnishingstatus = st.selectbox(
    "Furnishing status",
    ["furnished", "semi-furnished", "unfurnished"]
)

if st.button("Predict House Price"):

    input_data = pd.DataFrame([{
        "area": area,
        "bedrooms": bedrooms,
        "bathrooms": bathrooms,
        "stories": stories,
        "mainroad": mainroad,
        "guestroom": guestroom,
        "basement": basement,
        "hotwaterheating": hotwaterheating,
        "airconditioning": airconditioning,
        "parking": parking,
        "prefarea": prefarea,
        "furnishingstatus": furnishingstatus
    }])

    input_encoded = pd.get_dummies(input_data, dtype=int)

    input_encoded = input_encoded.reindex(
        columns=model.feature_names_in_,
        fill_value=0
    )

    prediction = model.predict(input_encoded)

    st.success(f"Predicted House Price: {prediction[0]:,.2f}")