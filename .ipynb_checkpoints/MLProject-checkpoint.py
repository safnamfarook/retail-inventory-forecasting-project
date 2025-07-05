import streamlit as st
import joblib
import numpy as np
from PIL import Image

st.title("Retail Store Inventory Forescasting")
st.header("Leveraging Data Insights to Forecast Retail Inventory and Optimize Store Operations")
st.subheader("Predicting Future Product Demand")

st.image(Image.open(r"/Users/safna/Desktop/Study Materials/DS Techolas/Projects/ML/data_pic.jpg"))

# Load model and encoders
try:
    model = joblib.load("MLProject.pk1")
    scaler = joblib.load("scaler.pk1")
    le_region = joblib.load("le1.pk1")
    le_weather = joblib.load("le2.pk1")
    le_season = joblib.load("le3.pk1")
except Exception as e:
    st.error(f"Error loading model or preprocessing files: {e}")
    st.stop()

# Input Form
with st.form("prediction_form"):
    category = st.selectbox("Product Category:", ["Groceries", "Toys", "Electronics", "Furniture", "Clothing"])
    region = st.selectbox("Region:", le_region.classes_.tolist())
    inventory_level = st.number_input("Inventory Level:", min_value=0.0)
    units_sold = st.number_input("Actual Units Sold:", min_value=0.0)
    units_ordered = st.number_input("Planned Units Ordered:", min_value=0.0)
    price = st.number_input("Price:", min_value=0.0)
    discount = st.number_input("Discount:", min_value=0.0)
    weather = st.selectbox("Weather Condition:", le_weather.classes_.tolist())
    holiday = st.selectbox("Is it a Holiday?", ["Yes", "No"])
    competitor_price = st.number_input("Competitor Pricing:", min_value=0.0)
    seasonality = st.selectbox("Season:", le_season.classes_.tolist())
    
    submit = st.form_submit_button("Predict")

if submit:
    try:
        cat_map = {"Groceries": 0, "Toys": 1, "Electronics": 2, "Furniture": 3, "Clothing": 4}
        category_val = cat_map[category]
        holiday_val = 1 if holiday == "Yes" else 0
        region_val = le_region.transform([region])[0]
        weather_val = le_weather.transform([weather])[0]
        season_val = le_season.transform([seasonality])[0]
        holiday_val = 1 if holiday == "Yes" else 0
    
        features = np.array([[category_val, region_val, weather_val, season_val,
                      inventory_level, price, discount, competitor_price,
                      units_sold, holiday_val, units_ordered]])
        
        features_scaled = scaler.transform(features)

        prediction = model.predict(features_scaled)[0]
        st.success(f"Predicted Demand Forecast: **{prediction:.2f}**")
        
    except Exception as e:
        st.error(f"Prediction failed: {e}")