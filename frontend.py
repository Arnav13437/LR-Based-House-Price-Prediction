import streamlit as st
import pandas as pd

# Import the trained model from your main ML script
from main import model

# Set up page
st.set_page_config(page_title="House Price Predictor", page_icon="🏠")

st.title("🏠 House Price Predictor")
st.write("Enter the details of a house to predict its price using the Linear Regression model from `main.py`.")

# Sidebar for inputs
st.sidebar.header("House Details")
size_sqft = st.sidebar.number_input("Size (sqft)", min_value=500, max_value=5000, value=1500, step=50)
bedrooms = st.sidebar.number_input("Bedrooms", min_value=1, max_value=10, value=3, step=1)
age_years = st.sidebar.number_input("Age (years)", min_value=0, max_value=100, value=10, step=1)

# Display user input
st.subheader("Your Input:")
col1, col2, col3 = st.columns(3)
col1.metric("Size", f"{size_sqft} sqft")
col2.metric("Bedrooms", f"{bedrooms}")
col3.metric("Age", f"{age_years} yrs")

# Format input as a DataFrame for the model
new_house = pd.DataFrame({
    "size_sqft": [size_sqft],
    "bedrooms":  [bedrooms],
    "age_years": [age_years]
})

# Predict using the model
predicted_price = model.predict(new_house)[0]

st.subheader("Predicted Price:")
st.markdown(f"### 💰 ${predicted_price:,.0f}")
