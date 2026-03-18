import streamlit as st
import pandas as pd
from sklearn.linear_model import LinearRegression

# Set up page
st.set_page_config(page_title="House Price Predictor", page_icon="🏠")

st.title("🏠 House Price Predictor")
st.write("Enter the details of a house to predict its price using our simple Linear Regression model.")

@st.cache_resource
def train_model():
    data = {
        "size_sqft": [850, 1000, 1200, 1500, 1800, 2000, 2200, 2500, 3000, 3500,
                      900,  1100, 1350, 1600, 1750, 2100, 2400, 2700, 3200, 3800],
        "bedrooms":  [1,    2,    2,    3,    3,    3,    4,    4,    5,    5,
                      1,    2,    2,    3,    3,    4,    4,    4,    5,    5],
        "age_years": [20,   15,   10,   5,    8,    3,    12,   2,    1,    7,
                      25,   18,   6,    9,    4,    11,   3,    6,    2,    1],
        "price":     [150000, 185000, 210000, 270000, 310000, 360000, 390000,
                      450000, 550000, 640000, 140000, 175000, 230000, 285000,
                      305000, 375000, 430000, 475000, 570000, 680000]
    }
    df = pd.DataFrame(data)
    X = df[["size_sqft", "bedrooms", "age_years"]]
    y = df["price"]
    
    model = LinearRegression()
    model.fit(X, y)
    return model

model = train_model()

# Sidebar for inputs
st.sidebar.header("House Details")
size_sqft = st.sidebar.slider("Size (sqft)", min_value=500, max_value=5000, value=1500, step=50)
bedrooms = st.sidebar.slider("Bedrooms", min_value=1, max_value=10, value=3, step=1)
age_years = st.sidebar.slider("Age (years)", min_value=0, max_value=100, value=10, step=1)

# Display user input
st.subheader("Your Input:")
col1, col2, col3 = st.columns(3)
col1.metric("Size", f"{size_sqft} sqft")
col2.metric("Bedrooms", f"{bedrooms}")
col3.metric("Age", f"{age_years} yrs")

# Predict
new_house = pd.DataFrame({
    "size_sqft": [size_sqft],
    "bedrooms":  [bedrooms],
    "age_years": [age_years]
})

predicted_price = model.predict(new_house)[0]

st.subheader("Predicted Price:")
st.markdown(f"### 💰 ${predicted_price:,.0f}")
st.write("This prediction is based on the data points available in the internal dataset.")
