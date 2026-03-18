# ============================================================
#  House Price Predictor — Beginner ML Project
#  Uses: scikit-learn, pandas, matplotlib
#  Run:  pip install scikit-learn pandas matplotlib
#        python house_price_predictor.py
# ============================================================
 
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
 
# ── STEP 1: Create a simple dataset ──────────────────────────
# Each row is a house: [size_sqft, bedrooms, age_years, price_$]
 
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
print("── Dataset (first 5 rows) ──")
print(df.head(), "\n")
 
# ── STEP 2: Split into features (X) and target (y) ───────────
# X = what we know about the house
# y = the price we want to predict
 
X = df[["size_sqft", "bedrooms", "age_years"]]
y = df["price"]
 
# ── STEP 3: Split into training and testing sets ──────────────
# We train on 80% of data, test on the remaining 20%
 
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
 
print(f"Training samples : {len(X_train)}")
print(f"Testing  samples : {len(X_test)}\n")
 
# ── STEP 4: Train the model ───────────────────────────────────
# Linear Regression finds the best straight-line relationship
 
model = LinearRegression()
model.fit(X_train, y_train)
 
print("── What the model learned ──")
for feature, coef in zip(X.columns, model.coef_):
    print(f"  {feature:15s}: ${coef:,.0f} per unit")
print(f"  {'base price':15s}: ${model.intercept_:,.0f}\n")
 
# ── STEP 5: Evaluate the model ────────────────────────────────
y_pred = model.predict(X_test)
 
mae = mean_absolute_error(y_test, y_pred)
r2  = r2_score(y_test, y_pred)
 
print("── Model performance ──")
print(f"  Mean Absolute Error : ${mae:,.0f}")
print(f"  (on average, predictions are off by this amount)")
print(f"  R² Score            : {r2:.2f}")
print(f"  (1.0 = perfect, 0.0 = no better than guessing)\n")
 
# ── STEP 6: Predict a new house ──────────────────────────────
new_house = pd.DataFrame({
    "size_sqft": [1750],
    "bedrooms":  [3],
    "age_years": [5]
})
 
predicted_price = model.predict(new_house)[0]
print("── Predict your own house ──")
print(f"  Size   : 1,750 sqft")
print(f"  Beds   : 3 bedrooms")
print(f"  Age    : 5 years old")
print(f"  Predicted price: ${predicted_price:,.0f}\n")
 
# ── STEP 7: Visualise predictions vs actual ───────────────────
plt.figure(figsize=(8, 5))
plt.scatter(y_test, y_pred, color="#1D9E75", edgecolors="white", s=80, linewidth=1)
plt.plot([y.min(), y.max()], [y.min(), y.max()], "--", color="#888", linewidth=1.2)
plt.xlabel("Actual Price ($)")
plt.ylabel("Predicted Price ($)")
plt.title("Predicted vs Actual House Prices")
plt.tight_layout()
plt.savefig("predictions_vs_actual.png", dpi=150)
# plt.show()  # Commented out so it doesn't crash headless environments like Streamlit
print("Chart saved as predictions_vs_actual.png")
 
# ── CHALLENGE IDEAS ───────────────────────────────────────────
# 1. Add more features: number of bathrooms, garage (yes/no)
# 2. Try a different model: from sklearn.tree import DecisionTreeRegressor
# 3. Use a real dataset: sklearn.datasets.fetch_california_housing()
# 4. Add a loop so the user can type in house details and get a price
