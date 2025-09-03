# app.py
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error
import math

# ---------------------------
# Utility function: RMSE
# ---------------------------
def rmse(y_true, y_pred):
    return math.sqrt(mean_squared_error(y_true, y_pred))

# ---------------------------
# App Title
# ---------------------------
st.title("🏠 California Housing Price Prediction")
st.markdown("This app builds ML models to predict **median house values** in California districts.")

# ---------------------------
# Upload Data
# ---------------------------
uploaded_file = st.file_uploader("Upload housing.csv or housing.xlsx", type=["csv", "xlsx"])

if uploaded_file:
    # Load dataset
    if uploaded_file.name.endswith("csv"):
        df = pd.read_csv(uploaded_file)
    else:
        df = pd.read_excel(uploaded_file)

    st.subheader("📊 Raw Data (first 10 rows)")
    st.write(df.head(10))

    # Features / Target
    X = df.drop(columns=["median_house_value"])
    y = df["median_house_value"]

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Preprocessor
    numeric_features = ["longitude","latitude","housing_median_age","total_rooms","total_bedrooms",
                        "population","households","median_income"]
    categorical_features = ["ocean_proximity"]

    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="mean")),
        ("scaler", StandardScaler())
    ])
    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features)
        ]
    )

    # Sidebar model choice
    st.sidebar.header("⚙️ Model Settings")
    model_choice = st.sidebar.selectbox("Choose Model", ["Linear Regression", "Decision Tree", "Random Forest"])
    
    if model_choice == "Linear Regression":
        model = LinearRegression()
    elif model_choice == "Decision Tree":
        model = DecisionTreeRegressor(random_state=42)
    else:
        n_estimators = st.sidebar.slider("Number of Trees (Random Forest)", 50, 500, 200, 50)
        model = RandomForestRegressor(n_estimators=n_estimators, random_state=42, n_jobs=-1)

    # Build pipeline
    pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("model", model)
    ])

    # Train
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)
    score_rmse = rmse(y_test, y_pred)

    st.subheader("📈 Model Performance")
    st.write(f"**Selected Model:** {model_choice}")
    st.write(f"**RMSE:** {score_rmse:,.2f}")

    # Bonus: median_income regression
    st.subheader("📊 Bonus: Regression with median_income")
    X_train_income = X_train[["median_income"]]
    X_test_income = X_test[["median_income"]]

    scaler_income = StandardScaler()
    X_train_scaled = scaler_income.fit_transform(X_train_income)
    X_test_scaled = scaler_income.transform(X_test_income)

    lin_income = LinearRegression()
    lin_income.fit(X_train_scaled, y_train)

    # Training plot
    fig, ax = plt.subplots()
    ax.scatter(X_train_scaled, y_train, alpha=0.4, label="Train data")
    x_line = np.linspace(X_train_scaled.min(), X_train_scaled.max(), 200).reshape(-1, 1)
    y_line = lin_income.predict(x_line)
    ax.plot(x_line, y_line, color="red", label="Fitted line")
    ax.set_xlabel("median_income (scaled)")
    ax.set_ylabel("median_house_value")
    ax.set_title("Train Data")
    ax.legend()
    st.pyplot(fig)

    # Test plot
    fig, ax = plt.subplots()
    ax.scatter(X_test_scaled, y_test, alpha=0.4, label="Test data")
    ax.plot(x_line, y_line, color="red", label="Fitted line")
    ax.set_xlabel("median_income (scaled)")
    ax.set_ylabel("median_house_value")
    ax.set_title("Test Data")
    ax.legend()
    st.pyplot(fig)

    # ---------------------------
    # Prediction section
    # ---------------------------
    st.subheader("🔮 Make Your Own Prediction")
    longitude = st.number_input("Longitude", float(df["longitude"].min()), float(df["longitude"].max()))
    latitude = st.number_input("Latitude", float(df["latitude"].min()), float(df["latitude"].max()))
    housing_median_age = st.number_input("Housing Median Age", int(df["housing_median_age"].min()), int(df["housing_median_age"].max()))
    total_rooms = st.number_input("Total Rooms", int(df["total_rooms"].min()), int(df["total_rooms"].max()))
    total_bedrooms = st.number_input("Total Bedrooms", int(df["total_bedrooms"].min()), int(df["total_bedrooms"].max()))
    population = st.number_input("Population", int(df["population"].min()), int(df["population"].max()))
    households = st.number_input("Households", int(df["households"].min()), int(df["households"].max()))
    median_income = st.number_input("Median Income", float(df["median_income"].min()), float(df["median_income"].max()))
    ocean_proximity = st.selectbox("Ocean Proximity", df["ocean_proximity"].unique())

    if st.button("Predict House Price"):
        input_df = pd.DataFrame({
            "longitude":[longitude],
            "latitude":[latitude],
            "housing_median_age":[housing_median_age],
            "total_rooms":[total_rooms],
            "total_bedrooms":[total_bedrooms],
            "population":[population],
            "households":[households],
            "median_income":[median_income],
            "ocean_proximity":[ocean_proximity]
        })
        pred_price = pipeline.predict(input_df)[0]
        st.success(f"🏡 Predicted Median House Value: ${pred_price:,.0f}")
else:
    st.warning("Please upload housing.csv or housing.xlsx file to start.")
