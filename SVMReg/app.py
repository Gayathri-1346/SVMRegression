import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.metrics import mean_absolute_error, r2_score

# Page Config
st.set_page_config(page_title="SVR House Price Prediction", layout="centered")

# Custom Styling
st.markdown(
    """
    <style>
    .stApp {
        background-color: #f4f7fc;
    }

    h1 {
        color: #2c3e50;
        text-align: center;
    }

    .stButton>button {
        background-color: #4CAF50;
        color: white;
        border-radius: 10px;
        height: 3em;
        width: 100%;
        font-size: 18px;
    }
    </style>
    """,
    unsafe_allow_html=True
)

# Title
st.title("🏠 House Price Prediction using SVR")

# Load Dataset
@st.cache_data

def load_data():
    df = pd.read_csv("SVMReg/Housing.csv")
    return df


df = load_data()

# Encode Binary Columns
binary_cols = [
    'mainroad',
    'guestroom',
    'basement',
    'hotwaterheating',
    'airconditioning',
    'prefarea'
]

for col in binary_cols:
    df[col] = df[col].map({'yes': 1, 'no': 0})

# Furnishing Status Encoding
furnishing_map = {
    'furnished': 2,
    'semi-furnished': 1,
    'unfurnished': 0
}


df['furnishingstatus'] = df['furnishingstatus'].map(furnishing_map)

# Features and Target
X = df.drop('price', axis=1)
y = df['price']

# Split Data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Scaling
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Train SVR Model
model = SVR(kernel='rbf')
model.fit(X_train, y_train)

# Predictions
pred = model.predict(X_test)

# Metrics
mae = mean_absolute_error(y_test, pred)
r2 = r2_score(y_test, pred)

st.subheader("📊 Model Performance")
st.write(f"Mean Absolute Error: {mae:,.2f}")
st.write(f"R² Score: {r2:.2f}")

st.subheader("🏡 Enter House Details")

area = st.number_input("Area", min_value=500, max_value=20000, value=5000)
bedrooms = st.slider("Bedrooms", 1, 10, 3)
bathrooms = st.slider("Bathrooms", 1, 10, 2)
stories = st.slider("Stories", 1, 5, 2)
mainroad = st.selectbox("Main Road Access", ['yes', 'no'])
guestroom = st.selectbox("Guest Room", ['yes', 'no'])
basement = st.selectbox("Basement", ['yes', 'no'])
hotwaterheating = st.selectbox("Hot Water Heating", ['yes', 'no'])
airconditioning = st.selectbox("Air Conditioning", ['yes', 'no'])
parking = st.slider("Parking", 0, 5, 1)
prefarea = st.selectbox("Preferred Area", ['yes', 'no'])
furnishing = st.selectbox(
    "Furnishing Status",
    ['furnished', 'semi-furnished', 'unfurnished']
)

# Encode Inputs
mainroad = 1 if mainroad == 'yes' else 0
guestroom = 1 if guestroom == 'yes' else 0
basement = 1 if basement == 'yes' else 0
hotwaterheating = 1 if hotwaterheating == 'yes' else 0
airconditioning = 1 if airconditioning == 'yes' else 0
prefarea = 1 if prefarea == 'yes' else 0
furnishing = furnishing_map[furnishing]

# Input Data
input_data = np.array([[
    area,
    bedrooms,
    bathrooms,
    stories,
    mainroad,
    guestroom,
    basement,
    hotwaterheating,
    airconditioning,
    parking,
    prefarea,
    furnishing
]])

# Scale Input
input_data = scaler.transform(input_data)

# Predict
if st.button("Predict House Price"):
    prediction = model.predict(input_data)

    st.success(f"Estimated House Price: ₹ {prediction[0]:,.2f}")

