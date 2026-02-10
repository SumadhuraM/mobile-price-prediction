import pandas as pd
import numpy as np
import streamlit as st
import warnings

from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier

warnings.filterwarnings("ignore")

st.title("📱 Mobile Price Prediction")

# ============================
# Train Model
# ============================
@st.cache_resource
def train_model():
    df = pd.read_csv("Mobile_data.csv")

    # Handle invalid values
    df["px_height"] = np.where(df["px_height"] == 0, 125, df["px_height"])
    df["sc_w"] = np.where(df["sc_w"] == 0, 2, df["sc_w"])

    # Outlier capping
    for col in ["fc", "px_height"]:
        q1 = df[col].quantile(0.25)
        q3 = df[col].quantile(0.75)
        iqr = q3 - q1
        lf = q1 - 1.5 * iqr
        uf = q3 + 1.5 * iqr
        df[col] = np.clip(df[col], lf, uf)

    X = df.drop(columns="Price")
    y = df["Price"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = KNeighborsClassifier(n_neighbors=5)
    model.fit(X_train, y_train)

    return model

model = train_model()

# ============================
# User Input
# ============================
st.subheader("Enter Mobile Specifications")

col1, col2, col3 = st.columns(3)

with col1:
    battery_power = st.number_input("Battery Power (mAh)", 500, 5000, 2000, step=50)
    clock_speed = st.number_input("Clock Speed (GHz)", 0.5, 3.0, 1.5, step=0.1)
    fc = st.number_input("Front Camera (MP)", 0, 32, 8)

with col2:
    int_memory = st.number_input("Internal Memory (GB)", 2, 512, 64)
    m_dep = st.number_input("Mobile Depth (cm)", 0.1, 1.0, 0.5, step=0.01)
    mobile_wt = st.number_input("Mobile Weight (g)", 80, 250, 150)

with col3:
    n_cores = st.number_input("Number of Cores", 1, 8, 4)
    pc = st.number_input("Primary Camera (MP)", 0, 108, 16)
    ram = st.number_input("RAM (MB)", 256, 16384, 4096, step=256)

col4, col5, col6 = st.columns(3)

with col4:
    px_height = st.number_input("Pixel Height", 0, 3000, 1280)
    px_width = st.number_input("Pixel Width", 0, 3000, 720)

with col5:
    sc_h = st.number_input("Screen Height (cm)", 5.0, 20.0, 14.0, step=0.1)
    sc_w = st.number_input("Screen Width (cm)", 5.0, 15.0, 7.0, step=0.1)

with col6:
    talk_time = st.number_input("Talk Time (hours)", 2, 24, 10)

# ============================
# Prediction
# ============================
input_data = np.array([[battery_power, clock_speed, fc, int_memory,
                        m_dep, mobile_wt, n_cores, pc, px_height,
                        px_width, ram, sc_h, sc_w, talk_time]])

st.markdown("---")

if st.button("🔮 Predict Mobile Price"):
    prediction = model.predict(input_data)[0]

    price_map = {
        0: "Low Price 💸",
        1: "Medium Price 💰",
        2: "High Price 💎",
        3: "Very High Price 👑"
    }

    st.subheader("Prediction Result")
    st.success(f"Predicted Mobile Price Category: **{price_map[prediction]}**")
