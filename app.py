import streamlit as st
import pickle
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix
import matplotlib.pyplot as plt

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="AI Fraud Detection System",
    layout="wide"
)

# ---------------- CUSTOM CSS ----------------
st.markdown("""
<style>

.alert-box {
    background-color: #550000;
    color: white;
    padding: 20px;
    border-radius: 15px;
    text-align: center;
    font-size: 28px;
    font-weight: bold;
    border: 3px solid red;
    animation: blink 1s infinite;
    box-shadow: 0px 0px 20px red;
}

.glow-text {
    color: red;
    font-weight: bold;
    animation: glow 1.2s infinite;
}

@keyframes glow {
    0% {text-shadow: 0 0 5px red;}
    50% {text-shadow: 0 0 20px red;}
    100% {text-shadow: 0 0 5px red;}
}

@keyframes blink {
    0% {opacity: 1;}
    50% {opacity: 0.4;}
    100% {opacity: 1;}
}

.stApp {
    background-color: #0e1117;
    color: white;
}

.title {
    text-align: center;
    font-size: 42px;
    font-weight: bold;
    color: #00d4ff;
}

.card {
    background-color: #1c1f26;
    padding: 20px;
    border-radius: 15px;
    margin-bottom: 20px;
}

</style>
""", unsafe_allow_html=True)

# ---------------- LOAD MODEL ----------------
model = pickle.load(open("fraud_model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))

# ---------------- LOAD DATASET ----------------
try:
    data = pd.read_csv("creditcard.csv")
except:
    st.error("❌ creditcard.csv not found or empty")
    st.stop()

# ---------------- EVALUATION FUNCTION ----------------
@st.cache_data
def evaluate_model():
    X = data.drop("Class", axis=1)
    y = data["Class"]

    X_scaled = scaler.transform(X)

    y_pred = model.predict(X_scaled)

    acc = accuracy_score(y, y_pred)
    cm = confusion_matrix(y, y_pred)

    return acc, cm

# ---------------- SAMPLE DATA ----------------
fraud_samples = data[data["Class"] == 1].drop("Class", axis=1)
legit_samples = data[data["Class"] == 0].drop("Class", axis=1)

# ---------------- SESSION STATE ----------------
if "features" not in st.session_state:
    st.session_state.features = {f"V{i}": 0.0 for i in range(1, 29)}

if "time" not in st.session_state:
    st.session_state.time = 0.0

if "amount" not in st.session_state:
    st.session_state.amount = 0.0

# ---------------- HEADER ----------------
st.markdown(
    '<div class="title">🏦 AI Fraud Detection System</div>',
    unsafe_allow_html=True
)

st.write("---")

# ---------------- INFO ----------------
st.subheader("How It Works")

st.write("""
1. Input transaction data  
2. Scaling using StandardScaler  
3. Logistic Regression prediction  
4. Fraud / Legit classification  
""")

st.write("---")

# ---------------- MODEL PERFORMANCE ----------------
st.subheader("📊 Model Performance")

if st.button("Show Accuracy & Confusion Matrix"):

    acc, cm = evaluate_model()

    st.write(f"### Accuracy: {acc * 100:.2f}%")

    fig, ax = plt.subplots()

    ax.imshow(cm, cmap="Blues")

    ax.set_title("Confusion Matrix")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")

    for i in range(len(cm)):
        for j in range(len(cm)):
            ax.text(j, i, cm[i, j],
                    ha="center", va="center")

    st.pyplot(fig)

st.write("---")

# ---------------- SAMPLE LOADERS ----------------
col1, col2, col3 = st.columns(3)

with col1:
    if st.button("🔴 Load Fraud Sample"):

        sample = fraud_samples.sample(1).iloc[0]

        st.session_state.time = float(sample["Time"])
        st.session_state.amount = float(sample["Amount"])

        for i in range(1, 29):
            st.session_state.features[f"V{i}"] = float(sample[f"V{i}"])

        st.rerun()

with col2:
    if st.button("🟢 Load Legit Sample"):

        sample = legit_samples.sample(1).iloc[0]

        st.session_state.time = float(sample["Time"])
        st.session_state.amount = float(sample["Amount"])

        for i in range(1, 29):
            st.session_state.features[f"V{i}"] = float(sample[f"V{i}"])

        st.rerun()

with col3:
    if st.button("🔄 Reset"):

        st.session_state.time = 0.0
        st.session_state.amount = 0.0

        for i in range(1, 29):
            st.session_state.features[f"V{i}"] = 0.0

        st.rerun()

st.write("---")

# ---------------- INPUTS ----------------
st.subheader("Transaction Features")

time = st.slider(
    "Time",
    0.0,
    200000.0,
    value=st.session_state.time
)

amount = st.slider(
    "Amount",
    0.0,
    5000.0,
    value=st.session_state.amount
)

inputs = []

for i in range(1, 29):

    key = f"V{i}"

    value = st.slider(
        f"V{i}",
        -10.0,
        10.0,
        value=float(st.session_state.features[key]),
        key=key
    )

    inputs.append(value)

st.write("---")

# ---------------- PREDICTION ----------------
if st.button("🔍 Predict Transaction"):

    final_input = np.array(
        [time] + inputs + [amount]
    ).reshape(1, -1)

    input_data = scaler.transform(final_input)

    prediction = model.predict(input_data)

    prob = model.predict_proba(input_data)[0][1]

    # DEBUG
    st.write("Prediction Value:", prediction[0])
    st.write("Probability:", prob)

    if prediction[0] == 1:

        st.markdown("""
        <div class="alert-box">
            🚨 FRAUD DETECTED ❌<br>
            TRANSACTION DECLINED
        </div>
        """, unsafe_allow_html=True)

    else:

        st.markdown("""
        <div class="card">
            💳 TRANSACTION APPROVED ✅
        </div>
        """, unsafe_allow_html=True)

    st.write(f"### ⚠ Fraud Risk Score: {prob * 100:.2f}%")

    # Risk Levels
    if prob < 0.3:
        st.success("LOW RISK TRANSACTION")
    elif prob < 0.7:
        st.warning("MEDIUM RISK TRANSACTION")
    else:
        st.error("HIGH RISK TRANSACTION")

    # Final Result
    if prediction[0] == 1:

        st.markdown("""
        <div class="alert-box">
            🚨 FRAUD DETECTED ❌<br>
            TRANSACTION DECLINED
        </div>
        """, unsafe_allow_html=True)

    else:

        st.markdown("""
        <div class="card">
            💳 TRANSACTION APPROVED ✅
        </div>
        """, unsafe_allow_html=True)

st.write("---")