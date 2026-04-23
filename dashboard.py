import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import time

from generator.iq_generator import generate_iq_signal
from generator.spectrum import compute_spectrum, compute_log_spectrum
from features.feature_extractor import extract_features
from ml.model_utils import load_model


# -----------------------------
# Setup
# -----------------------------
st.set_page_config(layout="wide")
st.title("🚀 AI Radio Telescope Dashboard")

model = load_model()
labels = ["Noise", "Solar", "RFI", "Solar+RFI"]

# -----------------------------
# UI Layout
# -----------------------------
col1, col2 = st.columns(2)

chart_placeholder = st.empty()

with col1:
    prediction_box = st.empty()
    snr_box = st.empty()

with col2:
    status_box = st.empty()


# -----------------------------
# Live Loop
# -----------------------------
while True:
    try:
        # Generate signal
        iq = generate_iq_signal()

        # Spectrum
        power = compute_spectrum(iq)
        log_power = compute_log_spectrum(power)

        # Features + Prediction
        features = extract_features(power)
        pred = model.predict([features])[0]
        label = labels[pred]

        # SNR
        snr = np.max(power) / (np.mean(power) + 1e-12)

        # -----------------------------
        # Plot
        # -----------------------------
        fig, ax = plt.subplots()
        ax.plot(log_power)
        ax.set_title(f"{label} | SNR: {snr:.2f}")
        ax.set_xlabel("Frequency Bin")
        ax.set_ylabel("Power (dB)")

        chart_placeholder.pyplot(fig)

        # -----------------------------
        # UI Updates
        # -----------------------------
        prediction_box.metric("Detected Signal", label)
        snr_box.metric("SNR", f"{snr:.2f}")

        if snr < 2:
            status = "🔴 Weak Signal"
        elif snr < 5:
            status = "🟡 Moderate"
        else:
            status = "🟢 Strong Signal"

        status_box.write(f"### System Status: {status}")

        time.sleep(0.5)

    except Exception as e:
        st.error(f"Error: {e}")
        break