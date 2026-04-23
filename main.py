import matplotlib.pyplot as plt

from generator.iq_generator import generate_iq_signal
from generator.spectrum import compute_spectrum, compute_log_spectrum
from utils.validation import validate_signal
from features.feature_extractor import extract_features
from ml.model_utils import load_model


def main():
    plt.ion()

    model = load_model()
    labels = ["Noise", "Solar", "RFI", "Solar+RFI"]

    while True:
        try:
            # -------------------------
            # Step 1: Generate IQ signal
            # -------------------------
            iq = generate_iq_signal()

            # Validate
            validate_signal(iq)

            # -------------------------
            # Step 2: Compute spectrum
            # -------------------------
            power = compute_spectrum(iq)
            log_power = compute_log_spectrum(power)

            # -------------------------
            # Step 3: Extract features
            # -------------------------
            features = extract_features(power)

            # -------------------------
            # Step 4: AI Prediction
            # -------------------------
            prediction = model.predict([features])[0]
            print("Detected:", labels[prediction])

            # -------------------------
            # Step 5: Visualization
            # -------------------------
            plt.clf()
            plt.plot(log_power)
            plt.title(f"Simulated SDR Spectrum (dB) | {labels[prediction]}")
            plt.xlabel("Frequency Bin")
            plt.ylabel("Power (dB)")
            plt.pause(0.1)

        except Exception as e:
            print("Error:", e)


if __name__ == "__main__":
    main()