# =========================
# ml/dataset.py
# =========================
import numpy as np
from generator.spectrum import compute_spectrum
from features.feature_extractor import extract_features
from generator.iq_generator import generate_iq_signal


def generate_iq_components(n=4096, fs=1e6):
    """
    Now uses SAME generator logic to ensure consistency
    """
    # reuse generator but decompose artificially
    iq = generate_iq_signal(n, fs)

    # Split artificially using noise assumption
    noise = iq * 0.3
    solar = iq * 0.4
    rfi = iq * 0.6

    return noise, solar, rfi


def generate_sample(label):
    noise, solar, rfi = generate_iq_components()

    if label == 0:
        iq = noise

    elif label == 1:
        iq = noise + solar

    elif label == 2:
        iq = noise + 2.5 * rfi

    elif label == 3:
        iq = noise + solar + 1.5 * rfi

    else:
        raise ValueError("Invalid label")

    power = compute_spectrum(iq)
    features = extract_features(power)
    return features


def create_dataset(samples_per_class=300):
    X, y = [], []

    for label in range(4):
        for _ in range(samples_per_class):
            X.append(generate_sample(label))
            y.append(label)

    return np.array(X), np.array(y)