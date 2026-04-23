# =========================
# features/feature_extractor.py
# =========================
import numpy as np
from scipy.stats import entropy

def extract_features(power):
    eps = 1e-12

    total_power = np.sum(power) + eps
    mean_power = np.mean(power)
    std_power = np.std(power)
    peak_power = np.max(power)

    par = peak_power / (mean_power + eps)

    norm = power / total_power
    spec_entropy = entropy(norm)

    threshold = mean_power + 3 * std_power
    peak_mask = power > threshold

    peak_count = np.sum(peak_mask)
    peak_energy_ratio = np.sum(power[peak_mask]) / total_power
    smooth_energy_ratio = np.sum(power[~peak_mask]) / total_power

    # 🔥 NEW decisive feature
    hump_spike_ratio = smooth_energy_ratio / (peak_energy_ratio + eps)

    return np.array([
        mean_power,
        std_power,
        peak_power,
        par,
        spec_entropy,
        peak_count,
        peak_energy_ratio,
        smooth_energy_ratio,
        hump_spike_ratio
    ])