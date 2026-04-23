# =========================
# generator/iq_generator.py
# =========================
import numpy as np
from config import *

def generate_iq_signal(n=N_SAMPLES, fs=FS):
    """
    Generate SDR-like complex IQ signal with:
    - Thermal noise
    - Broadband solar signal (TRUE hump in spectrum)
    - Narrowband RFI (spikes)
    """

    if n <= 0 or fs <= 0:
        raise ValueError("Invalid sampling parameters")

    # -----------------------------
    # 1. Thermal Noise
    # -----------------------------
    noise_std = np.random.uniform(0.5, 1.2)
    noise = (
        np.random.normal(0, noise_std, n) +
        1j * np.random.normal(0, noise_std, n)
    )

    # -----------------------------
    # 2. Solar (TRUE broadband via frequency shaping)
    # -----------------------------
    try:
        freqs = np.fft.fftfreq(n, d=1/fs)

        center = np.random.uniform(-2e5, 2e5)
        width = np.random.uniform(5e4, 2e5)

        # Gaussian hump in frequency domain
        hump = np.exp(-0.5 * ((freqs - center) / width) ** 2)

        phase = np.exp(1j * np.random.uniform(0, 2*np.pi, n))
        spectrum = hump * phase

        solar = np.fft.ifft(spectrum)

        solar *= np.random.uniform(0.4, 0.8)

    except Exception:
        solar = np.zeros(n, dtype=complex)

    # -----------------------------
    # 3. RFI (narrowband spikes)
    # -----------------------------
    rfi = np.zeros(n, dtype=complex)

    try:
        t = np.arange(n) / fs
        for _ in range(np.random.randint(2, 6)):
            f = np.random.uniform(RFI_BAND[0], RFI_BAND[1])
            amp = np.random.uniform(2.0, 6.0)
            rfi += amp * np.exp(1j * 2 * np.pi * f * t)

    except Exception:
        rfi = np.zeros(n, dtype=complex)

    # -----------------------------
    # Combine
    # -----------------------------
    iq_signal = noise + solar + rfi

    max_val = np.max(np.abs(iq_signal))
    if max_val > 0 and np.isfinite(max_val):
        iq_signal = iq_signal / max_val

    if not np.isfinite(iq_signal).all():
        raise ValueError("Generated IQ contains NaN or Inf")

    return iq_signal