# =========================
# ml/dataset.py  — v2 (no data leakage)
# =========================
"""
Each class is generated from scratch using independent signal components.
No shared IQ source between classes → no data leakage.

Class definitions
-----------------
0 · Noise       — thermal noise only
1 · Solar       — thermal noise + broadband solar hump
2 · RFI         — thermal noise + narrowband spikes
3 · Solar+RFI   — thermal noise + solar hump + RFI spikes
"""

import numpy as np
from config import FS, N_SAMPLES, SOLAR_BAND, RFI_BAND
from generator.spectrum import compute_spectrum
from features.feature_extractor import extract_features


# ── private component generators ─────────────────────────────────────────────

def _make_noise(n: int, fs: float) -> np.ndarray:
    """Thermal (complex Gaussian) noise with randomised power level."""
    std = np.random.uniform(0.5, 1.2)
    return (
        np.random.normal(0, std, n) +
        1j * np.random.normal(0, std, n)
    )


def _make_solar(n: int, fs: float) -> np.ndarray:
    """
    Broadband solar emission: Gaussian hump shaped in the frequency domain,
    then iFFT'd to a time-domain complex signal.
    Centre and width are randomised each call for dataset diversity.
    """
    freqs = np.fft.fftfreq(n, d=1.0 / fs)
    centre = np.random.uniform(-2e5, 2e5)
    width  = np.random.uniform(5e4, 2e5)

    hump    = np.exp(-0.5 * ((freqs - centre) / width) ** 2)
    phase   = np.exp(1j * np.random.uniform(0, 2 * np.pi, n))
    solar   = np.fft.ifft(hump * phase)
    solar  *= np.random.uniform(0.5, 1.2)          # randomise amplitude
    return solar


def _make_rfi(n: int, fs: float) -> np.ndarray:
    """
    Narrowband RFI: 2–6 sinusoidal spikes at random frequencies inside
    the RFI band, each with a random amplitude.
    """
    t   = np.arange(n) / fs
    rfi = np.zeros(n, dtype=complex)
    for _ in range(np.random.randint(2, 7)):
        f   = np.random.uniform(RFI_BAND[0], RFI_BAND[1])
        amp = np.random.uniform(2.0, 6.0)
        rfi += amp * np.exp(1j * 2 * np.pi * f * t)
    return rfi


def _normalise(iq: np.ndarray) -> np.ndarray:
    """Scale to unit peak amplitude; raise if non-finite."""
    peak = np.max(np.abs(iq))
    if peak > 0 and np.isfinite(peak):
        iq = iq / peak
    if not np.isfinite(iq).all():
        raise ValueError("IQ signal contains NaN/Inf after normalisation.")
    return iq


# ── public API ────────────────────────────────────────────────────────────────

def generate_sample(label: int) -> np.ndarray:
    """
    Generate one feature vector for the given class label.
    Every call produces a statistically independent sample.

    Parameters
    ----------
    label : int
        0 = Noise, 1 = Solar, 2 = RFI, 3 = Solar+RFI

    Returns
    -------
    np.ndarray  shape (9,)
    """
    n, fs = N_SAMPLES, FS

    noise = _make_noise(n, fs)

    if label == 0:
        iq = noise

    elif label == 1:
        iq = noise + _make_solar(n, fs)

    elif label == 2:
        iq = noise + _make_rfi(n, fs)

    elif label == 3:
        iq = noise + _make_solar(n, fs) + _make_rfi(n, fs)

    else:
        raise ValueError(f"Invalid label {label!r}. Expected 0–3.")

    iq    = _normalise(iq)
    power = compute_spectrum(iq)
    return extract_features(power)


def create_dataset(samples_per_class: int = 300):
    """
    Build a balanced dataset with `samples_per_class` samples for each of
    the four signal classes.

    Returns
    -------
    X : np.ndarray  shape (4 * samples_per_class, 9)
    y : np.ndarray  shape (4 * samples_per_class,)
    """
    X, y = [], []
    for label in range(4):
        for _ in range(samples_per_class):
            X.append(generate_sample(label))
            y.append(label)
    return np.array(X), np.array(y)