import numpy as np

def validate_signal(signal):
    if signal is None:
        raise ValueError("Signal is None")

    if len(signal) == 0:
        raise ValueError("Signal is empty")

    if not np.isfinite(signal).all():
        raise ValueError("Signal contains NaN or Inf")

    return True