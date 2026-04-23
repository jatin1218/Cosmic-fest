import numpy as np

def compute_spectrum(iq_signal):
    """
    Convert IQ signal → Power spectrum
    """

    if iq_signal is None or len(iq_signal) == 0:
        raise ValueError("Empty IQ signal")

    if not np.iscomplexobj(iq_signal):
        raise TypeError("IQ signal must be complex")

    # FFT
    fft_data = np.fft.fft(iq_signal)

    # Shift zero freq to center
    fft_data = np.fft.fftshift(fft_data)

    # Power spectrum
    power = np.abs(fft_data) ** 2

    # Avoid log(0) issues later
    power = np.where(power == 0, 1e-12, power)

    return power


def compute_log_spectrum(power):
    """
    Convert power → dB scale
    """
    return 10 * np.log10(power)