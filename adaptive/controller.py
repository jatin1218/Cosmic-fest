# =========================
# adaptive/controller.py
# =========================
"""
Adaptive Parameter Optimisation Controller
-------------------------------------------
Implements the closed-loop feedback loop described in the concept note:

    "The system continuously monitors incoming signals and dynamically
     adjusts amplifier gain, frequency band selection, and digital filter
     parameters to ensure optimal signal clarity."

The controller tracks a rolling SNR history and emits parameter
recommendations every `window` frames. These can be applied to the
hardware (SDR gain register) or used purely in software (filter width,
detection threshold).

Usage
-----
    ctrl = AdaptiveController()

    # inside the live loop:
    snr = compute_snr(power)
    params = ctrl.update(snr, label)

    # apply software params:
    filtered_power = ctrl.apply_filter(power, params)
"""

from __future__ import annotations

import logging
from collections import deque
from dataclasses import dataclass, field

import numpy as np

log = logging.getLogger(__name__)


# ── parameter dataclass ───────────────────────────────────────────────────────

@dataclass
class AdaptiveParams:
    """
    Current system parameters recommended by the controller.

    gain_db         : virtual amplifier gain in dB (0–30)
    filter_width_hz : Gaussian smoothing filter width in frequency bins
    peak_threshold  : multiplier for spike-rejection threshold (σ-based)
    snr_avg         : rolling average SNR over the last window
    status          : human-readable status string
    """
    gain_db         : float = 15.0
    filter_width_hz : float = 10.0
    peak_threshold  : float = 3.0
    snr_avg         : float = 0.0
    status          : str   = "INIT"


# ── controller ────────────────────────────────────────────────────────────────

class AdaptiveController:
    """
    Stateful adaptive controller.  Thread-safe for read access; call
    `update()` from the main loop thread only.

    Parameters
    ----------
    window : int
        Number of frames in the rolling SNR window (default 20).
    """

    GAIN_RANGE         = (0.0,  30.0)   # dB
    FILTER_WIDTH_RANGE = (3.0,  40.0)   # frequency bins
    THRESHOLD_RANGE    = (2.0,   6.0)   # σ multiplier

    def __init__(self, window: int = 20) -> None:
        self._window   : int          = window
        self._snr_hist : deque[float] = deque(maxlen=window)
        self._lbl_hist : deque[int]   = deque(maxlen=window)
        self.params    : AdaptiveParams = AdaptiveParams()
        self._frame    : int          = 0

    # ── public ────────────────────────────────────────────────────────────────

    def update(self, snr: float, label: int) -> AdaptiveParams:
        """
        Ingest one frame's SNR and predicted label; return updated params.

        The controller adjusts:
        - gain_db         ↑ when SNR is weak, ↓ when strong (avoid saturation)
        - filter_width_hz ↑ for solar (broaden pass-band), ↓ for RFI (narrow)
        - peak_threshold  ↑ for RFI-heavy environments (tighter spike rejection)
        """
        self._snr_hist.append(float(snr))
        self._lbl_hist.append(int(label))
        self._frame += 1

        snr_avg = float(np.mean(self._snr_hist))

        # ── gain adaptation ──────────────────────────────────────────────────
        if snr_avg < 2.0:
            gain = self._clamp(self.params.gain_db + 2.0, *self.GAIN_RANGE)
            status = "BOOSTING GAIN — weak signal"
        elif snr_avg > 10.0:
            gain = self._clamp(self.params.gain_db - 1.5, *self.GAIN_RANGE)
            status = "REDUCING GAIN — strong signal"
        else:
            gain   = self.params.gain_db          # hold
            status = "STABLE"

        # ── filter width (signal-type aware) ────────────────────────────────
        # use the modal label over the window
        if len(self._lbl_hist) >= 5:
            modal_label = int(np.bincount(list(self._lbl_hist)).argmax())
        else:
            modal_label = label

        if modal_label == 1:                         # Solar — broaden
            fw = self._clamp(self.params.filter_width_hz + 1.0,
                             *self.FILTER_WIDTH_RANGE)
        elif modal_label == 2:                        # RFI — narrow
            fw = self._clamp(self.params.filter_width_hz - 1.0,
                             *self.FILTER_WIDTH_RANGE)
        else:
            fw = self.params.filter_width_hz          # hold

        # ── spike rejection threshold ────────────────────────────────────────
        rfi_fraction = sum(1 for l in self._lbl_hist if l in (2, 3)) / max(len(self._lbl_hist), 1)
        thresh = self._clamp(2.0 + rfi_fraction * 4.0, *self.THRESHOLD_RANGE)

        self.params = AdaptiveParams(
            gain_db         = round(gain,   2),
            filter_width_hz = round(fw,     2),
            peak_threshold  = round(thresh, 2),
            snr_avg         = round(snr_avg, 3),
            status          = status,
        )

        if self._frame % self._window == 0:
            log.info(
                "Adaptive update — gain=%.1f dB  fw=%.1f bins  thresh=%.2fσ  SNR_avg=%.2f",
                self.params.gain_db,
                self.params.filter_width_hz,
                self.params.peak_threshold,
                self.params.snr_avg,
            )

        return self.params

    def apply_filter(self, power: np.ndarray, params: AdaptiveParams | None = None) -> np.ndarray:
        """
        Apply a Gaussian smoothing filter to the power spectrum using the
        current (or supplied) filter_width_hz parameter.

        The filter suppresses both random noise and RFI spikes before
        feature extraction or visualisation.
        """
        p = params or self.params
        if p.filter_width_hz < 1.0:
            return power

        from scipy.ndimage import gaussian_filter1d
        return gaussian_filter1d(power.astype(float), sigma=p.filter_width_hz)

    def snr_history(self) -> np.ndarray:
        """Return the rolling SNR history as a numpy array."""
        return np.array(self._snr_hist)

    def reset(self) -> None:
        """Reset controller state (e.g. after a mode change)."""
        self._snr_hist.clear()
        self._lbl_hist.clear()
        self.params = AdaptiveParams()
        self._frame = 0

    # ── private ───────────────────────────────────────────────────────────────

    @staticmethod
    def _clamp(value: float, lo: float, hi: float) -> float:
        return max(lo, min(hi, value))