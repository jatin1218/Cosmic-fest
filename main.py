# =========================
# main.py  — v2  (with adaptive controller)
# =========================
"""
Entry point for the AI Radio Telescope pipeline.

Pipeline
--------
    IQ generator
        ↓
    Validation
        ↓
    Spectrum (FFT)
        ↓
    Adaptive filter   ← AdaptiveController tunes sigma each frame
        ↓
    Feature extraction
        ↓
    ML classifier
        ↓
    AdaptiveController.update(snr, label)  → adjusts params for next frame
        ↓
    Visualisation (matplotlib interactive)
"""

import logging
import sys

import matplotlib.pyplot as plt
import numpy as np

from generator.iq_generator import generate_iq_signal
from generator.spectrum import compute_spectrum, compute_log_spectrum
from utils.validation import validate_signal
from features.feature_extractor import extract_features
from ml.model_utils import load_model
from adaptive.controller import AdaptiveController

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

LABELS = ["Noise", "Solar", "RFI", "Solar+RFI"]


def main() -> None:
    # ── load model (guard against missing pkl) ────────────────────────────────
    try:
        model = load_model()
    except FileNotFoundError:
        log.error(
            "Model file not found. Run  python -m ml.train  first."
        )
        sys.exit(1)

    ctrl = AdaptiveController(window=20)

    plt.ion()
    fig, (ax_spec, ax_snr) = plt.subplots(2, 1, figsize=(10, 6),
                                           gridspec_kw={"height_ratios": [3, 1]})
    fig.patch.set_facecolor("#0a0f1a")
    for ax in (ax_spec, ax_snr):
        ax.set_facecolor("#050810")

    snr_history: list[float] = []

    while True:
        try:
            # 1. Generate & validate
            iq = generate_iq_signal()
            validate_signal(iq)

            # 2. Spectrum
            power     = compute_spectrum(iq)

            # 3. Adaptive filter (sigma from controller)
            filtered  = ctrl.apply_filter(power)
            log_power = compute_log_spectrum(filtered)

            # 4. Features + prediction
            features   = extract_features(filtered)
            prediction = model.predict([features])[0]
            label_str  = LABELS[prediction]

            # 5. SNR
            snr = float(np.max(power) / (np.mean(power) + 1e-12))
            snr_history.append(snr)
            if len(snr_history) > 100:
                snr_history.pop(0)

            # 6. Adaptive update
            params = ctrl.update(snr, prediction)
            log.info(
                "Label: %-10s  SNR: %5.2f  Gain: %.1f dB  Thresh: %.2fσ  Status: %s",
                label_str, snr,
                params.gain_db, params.peak_threshold, params.status,
            )

            # 7. Plot
            ax_spec.cla()
            ax_snr.cla()

            for ax in (ax_spec, ax_snr):
                ax.set_facecolor("#050810")
                ax.tick_params(colors="#3a5a7a", labelsize=8)
                for sp in ax.spines.values():
                    sp.set_edgecolor("#0f1d2d")

            ax_spec.plot(log_power, color="#00c8ff", linewidth=0.8, alpha=0.9)
            ax_spec.set_title(
                f"Signal: {label_str}  |  SNR: {snr:.2f}  |  "
                f"Gain: {params.gain_db:.1f} dB  |  {params.status}",
                color="#c8e8ff", fontsize=10,
            )
            ax_spec.set_xlabel("Frequency Bin", color="#3a5a7a", fontsize=9)
            ax_spec.set_ylabel("Power (dB)",     color="#3a5a7a", fontsize=9)
            ax_spec.grid(color="#0f1d2d", linewidth=0.5)

            ax_snr.plot(snr_history, color="#00e5a0", linewidth=0.9)
            ax_snr.axhline(y=params.snr_avg, color="#f0b429",
                           linewidth=0.7, linestyle="--", label=f"avg {params.snr_avg:.2f}")
            ax_snr.set_ylabel("SNR", color="#3a5a7a", fontsize=9)
            ax_snr.set_xlabel("Frame", color="#3a5a7a", fontsize=9)
            ax_snr.grid(color="#0f1d2d", linewidth=0.5)
            ax_snr.legend(fontsize=8, facecolor="#0a0f1a", labelcolor="#c8e8ff")

            fig.tight_layout()
            plt.pause(0.1)

        except KeyboardInterrupt:
            log.info("Stopped by user.")
            break
        except Exception as exc:
            log.exception("Pipeline error: %s", exc)


if __name__ == "__main__":
    main()