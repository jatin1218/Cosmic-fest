# =========================
# tests/test_pipeline.py  — v2  (full unit test suite)
# =========================
"""
Run with:
    pytest tests/ -v
"""

import numpy as np
import pytest

from config import N_SAMPLES, FS
from generator.iq_generator import generate_iq_signal
from generator.spectrum import compute_spectrum, compute_log_spectrum
from features.feature_extractor import extract_features
from utils.validation import validate_signal
from ml.dataset import generate_sample, _make_noise, _make_solar, _make_rfi


# ─────────────────────────────────────────────────────────────────────────────
#  IQ Generator
# ─────────────────────────────────────────────────────────────────────────────

class TestIQGenerator:
    def test_output_shape(self):
        iq = generate_iq_signal()
        assert iq.shape == (N_SAMPLES,), "IQ length must equal N_SAMPLES"

    def test_is_complex(self):
        iq = generate_iq_signal()
        assert np.iscomplexobj(iq), "IQ signal must be complex"

    def test_normalised_to_unit_amplitude(self):
        iq = generate_iq_signal()
        assert np.max(np.abs(iq)) <= 1.0 + 1e-9, "Peak amplitude must be ≤ 1"

    def test_finite_values(self):
        for _ in range(10):          # run several times (stochastic)
            iq = generate_iq_signal()
            assert np.isfinite(iq).all(), "IQ must not contain NaN or Inf"

    def test_invalid_params_raise(self):
        with pytest.raises(ValueError):
            generate_iq_signal(n=0, fs=FS)
        with pytest.raises(ValueError):
            generate_iq_signal(n=N_SAMPLES, fs=0)

    def test_custom_length(self):
        iq = generate_iq_signal(n=512)
        assert len(iq) == 512


# ─────────────────────────────────────────────────────────────────────────────
#  Spectrum
# ─────────────────────────────────────────────────────────────────────────────

class TestSpectrum:
    def setup_method(self):
        self.iq = generate_iq_signal()

    def test_power_shape_matches_iq(self):
        power = compute_spectrum(self.iq)
        assert power.shape == self.iq.shape

    def test_power_non_negative(self):
        power = compute_spectrum(self.iq)
        assert (power >= 0).all(), "Power spectrum must be non-negative"

    def test_power_finite(self):
        power = compute_spectrum(self.iq)
        assert np.isfinite(power).all()

    def test_log_spectrum_shape(self):
        power    = compute_spectrum(self.iq)
        log_pwr  = compute_log_spectrum(power)
        assert log_pwr.shape == power.shape

    def test_log_spectrum_finite(self):
        power   = compute_spectrum(self.iq)
        log_pwr = compute_log_spectrum(power)
        assert np.isfinite(log_pwr).all()

    def test_empty_signal_raises(self):
        with pytest.raises((ValueError, Exception)):
            compute_spectrum(np.array([], dtype=complex))

    def test_real_signal_raises(self):
        with pytest.raises(TypeError):
            compute_spectrum(np.random.randn(N_SAMPLES))


# ─────────────────────────────────────────────────────────────────────────────
#  Feature Extractor
# ─────────────────────────────────────────────────────────────────────────────

class TestFeatureExtractor:
    def setup_method(self):
        iq          = generate_iq_signal()
        self.power  = compute_spectrum(iq)
        self.feats  = extract_features(self.power)

    def test_feature_vector_length(self):
        assert len(self.feats) == 9, "Expected 9 features"

    def test_features_finite(self):
        assert np.isfinite(self.feats).all(), "All features must be finite"

    def test_mean_power_positive(self):
        assert self.feats[0] > 0, "mean_power must be positive"

    def test_std_power_non_negative(self):
        assert self.feats[1] >= 0

    def test_peak_power_gte_mean(self):
        assert self.feats[2] >= self.feats[0], "peak ≥ mean"

    def test_spectral_entropy_positive(self):
        assert self.feats[4] > 0, "Spectral entropy must be > 0"

    def test_peak_count_non_negative(self):
        assert self.feats[5] >= 0

    def test_energy_ratios_sum_to_one(self):
        peak_e   = self.feats[6]
        smooth_e = self.feats[7]
        assert abs(peak_e + smooth_e - 1.0) < 1e-6, \
            "peak_energy_ratio + smooth_energy_ratio must sum to 1"


# ─────────────────────────────────────────────────────────────────────────────
#  Validation
# ─────────────────────────────────────────────────────────────────────────────

class TestValidation:
    def test_valid_signal_passes(self):
        iq = generate_iq_signal()
        assert validate_signal(iq) is True

    def test_none_raises(self):
        with pytest.raises(ValueError, match="None"):
            validate_signal(None)

    def test_empty_raises(self):
        with pytest.raises(ValueError, match="empty"):
            validate_signal(np.array([]))

    def test_nan_raises(self):
        iq      = generate_iq_signal().copy()
        iq[10]  = np.nan
        with pytest.raises(ValueError, match="NaN"):
            validate_signal(iq)

    def test_inf_raises(self):
        iq      = generate_iq_signal().copy()
        iq[5]   = np.inf
        with pytest.raises(ValueError, match="NaN"):
            validate_signal(iq)


# ─────────────────────────────────────────────────────────────────────────────
#  Dataset (no leakage check)
# ─────────────────────────────────────────────────────────────────────────────

class TestDataset:
    @pytest.mark.parametrize("label", [0, 1, 2, 3])
    def test_sample_shape(self, label):
        feat = generate_sample(label)
        assert feat.shape == (9,)

    @pytest.mark.parametrize("label", [0, 1, 2, 3])
    def test_sample_finite(self, label):
        feat = generate_sample(label)
        assert np.isfinite(feat).all()

    def test_invalid_label_raises(self):
        with pytest.raises(ValueError):
            generate_sample(99)

    def test_classes_are_distinguishable(self):
        """
        Mean feature vectors for each class must differ enough to be
        learnable — pairwise L2 distance > 0.1 for all class pairs.
        """
        rng = 20   # samples per class (fast)
        means = []
        for lbl in range(4):
            samples = np.array([generate_sample(lbl) for _ in range(rng)])
            means.append(samples.mean(axis=0))

        for i in range(4):
            for j in range(i + 1, 4):
                dist = np.linalg.norm(means[i] - means[j])
                assert dist > 0.1, \
                    f"Classes {i} and {j} look identical (L2={dist:.4f}). " \
                    f"Data leakage or degenerate generator?"

    def test_noise_has_lower_peak_count_than_rfi(self):
        """
        RFI class must have more spectral peaks than pure noise on average.
        """
        n_peaks_noise = np.mean([generate_sample(0)[5] for _ in range(30)])
        n_peaks_rfi   = np.mean([generate_sample(2)[5] for _ in range(30)])
        assert n_peaks_rfi > n_peaks_noise, \
            "RFI should produce more spectral peaks than noise"

    def test_solar_has_higher_hump_spike_ratio_than_rfi(self):
        """
        Solar class must have a higher hump_spike_ratio (smooth energy
        dominates) compared to RFI (spike energy dominates).
        """
        hsr_solar = np.mean([generate_sample(1)[8] for _ in range(30)])
        hsr_rfi   = np.mean([generate_sample(2)[8] for _ in range(30)])
        assert hsr_solar > hsr_rfi, \
            "Solar should have a higher hump_spike_ratio than RFI"


# ─────────────────────────────────────────────────────────────────────────────
#  Component generators (internal)
# ─────────────────────────────────────────────────────────────────────────────

class TestComponentGenerators:
    def test_noise_is_complex(self):
        assert np.iscomplexobj(_make_noise(N_SAMPLES, FS))

    def test_solar_is_complex(self):
        assert np.iscomplexobj(_make_solar(N_SAMPLES, FS))

    def test_rfi_is_complex(self):
        assert np.iscomplexobj(_make_rfi(N_SAMPLES, FS))

    def test_solar_broadband_not_sparse(self):
        """Solar hump should have low PAR (spread energy, not spiky)."""
        solar = _make_solar(N_SAMPLES, FS)
        power = compute_spectrum(solar)
        par   = np.max(power) / (np.mean(power) + 1e-12)
        assert par < 50, f"Solar PAR too high ({par:.1f}) — not broadband"

    def test_rfi_high_par(self):
        """RFI should be concentrated (high PAR)."""
        rfi   = _make_rfi(N_SAMPLES, FS)
        power = compute_spectrum(rfi)
        par   = np.max(power) / (np.mean(power) + 1e-12)
        assert par > 10, f"RFI PAR too low ({par:.1f}) — not narrowband"