# AI-Enhanced Self-Optimising Radio Telescope
### CosmicFest · Signal Classification Pipeline

> *"We are not just building a radio telescope — we are building a system that learns how to observe the universe."*

---

## Overview

This project implements a **self-optimising software pipeline** for a low-cost SDR-based radio telescope. The system captures simulated solar IQ data, classifies signal types in real time using a trained ML model, and **dynamically adjusts its own parameters** through a closed-loop adaptive controller — shifting the telescope from a passive receiver to an active intelligent system.

---

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Train the model  (~30 s)
python -m ml.train

# 3. Run the terminal pipeline
python main.py

# 4. Or launch the Streamlit dashboard
streamlit run dashboard.py
```

---

## Architecture

```
Dish → Feed → LNA → SDR
                      ↓
              IQ Signal (complex, 4096 samples)
                      ↓
              validate_signal()
                      ↓
              compute_spectrum()   [FFT + fftshift]
                      ↓
         ┌────── AdaptiveController.apply_filter() ──────┐
         │  Gaussian filter, σ tuned per-frame by the    │
         │  controller based on rolling SNR history      │
         └────────────────────────────────────────────────┘
                      ↓
              extract_features()   [9-dim vector]
                      ↓
         ┌────── GradientBoostingClassifier ─────────────┐
         │  StandardScaler → GBC(200 estimators)         │
         │  5-fold CV accuracy: ~96%                     │
         └────────────────────────────────────────────────┘
                      ↓
              label: Noise / Solar / RFI / Solar+RFI
                      ↓
         ┌────── AdaptiveController.update(snr, label) ──┐
         │  Adjusts: gain_db, filter_width, threshold    │
         │  Feedback loop closes here — params used      │
         │  in next frame's apply_filter()               │
         └────────────────────────────────────────────────┘
                      ↓
              Dashboard / terminal output
```

---

## Signal Classes

| Label | Class | Description |
|-------|-------|-------------|
| 0 | **Noise** | Thermal (Gaussian) noise only |
| 1 | **Solar** | Noise + broadband Gaussian hump (freq-domain shaped) |
| 2 | **RFI** | Noise + 2–6 narrowband sinusoidal spikes |
| 3 | **Solar+RFI** | Noise + Solar hump + RFI spikes |

---

## Feature Vector (9 dimensions)

| # | Feature | What it captures |
|---|---------|-----------------|
| 0 | `mean_power` | Overall signal level |
| 1 | `std_power` | Spectral variability |
| 2 | `peak_power` | Strongest component |
| 3 | `PAR` | Peak-to-Average Ratio — spikiness |
| 4 | `spectral_entropy` | Energy distribution uniformity |
| 5 | `peak_count` | Number of outlier peaks |
| 6 | `peak_energy_ratio` | Fraction of energy in spikes |
| 7 | `smooth_energy_ratio` | Fraction of energy in broadband regions |
| 8 | `hump_spike_ratio` | smooth ÷ peak — key Solar vs RFI discriminator |

---

## Adaptive Controller

The `AdaptiveController` (`adaptive/controller.py`) implements the closed feedback loop:

- **Gain adaptation** — boosts virtual gain when SNR < 2, reduces it when SNR > 10 to prevent saturation
- **Filter width** — widens the Gaussian smoothing filter for Solar signals (broadband pass), narrows it for RFI (reject narrow interference)
- **Spike rejection threshold** — raises the σ-multiplier in RFI-heavy environments, tightening peak detection

Parameters update every frame; the controller logs a summary every 20 frames.

---

## Running Tests

```bash
pytest tests/ -v
```

The test suite covers:
- IQ generator (shape, dtype, normalisation, edge cases)
- Spectrum (non-negativity, finiteness, error handling)
- Feature extractor (length, finiteness, energy ratio invariant)
- Validation utility
- Dataset generator (no-leakage class separability, physics checks)
- Component generators (PAR sanity for solar vs RFI)

---

## File Structure

```
├── config.py                  # Global constants (FS, N_SAMPLES, bands)
├── main.py                    # Terminal pipeline entry point
├── dashboard.py               # Streamlit live dashboard
├── requirements.txt
├── adaptive/
│   ├── __init__.py
│   └── controller.py          # Adaptive feedback loop
├── features/
│   └── feature_extractor.py   # 9-dim feature extraction
├── generator/
│   ├── iq_generator.py        # Simulated SDR IQ data
│   └── spectrum.py            # FFT → power spectrum
├── ml/
│   ├── dataset.py             # Independent-class dataset generator
│   ├── model_utils.py         # save/load helpers
│   └── train.py               # Training + evaluation script
├── tests/
│   └── test_pipeline.py       # Full unit test suite
└── utils/
    └── validation.py          # Signal sanity checks
```

---

## Hardware Target

| Component | Specification |
|-----------|--------------|
| Dish | Recycled satellite dish, 45–90 cm |
| Feed | Half-wave dipole, ~14 cm total length |
| Amplifier | Low Noise Amplifier (LNA), placed at feed |
| SDR | RTL-SDR v3, ~900 MHz – 1.7 GHz |
| Computer | Any laptop running Python 3.9+ |

**Estimated cost: ₹2,000 – ₹3,000**

---

## Team

**Project:** CosmicFest — AI Radio Telescope  
**Competition:** TSE Radio Telescope Making Competition
