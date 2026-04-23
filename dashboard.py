import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import time

from generator.iq_generator import generate_iq_signal
from generator.spectrum import compute_spectrum, compute_log_spectrum
from features.feature_extractor import extract_features
from ml.model_utils import load_model
from adaptive.controller import AdaptiveController

# ─────────────────────────────────────────────
#  Page config
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="CosmicFest · Radio Telescope",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;600&family=IBM+Plex+Sans:wght@300;400;600&display=swap');

*, *::before, *::after { box-sizing: border-box; }
html, body, [data-testid="stAppViewContainer"] {
    background: #080c10 !important;
    color: #c8d6e5 !important;
    font-family: 'IBM Plex Sans', sans-serif;
}
[data-testid="stAppViewContainer"] > .main { background: #080c10 !important; padding: 0 !important; }
#MainMenu, footer, header { visibility: hidden; }
[data-testid="stToolbar"] { display: none; }

.rt-header {
    display: flex; align-items: center; justify-content: space-between;
    padding: 18px 36px 14px; border-bottom: 1px solid #1a2332;
    background: #080c10; position: sticky; top: 0; z-index: 100;
}
.rt-title { font-family: 'IBM Plex Mono', monospace; font-size: 15px; font-weight: 600;
    letter-spacing: 0.12em; color: #e8f4ff; text-transform: uppercase; }
.rt-subtitle { font-size: 11px; color: #3d5a7a; letter-spacing: 0.08em; text-transform: uppercase; }
.rt-live-badge { display: flex; align-items: center; gap: 6px;
    font-family: 'IBM Plex Mono', monospace; font-size: 11px; color: #00e5a0; letter-spacing: 0.1em; }
.rt-live-dot { width: 7px; height: 7px; border-radius: 50%; background: #00e5a0;
    animation: pulse 1.4s ease-in-out infinite; }
@keyframes pulse { 0%,100% { opacity:1; transform:scale(1); } 50% { opacity:.3; transform:scale(.7); } }

.rt-card { background: #0a1220; border: 1px solid #0f1d2d; border-radius: 3px; padding: 16px 18px; margin-bottom: 10px; }
.rt-card-title { font-family: 'IBM Plex Mono', monospace; font-size: 10px; letter-spacing: 0.14em;
    color: #2c4460; text-transform: uppercase; margin-bottom: 10px; }
.rt-signal-badge { display: inline-block; font-family: 'IBM Plex Mono', monospace; font-size: 14px;
    font-weight: 600; letter-spacing: 0.08em; padding: 6px 12px; border-radius: 2px;
    width: 100%; text-align: center; margin-top: 4px; }
.sig-noise   { background:#0d1f2d; color:#4a7fa5; border:1px solid #1a3048; }
.sig-solar   { background:#1a1500; color:#f0b429; border:1px solid #3d2e00; }
.sig-rfi     { background:#1a0a0a; color:#e05252; border:1px solid #3d1414; }
.sig-solar-rfi { background:#120d1a; color:#a855f7; border:1px solid #2d1a42; }

.rt-snr-value { font-family:'IBM Plex Mono',monospace; font-size:32px; font-weight:600;
    color:#e8f4ff; line-height:1; }
.rt-snr-unit  { font-size:11px; color:#2c4460; margin-top:3px; font-family:'IBM Plex Mono',monospace; letter-spacing:.08em; }
.rt-snr-bar-bg   { height:4px; background:#0f1d2d; border-radius:2px; margin-top:10px; overflow:hidden; }
.rt-snr-bar-fill { height:100%; border-radius:2px; transition:width .4s ease,background .4s ease; }

.rt-param-row { display:flex; justify-content:space-between; align-items:center;
    padding:5px 0; border-bottom:1px solid #0f1d2d; font-size:11px; }
.rt-param-row:last-child { border-bottom:none; }
.rt-param-key { color:#2c4460; font-family:'IBM Plex Mono',monospace; letter-spacing:.04em; font-size:10px; }
.rt-param-val { color:#00e5a0; font-family:'IBM Plex Mono',monospace; font-size:11px; }

.rt-feat-row { display:flex; justify-content:space-between; align-items:center;
    padding:5px 0; border-bottom:1px solid #0f1d2d; font-size:11px; }
.rt-feat-row:last-child { border-bottom:none; }
.rt-feat-key { color:#2c4460; font-family:'IBM Plex Mono',monospace; letter-spacing:.04em; font-size:10px; }
.rt-feat-val { color:#7aafdf; font-family:'IBM Plex Mono',monospace; font-size:11px; }

.block-container { padding: 0 !important; max-width: 100% !important; }
[data-testid="stVerticalBlock"] { gap: 0 !important; }
[data-testid="stHorizontalBlock"] { gap: 0 !important; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
#  Helpers
# ─────────────────────────────────────────────
SIGNAL_LABELS    = ["Noise", "Solar", "RFI", "Solar+RFI"]
SIGNAL_CSS_CLASS = ["sig-noise", "sig-solar", "sig-rfi", "sig-solar-rfi"]
SIGNAL_COLORS    = ["#4a7fa5", "#f0b429", "#e05252", "#a855f7"]
FEATURE_NAMES    = ["mean_pwr","std_pwr","peak_pwr","PAR","spec_entropy",
                    "peak_cnt","peak_e_ratio","smooth_e_ratio","hump_spike_r"]

def make_spectrum_figure(log_power, sig_color, snr_history, snr_avg):
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 4.0), dpi=110,
                                    gridspec_kw={"height_ratios": [3, 1]})
    fig.patch.set_facecolor("#050810")
    for ax in (ax1, ax2):
        ax.set_facecolor("#050810")
        ax.tick_params(colors="#1e3a52", labelsize=8, length=3)
        for sp in ax.spines.values():
            sp.set_edgecolor("#0f1d2d")
        ax.grid(True, color="#0f1d2d", linewidth=0.5)
        ax.set_axisbelow(True)

    n = len(log_power)
    ax1.fill_between(np.arange(n), log_power, log_power.min()-2,
                     color=sig_color, alpha=0.07)
    ax1.plot(np.arange(n), log_power, color=sig_color, linewidth=0.9, alpha=0.95)
    ax1.set_ylabel("Power (dB)", color="#1e3a52", fontsize=9, labelpad=6)
    ax1.xaxis.set_major_locator(ticker.MaxNLocator(8, integer=True))
    ax1.yaxis.set_major_locator(ticker.MaxNLocator(5))

    if len(snr_history) > 1:
        ax2.plot(snr_history, color="#00e5a0", linewidth=0.9)
        ax2.axhline(y=snr_avg, color="#f0b429", linewidth=0.7, linestyle="--")
    ax2.set_ylabel("SNR", color="#1e3a52", fontsize=8, labelpad=4)
    ax2.set_xlabel("Frame", color="#1e3a52", fontsize=8, labelpad=4)
    ax2.yaxis.set_major_locator(ticker.MaxNLocator(3))

    fig.tight_layout(pad=1.0)
    return fig

def snr_color(snr):
    if snr < 2:   return "#e05252", "WEAK"
    if snr < 5:   return "#f0b429", "MODERATE"
    return "#00e5a0", "STRONG"

# ─────────────────────────────────────────────
#  Header
# ─────────────────────────────────────────────
st.markdown("""
<div class="rt-header">
  <div style="display:flex;align-items:baseline;gap:14px;">
    <span class="rt-title">◈ CosmicFest · AI Radio Telescope</span>
    <span class="rt-subtitle">Adaptive Solar Signal Classifier · SDR Pipeline</span>
  </div>
  <div class="rt-live-badge"><span class="rt-live-dot"></span> LIVE STREAM</div>
</div>
""", unsafe_allow_html=True)

col_main, col_side = st.columns([3, 1], gap="small")
with col_main:
    st.markdown('<div style="font-family:IBM Plex Mono,monospace;font-size:10px;letter-spacing:.14em;color:#2c4460;text-transform:uppercase;padding:18px 0 6px;">Power Spectrum + SNR History</div>', unsafe_allow_html=True)
    chart_ph = st.empty()
with col_side:
    st.markdown('<div style="height:8px"></div>', unsafe_allow_html=True)
    det_ph    = st.empty()
    snr_ph    = st.empty()
    adapt_ph  = st.empty()
    feat_ph   = st.empty()

# ─────────────────────────────────────────────
#  Model + controller
# ─────────────────────────────────────────────
try:
    model = load_model()
except FileNotFoundError:
    st.error("⚠️ Model not found. Run `python -m ml.train` first.")
    st.stop()

ctrl        = AdaptiveController(window=20)
snr_history = []

# ─────────────────────────────────────────────
#  Live loop
# ─────────────────────────────────────────────
while True:
    try:
        iq        = generate_iq_signal()
        power     = compute_spectrum(iq)
        filtered  = ctrl.apply_filter(power)
        log_power = compute_log_spectrum(filtered)
        features  = extract_features(filtered)
        pred      = model.predict([features])[0]

        label     = SIGNAL_LABELS[pred]
        css_cls   = SIGNAL_CSS_CLASS[pred]
        sig_color = SIGNAL_COLORS[pred]

        snr       = float(np.max(power) / (np.mean(power) + 1e-12))
        snr_history.append(snr)
        if len(snr_history) > 80:
            snr_history.pop(0)

        params    = ctrl.update(snr, pred)
        sc, stext = snr_color(snr)

        # ── spectrum + snr history chart ──────────────────────────────────
        fig = make_spectrum_figure(log_power, sig_color, snr_history, params.snr_avg)
        chart_ph.pyplot(fig, use_container_width=True)
        plt.close(fig)

        # ── detection ─────────────────────────────────────────────────────
        det_ph.markdown(f"""
<div class="rt-card">
  <div class="rt-card-title">Signal Classification</div>
  <span class="rt-signal-badge {css_cls}">{label.upper()}</span>
</div>""", unsafe_allow_html=True)

        # ── SNR ───────────────────────────────────────────────────────────
        bar_pct = min(snr / 20.0 * 100, 100)
        snr_ph.markdown(f"""
<div class="rt-card">
  <div class="rt-card-title">Signal-to-Noise Ratio</div>
  <div class="rt-snr-value" style="color:{sc}">{snr:.2f}</div>
  <div class="rt-snr-unit">SNR · LINEAR</div>
  <div class="rt-snr-bar-bg">
    <div class="rt-snr-bar-fill" style="width:{bar_pct:.1f}%;background:{sc}"></div>
  </div>
  <div style="margin-top:8px;font-family:'IBM Plex Mono',monospace;font-size:11px;color:{sc}">
    {stext}
  </div>
</div>""", unsafe_allow_html=True)

        # ── adaptive params ───────────────────────────────────────────────
        adapt_ph.markdown(f"""
<div class="rt-card">
  <div class="rt-card-title">Adaptive Controller</div>
  <div class="rt-param-row"><span class="rt-param-key">gain</span>
    <span class="rt-param-val">{params.gain_db:.1f} dB</span></div>
  <div class="rt-param-row"><span class="rt-param-key">filter_width</span>
    <span class="rt-param-val">{params.filter_width_hz:.1f} bins</span></div>
  <div class="rt-param-row"><span class="rt-param-key">peak_thresh</span>
    <span class="rt-param-val">{params.peak_threshold:.2f} σ</span></div>
  <div class="rt-param-row"><span class="rt-param-key">snr_avg</span>
    <span class="rt-param-val">{params.snr_avg:.3f}</span></div>
  <div class="rt-param-row"><span class="rt-param-key">status</span>
    <span class="rt-param-val" style="color:#f0b429">{params.status}</span></div>
</div>""", unsafe_allow_html=True)

        # ── features ──────────────────────────────────────────────────────
        rows = "".join([
            f'<div class="rt-feat-row">'
            f'<span class="rt-feat-key">{FEATURE_NAMES[i]}</span>'
            f'<span class="rt-feat-val">{features[i]:.4f}</span>'
            f'</div>'
            for i in range(len(FEATURE_NAMES))
        ])
        feat_ph.markdown(f"""
<div class="rt-card">
  <div class="rt-card-title">Feature Vector</div>
  {rows}
</div>""", unsafe_allow_html=True)

        time.sleep(0.5)

    except Exception as e:
        st.error(f"Pipeline error: {e}")
        break