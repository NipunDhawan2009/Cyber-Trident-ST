"""
Cyber Trident — Multimodal AI Forensics & Cybersecurity Analysis Platform
Streamlit web application entry point.
"""

import base64
import html
import json
import re
import time
from io import BytesIO
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import streamlit as st
from PIL import Image

from config import (
    APP_NAME,
    APP_TAGLINE,
    APP_VERSION,
    RISK_COLORS,
    SPEAKER_PROFILES_DIR,
    SUPPORTED_FORMATS,
)
from core.hackclub_client import get_hackclub_status
from database.db import Database


# ──────────────────────────────────────────────
# Page Configuration (No Emojis)
# ──────────────────────────────────────────────

st.set_page_config(
    page_title=f"{APP_NAME} - {APP_TAGLINE}",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="collapsed",
)


# ──────────────────────────────────────────────
# Display Label Mappings (Model-Agnostic UI)
# ──────────────────────────────────────────────

AUDIO_ENGINE_LABELS = {
    "heuristic": "Engine 1 — Statistical Forensics",
    "svm": "Engine 2 — Pattern Classifier",
    "cnn_lstm": "Engine 3 — Temporal Neural Network",
    "MelodyMachine": "Engine 4 — Audio Transformer",
}

IMAGE_ENGINE_LABELS = {
    "prithivMLmods": "Vision Detector A",
    "buildborderless": "Vision Detector B",
    "SynthID & C2PA": "Metadata & Provenance Scanner",
}

BIOMETRIC_FEATURE_LABELS = {
    "GE2E-CB": "Biometric Embedding (Centroid)",
    "GE2E-MS": "Biometric Embedding (Max-Sim)",
    "MFCC-δδ": "Cepstral Dynamics",
    "LogFBank": "Log Filter-Bank Energy",
    "SSC": "Spectral Sub-band Centroids",
    "F0/Pitch": "Pitch Naturalness",
    "Formant": "Formant Trajectory",
    "CQT-Cepstral": "Constant-Q Cepstral",
    "Spectral": "Spectral Statistics",
    "Phase": "Phase Coherence",
    "HNR": "Harmonic-to-Noise Ratio",
    "LPC-Residual": "LPC Residual Energy",
}

HISTORY_METHOD_LABELS = {
    "heuristic": "Statistical Forensics",
    "svm": "Pattern Classifier",
    "cnn_lstm": "Temporal Neural Network",
    "MelodyMachine": "Audio Transformer",
    "vision_llm": "Chat Vision Audit",
    "Ensemble (Image)": "Image Ensemble",
}

AUDIT_BACKEND_CHOICES = ["Local Security Auditor", "Hack Club AI API"]


# ──────────────────────────────────────────────
# Minimal Black Theme CSS (No Purple Gradients)
# ──────────────────────────────────────────────

CUSTOM_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;600;700&display=swap');

:root {
    color-scheme: dark;
}

html, body, .stApp, [data-testid="stAppViewContainer"] {
    background-color: #000000 !important;
    color: #FAFAFA !important;
    font-family: 'Inter', ui-sans-serif, system-ui, sans-serif !important;
}

[data-testid="stHeader"] {
    background-color: #000000 !important;
    border-bottom: none !important;
}

[data-testid="stDecoration"] {
    display: none !important;
}

#MainMenu, footer {
    visibility: hidden;
}

.main .block-container {
    max-width: 1440px;
    padding-top: 1.25rem;
    padding-bottom: 2.5rem;
}

/* Header */
.app-header {
    border-bottom: 1px solid #262626;
    padding: 12px 0 18px 0;
    margin-bottom: 18px;
    display: flex;
    justify-content: space-between;
    align-items: flex-end;
    flex-wrap: wrap;
    gap: 12px;
}
.app-title {
    font-size: 2rem;
    font-weight: 700;
    letter-spacing: -0.02em;
    color: #FAFAFA;
    margin: 0;
    line-height: 1.2;
}
.app-subtitle {
    font-size: 0.92rem;
    color: #A1A1AA;
    margin-top: 4px;
}
.app-meta {
    font-family: 'JetBrains Mono', ui-monospace, Consolas, monospace;
    font-size: 0.78rem;
    color: #71717A;
    border: 1px solid #262626;
    background: #0A0A0A;
    padding: 6px 12px;
    border-radius: 6px;
}

/* Cards & Grids */
.minimal-card {
    background: #0A0A0A;
    border: 1px solid #262626;
    border-radius: 10px;
    padding: 20px;
    margin: 8px 0;
}
.minimal-card:hover {
    border-color: #404040;
}
.stat-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
    gap: 14px;
    margin: 10px 0 20px 0;
}
.stat-card {
    background: #0A0A0A;
    border: 1px solid #262626;
    border-radius: 10px;
    padding: 18px;
    text-align: center;
}
.stat-value {
    font-size: 2rem;
    font-weight: 700;
    color: #FAFAFA;
    font-family: 'JetBrains Mono', ui-monospace, Consolas, monospace;
}
.stat-label {
    font-size: 0.78rem;
    color: #A1A1AA;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    margin-top: 6px;
}
.feature-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(240px, 1fr));
    gap: 14px;
    margin: 12px 0;
}
.feature-card {
    background: #0A0A0A;
    border: 1px solid #262626;
    border-radius: 10px;
    padding: 20px;
}
.feature-title {
    font-size: 1rem;
    font-weight: 600;
    color: #FAFAFA;
    margin-bottom: 8px;
}
.feature-desc {
    font-size: 0.88rem;
    color: #A1A1AA;
    line-height: 1.55;
}
.pipeline-row {
    display: flex;
    gap: 16px;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: stretch;
}
.pipeline-step {
    flex: 1;
    min-width: 170px;
    background: #111111;
    border: 1px solid #262626;
    border-radius: 8px;
    padding: 16px;
}
.pipeline-step-num {
    font-family: 'JetBrains Mono', ui-monospace, Consolas, monospace;
    font-size: 0.75rem;
    color: #71717A;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    margin-bottom: 4px;
}
.pipeline-step-title {
    font-weight: 600;
    color: #FAFAFA;
    margin-bottom: 4px;
}
.pipeline-step-desc {
    font-size: 0.84rem;
    color: #A1A1AA;
}
.badge {
    display: inline-block;
    padding: 5px 14px;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 600;
    letter-spacing: 0.04em;
}
.badge-authentic {
    background: rgba(16, 185, 129, 0.12);
    color: #10B981;
    border: 1px solid rgba(16, 185, 129, 0.35);
}
.badge-suspicious {
    background: rgba(245, 158, 11, 0.12);
    color: #F59E0B;
    border: 1px solid rgba(245, 158, 11, 0.35);
}
.badge-likely-fake {
    background: rgba(249, 115, 22, 0.12);
    color: #F97316;
    border: 1px solid rgba(249, 115, 22, 0.35);
}
.badge-confirmed-fake {
    background: rgba(239, 68, 68, 0.12);
    color: #EF4444;
    border: 1px solid rgba(239, 68, 68, 0.35);
}
.cards-grid-2 {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(320px, 1fr));
    gap: 14px;
}
.cards-grid-3 {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(280px, 1fr));
    gap: 14px;
}
.section-divider {
    border: none;
    border-top: 1px solid #262626;
    margin: 20px 0;
}

/* Streamlit Tabs */
.stTabs [data-baseweb="tab-list"] {
    gap: 6px;
    border-bottom: 1px solid #262626;
    background-color: #000000;
}
.stTabs [data-baseweb="tab"] {
    background-color: transparent !important;
    color: #A1A1AA !important;
    border: none !important;
    padding: 10px 16px !important;
    font-weight: 500 !important;
}
.stTabs [aria-selected="true"] {
    color: #FAFAFA !important;
    background-color: #0A0A0A !important;
}
.stTabs [data-baseweb="tab-highlight"] {
    background-color: #FAFAFA !important;
}

/* Streamlit Buttons */
.stButton > button[kind="primary"],
.stButton > button[data-testid="stBaseButton-primary"] {
    background-color: #FAFAFA !important;
    color: #000000 !important;
    border: 1px solid #FAFAFA !important;
    font-weight: 600 !important;
}
.stButton > button[kind="primary"]:hover,
.stButton > button[data-testid="stBaseButton-primary"]:hover {
    background-color: #E5E5E5 !important;
    color: #000000 !important;
    border-color: #E5E5E5 !important;
}
.stButton > button[kind="secondary"],
.stButton > button[data-testid="stBaseButton-secondary"],
.stDownloadButton > button {
    background-color: #141414 !important;
    color: #FAFAFA !important;
    border: 1px solid #2E2E2E !important;
    font-weight: 500 !important;
}
.stButton > button[kind="secondary"]:hover,
.stButton > button[data-testid="stBaseButton-secondary"]:hover,
.stDownloadButton > button:hover {
    background-color: #1F1F1F !important;
    border-color: #52525B !important;
}

/* Inputs, Uploaders, Expanders */
[data-testid="stFileUploaderDropzone"] {
    background-color: #0A0A0A !important;
    border: 1px dashed #3F3F46 !important;
    border-radius: 10px !important;
}
[data-testid="stExpander"] {
    background-color: #0A0A0A !important;
    border: 1px solid #262626 !important;
    border-radius: 10px !important;
}
.stTextInput input, .stTextArea textarea, [data-baseweb="select"] > div {
    background-color: #111111 !important;
    border-color: #262626 !important;
    color: #FAFAFA !important;
}
[data-testid="stCodeBlock"] {
    background-color: #0A0A0A !important;
    border: 1px solid #262626 !important;
}

/* Scrollbar */
::-webkit-scrollbar {
    width: 6px;
    height: 6px;
}
::-webkit-scrollbar-track {
    background: #000000;
}
::-webkit-scrollbar-thumb {
    background: #3F3F46;
    border-radius: 3px;
}
"""


# ──────────────────────────────────────────────
# Helpers & Cached Resources
# ──────────────────────────────────────────────

@st.cache_resource
def get_vision_analyzer():
    """Lazily initialize and cache the VisionOCRAnalyzer."""
    from core.vision_analyzer import VisionOCRAnalyzer
    return VisionOCRAnalyzer(vision_model="qwen3.5:9b")


def _list_speaker_profiles() -> List[str]:
    """List enrolled speaker profile names."""
    if not SPEAKER_PROFILES_DIR.exists():
        return []
    return sorted([p.stem for p in SPEAKER_PROFILES_DIR.glob("*.json")])


def _risk_badge_class(risk_level: str) -> str:
    return {
        "AUTHENTIC": "badge-authentic",
        "SUSPICIOUS": "badge-suspicious",
        "LIKELY_FAKE": "badge-likely-fake",
        "CONFIRMED_FAKE": "badge-confirmed-fake",
    }.get(risk_level, "badge-authentic")


def _clean_summary_text(summary: str) -> str:
    """Strip HTML tags for plain-text database storage when needed."""
    return re.sub(r"<[^>]+>", " ", summary).strip()


def _default_audit_backend_index() -> int:
    status = get_hackclub_status()
    return 1 if status["configured"] else 0


def _resolve_provider(backend_label: str) -> str:
    return "hackclub" if backend_label == "Hack Club AI API" else "local"


def _audit_backend_status_md() -> str:
    status = get_hackclub_status()
    if status["configured"]:
        return "Security Audit Secret: `HACKCLUB_AI_API_KEY` active via Streamlit Secrets (`st.secrets`)."
    return (
        "Configure `HACKCLUB_AI_API_KEY` in `.streamlit/secrets.toml` "
        "(or Streamlit Secrets) to enable Hack Club AI API."
    )


def _audio_mime_from_name(filename: str) -> str:
    ext = Path(filename).suffix.lstrip(".").lower() or "wav"
    if ext == "mp3":
        return "audio/mpeg"
    if ext == "m4a":
        return "audio/mp4"
    return f"audio/{ext}"


# ──────────────────────────────────────────────
# Dashboard HTML & Markdown Content
# ──────────────────────────────────────────────

def render_dashboard_stats_html() -> str:
    try:
        db = Database()
        stats = db.get_stats()
    except Exception:
        stats = {
            "total": 0,
            "authentic": 0,
            "suspicious": 0,
            "likely_fake": 0,
            "confirmed_fake": 0,
        }

    return f"""
    <div class="stat-grid">
        <div class="stat-card">
            <div class="stat-value">{stats.get('total', 0)}</div>
            <div class="stat-label">Total Analyses</div>
        </div>
        <div class="stat-card">
            <div class="stat-value" style="color: #10B981;">{stats.get('authentic', 0)}</div>
            <div class="stat-label">Authentic</div>
        </div>
        <div class="stat-card">
            <div class="stat-value" style="color: #F59E0B;">{stats.get('suspicious', 0) + stats.get('likely_fake', 0)}</div>
            <div class="stat-label">Suspicious / Likely Fake</div>
        </div>
        <div class="stat-card">
            <div class="stat-value" style="color: #EF4444;">{stats.get('confirmed_fake', 0)}</div>
            <div class="stat-label">Confirmed Fake</div>
        </div>
    </div>
    """


DASHBOARD_OVERVIEW_HTML = """
<div class="feature-grid">
    <div class="feature-card">
        <div class="feature-title">Audio Deepfake Detection</div>
        <div class="feature-desc">
            Multi-engine acoustic pipeline combining statistical forensics,
            pattern classification, temporal sequence analysis, and neural audio evaluation
            to detect synthetic speech.
        </div>
    </div>
    <div class="feature-card">
        <div class="feature-title">Image &amp; Provenance Forensics</div>
        <div class="feature-desc">
            Dual vision classification paired with EXIF, file header,
            and embedded watermark metadata inspection.
        </div>
    </div>
    <div class="feature-card">
        <div class="feature-title">Biometric Speaker Verification</div>
        <div class="feature-desc">
            Enrolls speaker voiceprints across a 12-feature biometric ensemble
            for identity matching and voice clone detection.
        </div>
    </div>
    <div class="feature-card">
        <div class="feature-title">Transcription &amp; Security Audit</div>
        <div class="feature-desc">
            Local speech-to-text with speaker diarization and security auditing
            for social engineering, phishing, and sensitive data leaks.
        </div>
    </div>
</div>

<div class="minimal-card" style="margin-top: 16px;">
    <div style="font-weight: 600; color: #FAFAFA; margin-bottom: 12px;">Analysis Pipeline</div>
    <div class="pipeline-row">
        <div class="pipeline-step">
            <div class="pipeline-step-num">Step 01</div>
            <div class="pipeline-step-title">Ingest</div>
            <div class="pipeline-step-desc">Upload audio, image, or chat screenshot locally</div>
        </div>
        <div class="pipeline-step">
            <div class="pipeline-step-num">Step 02</div>
            <div class="pipeline-step-title">Extract</div>
            <div class="pipeline-step-desc">Spectral, cepstral, phase, biometric, and OCR features</div>
        </div>
        <div class="pipeline-step">
            <div class="pipeline-step-num">Step 03</div>
            <div class="pipeline-step-title">Evaluate</div>
            <div class="pipeline-step-desc">Multi-engine acoustic, vision, biometric, and security verification</div>
        </div>
        <div class="pipeline-step">
            <div class="pipeline-step-num">Step 04</div>
            <div class="pipeline-step-title">Report</div>
            <div class="pipeline-step-desc">Risk verdict, forensic charts, transcripts, and JSON/MD exports</div>
        </div>
    </div>
</div>
"""

DETECTION_METHODS_MD = """
| Engine | Type | Status | Best For |
|---|---|---|---|
| **Engine 1 — Statistical Forensics** | Statistical Analysis | Active | General detection without training data |
| **Engine 2 — Pattern Classifier** | Classical ML | Trainable | Short-duration clips |
| **Engine 3 — Temporal Neural Network** | Deep Learning | Trainable | Temporal artifacts in longer audio |
| **Engine 4 — Audio Transformer** | Neural Transformer | Active | High-accuracy synthetic speech detection |
| **Biometric Voice Ensemble** | 12-Feature Verification | Active | Speaker verification and voice clone detection |

**Audio Feature Dimensions Analyzed:**
- **MFCC Variance** — Natural speech exhibits higher variation in Mel-frequency coefficients.
- **Spectral Flatness** — Synthetic audio often shows unnaturally uniform spectral shape.
- **High-Frequency Energy** — Synthetic speech commonly under-represents energy above 8 kHz.
- **Temporal Consistency** — Pitch transitions and inter-onset timing regularity patterns.
- **Silence Regularity** — Synthetic pauses tend to be unnaturally uniform.
- **Harmonic Ratio** — Harmonic-to-noise contrast across speech frames.
- **MFCC Delta Variance** — Temporal dynamics of cepstral transitions.
- **Spectral Bandwidth** — Overall frequency spread variation.
"""


# ──────────────────────────────────────────────
# Backend Execution Helpers
# ──────────────────────────────────────────────

def compute_audio_preview(file_bytes: bytes, filename: str) -> Dict[str, Any]:
    from core.audio_processor import get_audio_info, load_audio, quality_check
    from core.html_visualizer import get_audio_visualizer_html
    from core.visualizer import plot_spectrogram_plotly, plot_waveform

    waveform, sr = load_audio(file_bytes)
    quality = quality_check(waveform, sr)
    info = get_audio_info(waveform, sr)

    mime = _audio_mime_from_name(filename)
    b64_audio = base64.b64encode(file_bytes).decode("utf-8")
    viz_raw = get_audio_visualizer_html(b64_audio, mime)

    issues_html = ""
    if quality.issues:
        issues_html += "".join(
            f"<div style='color:#EF4444; margin-top:6px;'>Error: {html.escape(issue)}</div>"
            for issue in quality.issues
        )
    if quality.warnings:
        issues_html += "".join(
            f"<div style='color:#F59E0B; margin-top:6px;'>Warning: {html.escape(warn)}</div>"
            for warn in quality.warnings
        )

    info_html = f"""
    <div class="minimal-card">
        <div style="font-weight: 600; color: #FAFAFA; margin-bottom: 10px; font-size: 1rem;">Audio Properties</div>
        <div style="color: #A1A1AA; font-size: 0.9rem; line-height: 1.9;">
            <b style="color: #FAFAFA;">File:</b> {html.escape(filename)}<br>
            <b style="color: #FAFAFA;">Duration:</b> {info['duration_str']}<br>
            <b style="color: #FAFAFA;">Sample Rate:</b> {sr:,} Hz<br>
            <b style="color: #FAFAFA;">Samples:</b> {info['samples']:,}<br>
            <b style="color: #FAFAFA;">Peak dB:</b> {info['peak_db']:.1f} dB<br>
            <b style="color: #FAFAFA;">RMS dB:</b> {info['rms_db']:.1f} dB<br>
            <b style="color: #FAFAFA;">SNR:</b> {quality.snr_db:.1f} dB<br>
            <b style="color: #FAFAFA;">Quality Status:</b> {"Acceptable" if quality.is_acceptable else "Blocked (see errors)"}
        </div>
        {issues_html}
    </div>
    """

    fig_spec = plot_spectrogram_plotly(waveform, sr, title=f"Mel Spectrogram - {filename}")
    fig_wave = plot_waveform(waveform, sr, title=f"Waveform - {filename}")

    return {
        "info_html": info_html,
        "viz_raw": viz_raw,
        "fig_spec": fig_spec,
        "fig_wave": fig_wave,
    }


def execute_audio_analysis(
    file_bytes: bytes,
    filename: str,
    run_detection: bool,
    use_biometric_layer: bool,
    selected_profile: Optional[str],
    run_speaker: bool,
    run_transcribe: bool,
    audit_backend: str,
) -> Dict[str, Any]:
    from core.audio_processor import get_audio_info, load_audio, quality_check

    base_name = filename.rsplit(".", 1)[0]
    waveform, sr = load_audio(file_bytes)
    quality = quality_check(waveform, sr)
    info = get_audio_info(waveform, sr)

    if not quality.is_acceptable:
        issues_str = "; ".join(quality.issues) or "Audio failed quality checks."
        return {
            "error_html": (
                f"<div class='minimal-card' style='border-color:#EF4444; color:#EF4444;'>"
                f"Quality Check Failed: {html.escape(issues_str)}</div>"
            )
        }

    detection_cards_html = ""
    engine_analytics_md = ""
    fig_radar = None
    fig_breakdown = None
    fig_spec = None
    fig_mfcc = None
    biometric_html = ""
    feature_evidence_html = ""
    detection_result = None

    # ── 1. Deepfake Detection ──
    if run_detection:
        from core.deepfake_detector import DeepfakeDetector
        from core.visualizer import (
            plot_feature_breakdown,
            plot_feature_radar,
            plot_mfcc_heatmap,
            plot_spectrogram_plotly,
        )

        models_to_run = ["heuristic", "svm", "cnn_lstm", "MelodyMachine"]
        detection_results = {}

        for m_name in models_to_run:
            detector = DeepfakeDetector(method=m_name)
            res = detector.detect(waveform, sr)
            detection_results[m_name] = {"result": res, "detector": detector}

        cards = []
        for m_name in models_to_run:
            res = detection_results[m_name]["result"]
            det = detection_results[m_name]["detector"]
            badge_cls = _risk_badge_class(res.risk_level)
            display_title = AUDIO_ENGINE_LABELS.get(m_name, m_name)

            cards.append(f"""
            <div class="minimal-card" style="text-align: center;">
                <h4 style="color: #FAFAFA; margin-top: 0;">{html.escape(display_title)}</h4>
                <div class="badge {badge_cls}" style="font-size: 0.9rem; padding: 8px 18px; margin-bottom: 14px;">
                    {html.escape(res.risk_label)}
                </div>
                <div style="color: #A1A1AA; font-size: 0.9rem; line-height: 1.7;">
                    <b style="color: #FAFAFA;">Fake Probability:</b> {res.fake_probability:.1f}%<br>
                    <b style="color: #FAFAFA;">Processing Time:</b> {res.processing_time:.2f}s
                </div>
                <div style="color: #D4D4D8; font-size: 0.85rem; margin-top: 14px; padding: 12px;
                    background: #111111; border: 1px solid #262626; border-radius: 8px; text-align: left;">
                    {res.summary}
                </div>
            </div>
            """)

            if m_name == "MelodyMachine" and "MelodyMachine" in det.ANALYTICS:
                a = det.ANALYTICS["MelodyMachine"]
                engine_analytics_md = (
                    f"**Audio Transformer Benchmark**\n"
                    f"- **Accuracy:** `{a['accuracy']}`\n"
                    f"- **Loss:** `{a['loss']}`\n"
                    f"- **Training Epochs:** `{a['epochs']}`\n"
                    f"- **Description:** {a['description']}"
                )

        detection_cards_html = f"<div class='cards-grid-2'>{''.join(cards)}</div>"

        heuristic_res = detection_results.get("heuristic", {}).get("result")
        cnn_lstm_res = detection_results.get("cnn_lstm", {}).get("result")

        if cnn_lstm_res and "Temporal neural prediction" in cnn_lstm_res.summary:
            detection_result = cnn_lstm_res
            detection_result.feature_scores = heuristic_res.feature_scores if heuristic_res else []
        else:
            detection_result = heuristic_res

        if heuristic_res and heuristic_res.feature_scores:
            fig_radar = plot_feature_radar(heuristic_res.feature_scores)
            fig_breakdown = plot_feature_breakdown(heuristic_res.feature_scores)

        fig_spec = plot_spectrogram_plotly(waveform, sr)
        if detection_result and detection_result.features and "mfcc" in detection_result.features:
            fig_mfcc = plot_mfcc_heatmap(detection_result.features["mfcc"])

        # Dual-Layer Biometric Check
        if use_biometric_layer and selected_profile:
            try:
                from biometrics.voicecheck import MODELS, compute_score, extract_all, load_profile

                vc_profile = load_profile(selected_profile)
                test_feats = extract_all(waveform, spinner=False)

                scores = {}
                for name in MODELS:
                    if name not in vc_profile.get("features", {}):
                        scores[name] = None
                    else:
                        scores[name] = compute_score(name, test_feats.get(name), vc_profile["features"][name])

                valid_scores = [s for s in scores.values() if s is not None]
                genuine_votes = sum(1 for s in valid_scores if s >= 0.65)
                total_votes = len(valid_scores)
                vote_pct = genuine_votes / total_votes if total_votes > 0 else 0

                weights, w_scores = [], []
                for name, score in scores.items():
                    if score is None:
                        continue
                    w = 2.0 if name.startswith("GE2E") else 1.0
                    weights.append(w)
                    w_scores.append(score * w)

                final_score = sum(w_scores) / sum(weights) if weights else 0.0
                vc_verdict_fake = not (final_score >= 0.65 and vote_pct > 0.5)

                vc_color = "#EF4444" if vc_verdict_fake else "#10B981"
                vc_label = "LIKELY AI-GENERATED / FAKE" if vc_verdict_fake else "GENUINE SPEECH"
                if final_score < 0.65:
                    vc_color = "#F59E0B"
                    vc_label = "UNKNOWN SPEAKER (Identity Mismatch or Fake)"

                biometric_html = f"""
                <div class="minimal-card" style="border-left: 4px solid {vc_color};">
                    <h4 style="color: {vc_color}; margin-top: 0; margin-bottom: 12px;">Biometric Dual-Layer Check: {vc_label}</h4>
                    <div style="display: flex; gap: 40px; flex-wrap: wrap;">
                        <div>
                            <div style="color: #A1A1AA; font-size: 0.85rem;">Ensemble Score</div>
                            <div style="font-family: 'JetBrains Mono', monospace; font-size: 1.4rem; color: #FAFAFA;">{final_score:.4f}</div>
                        </div>
                        <div>
                            <div style="color: #A1A1AA; font-size: 0.85rem;">Majority Consensus</div>
                            <div style="font-family: 'JetBrains Mono', monospace; font-size: 1.4rem; color: #FAFAFA;">{genuine_votes} / {total_votes}</div>
                        </div>
                    </div>
                </div>
                """

                if vc_verdict_fake and detection_result:
                    detection_result.is_fake = True
                    detection_result.fake_probability = max(detection_result.fake_probability, 99.0)
                    detection_result.risk_level = "CONFIRMED_FAKE"
                    detection_result.risk_label = "CONFIRMED FAKE - Overridden by Biometric Check"
                    detection_result.summary = (
                        f"Biometric check detected a synthetic voice clone (Ensemble Score: {final_score:.4f}, "
                        f"Consensus: {genuine_votes}/{total_votes}). " + detection_result.summary
                    )
            except Exception as e:
                biometric_html = (
                    f"<div class='minimal-card' style='color:#EF4444;'>"
                    f"Biometric verification failed: {html.escape(str(e))}</div>"
                )

        if detection_result and detection_result.feature_scores:
            ev_blocks = []
            for score in detection_result.feature_scores:
                level_color = {
                    "normal": "#10B981",
                    "mild": "#F59E0B",
                    "moderate": "#F97316",
                    "severe": "#EF4444",
                }.get(score.anomaly_level, "#A1A1AA")

                ev_blocks.append(f"""
                <div style="padding: 10px 14px; margin: 6px 0; background: #0A0A0A;
                    border: 1px solid #262626; border-left: 3px solid {level_color}; border-radius: 6px;">
                    <div style="display: flex; justify-content: space-between; align-items: center;">
                        <b style="color: #FAFAFA;">{html.escape(score.name)}</b>
                        <span style="color: {level_color}; font-weight: 600; font-family: 'JetBrains Mono', monospace;">
                            {score.score:.0f}/100 ({score.anomaly_level.upper()})
                        </span>
                    </div>
                    <div style="color: #A1A1AA; font-size: 0.85rem; margin-top: 4px;">{html.escape(score.evidence)}</div>
                </div>
                """)
            feature_evidence_html = "".join(ev_blocks)

    # ── 2. Speaker Identification ──
    speaker_result = None
    speaker_html = ""
    fig_speaker = None

    if run_speaker:
        vc_profiles = _list_speaker_profiles()
        if not vc_profiles:
            speaker_html = (
                "<div class='minimal-card' style='color:#A1A1AA;'>"
                "No speaker profiles enrolled. Go to Speaker Profiles to enroll speakers first.</div>"
            )
        else:
            try:
                from biometrics.voicecheck import MODELS, compute_score, extract_all, load_profile
                from core.visualizer import plot_speaker_scores

                test_feats = extract_all(waveform, spinner=False)
                all_scores = {}
                for profile_name in vc_profiles:
                    prof = load_profile(profile_name)
                    scores = []
                    for name in MODELS:
                        if name not in prof.get("features", {}):
                            continue
                        score = compute_score(name, test_feats.get(name), prof["features"][name])
                        if score is not None:
                            scores.append(score)
                    all_scores[profile_name] = round(float(np.mean(scores)) if scores else 0.0, 4)

                best_name = max(all_scores, key=all_scores.get) if all_scores else "Unknown"
                best_score = all_scores.get(best_name, 0.0)
                matched = best_score >= 0.65

                class SpeakerMatch:
                    pass

                speaker_result = SpeakerMatch()
                speaker_result.matched = matched
                speaker_result.speaker_name = best_name if matched else "Unknown"
                speaker_result.similarity = best_score
                speaker_result.all_scores = all_scores
                speaker_result.confidence = "high" if best_score >= 0.90 else ("medium" if matched else "low")
                speaker_result.summary = f"Evaluated identity against {len(vc_profiles)} profiles."

                if matched:
                    match_color = "#10B981"
                    speaker_html = f"""
                    <div class="minimal-card" style="text-align: center; border-color: {match_color};">
                        <div style="font-size: 0.78rem; color: {match_color}; letter-spacing: 0.08em; text-transform: uppercase;">Identity Matched</div>
                        <div style="font-size: 1.4rem; font-weight: 700; color: #FAFAFA; margin: 6px 0;">
                            {html.escape(best_name)}
                        </div>
                        <div style="color: #A1A1AA;">
                            Similarity: <b style="color: #FAFAFA;">{best_score:.4f}</b> |
                            Confidence: <b style="color: {match_color};">{"HIGH" if best_score >= 0.90 else "MEDIUM"}</b>
                        </div>
                        <div style="color: #A1A1AA; font-size: 0.85rem; margin-top: 12px;">
                            Verified via 12-feature biometric ensemble.
                        </div>
                    </div>
                    """
                else:
                    speaker_html = f"""
                    <div class="minimal-card" style="text-align: center; border-color: #F59E0B;">
                        <div style="font-size: 0.78rem; color: #F59E0B; letter-spacing: 0.08em; text-transform: uppercase;">Unmatched</div>
                        <div style="font-size: 1.4rem; font-weight: 700; color: #FAFAFA; margin: 6px 0;">
                            Unknown Speaker
                        </div>
                        <div style="color: #A1A1AA;">
                            Best candidate: <b style="color: #FAFAFA;">{html.escape(best_name)}</b> |
                            Similarity: <b>{best_score:.4f}</b> (below 0.65 threshold)
                        </div>
                    </div>
                    """

                fig_speaker = plot_speaker_scores(all_scores)
            except Exception as e:
                speaker_html = (
                    f"<div class='minimal-card' style='color:#EF4444;'>"
                    f"Speaker recognition error: {html.escape(str(e))}</div>"
                )

    # ── 3. Transcription & Security Audit ──
    transcription_result = None
    transcript_html = ""
    segments_html = ""
    security_html = ""
    raw_llm_output = ""
    txt_export = None
    srt_export = None
    sec_report_export = None

    if run_transcribe:
        try:
            from core.llm_analyzer import LLMAnalyzer
            from core.transcriber import Transcriber, result_to_srt, result_to_txt

            transcriber = Transcriber()
            transcription_result = transcriber.transcribe(waveform, sr)

            if transcription_result.text:
                transcript_html = f"""
                <div class="minimal-card">
                    <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 12px;">
                        <b style="color: #FAFAFA; font-size: 1rem;">Full Transcript</b>
                        <span style="color: #A1A1AA; font-size: 0.8rem; font-family: 'JetBrains Mono', monospace;">
                            Language: {html.escape(transcription_result.language.upper())} |
                            Duration: {transcription_result.duration:.1f}s
                        </span>
                    </div>
                    <div style="color: #E5E5E5; font-size: 0.95rem; line-height: 1.7; padding: 14px;
                        background: #111111; border: 1px solid #262626; border-radius: 8px; white-space: pre-wrap;">{html.escape(transcription_result.text)}</div>
                </div>
                """

                if transcription_result.segments:
                    seg_rows = []
                    for seg in transcription_result.segments:
                        seg_rows.append(f"""
                        <div style="padding: 8px 12px; margin: 4px 0; background: #111111;
                            border: 1px solid #262626; border-radius: 6px; display: flex; gap: 12px; align-items: baseline;">
                            <span style="color: #A1A1AA; font-family: 'JetBrains Mono', monospace; font-size: 0.8rem; white-space: nowrap;">
                                [{seg.start:.1f}s - {seg.end:.1f}s]
                            </span>
                            <span style="color: #FAFAFA; font-size: 0.9rem;">
                                <strong style="color: #D4D4D8; margin-right: 6px;">{html.escape(seg.speaker_name)}</strong>{html.escape(seg.text)}
                            </span>
                        </div>
                        """)
                    segments_html = "".join(seg_rows)

                txt_export = (f"{base_name}_transcript.txt", result_to_txt(transcription_result))
                srt_export = (f"{base_name}_transcript.srt", result_to_srt(transcription_result))
            else:
                transcript_html = "<div class='minimal-card' style='color:#A1A1AA;'>No speech detected in the audio.</div>"

            analyzer = LLMAnalyzer()
            eval_result = analyzer.analyze_transcript(
                transcription_result.text,
                provider=_resolve_provider(audit_backend),
            )

            if "error" in eval_result:
                security_html = (
                    f"<div class='minimal-card' style='border-color:#F59E0B; color:#F59E0B;'>"
                    f"Security Evaluation Unavailable: {html.escape(eval_result['error'])}</div>"
                )
            else:
                is_threat = eval_result.get("threat_detected", False)
                border_color = "#EF4444" if is_threat else "#10B981"
                status_text = "SECURITY THREAT DETECTED" if is_threat else "No Security Threats Detected"
                threats_str = ", ".join(eval_result.get("threat_types", [])) or "None"

                security_html = f"""
                <div class="minimal-card" style="border-left: 4px solid {border_color};">
                    <div style="font-weight: 700; color: {border_color}; margin-bottom: 10px;">{status_text}</div>
                    <p style="color: #FAFAFA; margin: 6px 0;"><b>Threat Types:</b> <span style="color: {border_color};">{html.escape(threats_str)}</span></p>
                    <p style="color: #D4D4D8; line-height: 1.6; margin: 6px 0;"><b>Analysis:</b> {html.escape(str(eval_result.get('analysis', '')))}</p>
                    <p style="color: #D4D4D8; line-height: 1.6; margin: 6px 0;"><b>Recommended Action:</b> {html.escape(str(eval_result.get('recommended_action', '')))}</p>
                </div>
                """
                raw_llm_output = eval_result.get("raw_response", "")

                md_report = "# Security Evaluation Report\n\n"
                md_report += f"**Threat Detected:** {'Yes' if is_threat else 'No'}\n\n"
                md_report += f"**Threat Types:** {threats_str}\n\n"
                md_report += f"## Analysis\n{eval_result.get('analysis', '')}\n\n"
                md_report += f"## Recommended Action\n{eval_result.get('recommended_action', '')}\n\n"
                md_report += "---\n## Timestamped Segments\n\n"
                for seg in transcription_result.segments:
                    speaker = f"[{seg.speaker_name}] " if hasattr(seg, "speaker_name") else ""
                    md_report += f"**[{seg.start:.1f}s - {seg.end:.1f}s]** {speaker}{seg.text}\n\n"

                sec_report_export = (f"{base_name}_security_report.md", md_report)

        except Exception as e:
            transcript_html = (
                f"<div class='minimal-card' style='border-color:#EF4444; color:#EF4444;'>"
                f"Transcription error: {html.escape(str(e))}</div>"
            )

    # ── 4. Save to DB & Full JSON Export ──
    json_export = None
    if detection_result:
        try:
            db = Database()
            feature_summary = {}
            if detection_result.feature_scores:
                feature_summary = {
                    s.name: {"score": s.score, "level": s.anomaly_level}
                    for s in detection_result.feature_scores
                }

            db.save_analysis(
                filename=filename,
                duration=info["duration"],
                result="FAKE" if detection_result.is_fake else "REAL",
                fake_probability=detection_result.fake_probability,
                risk_level=detection_result.risk_level,
                method=detection_result.method,
                summary=_clean_summary_text(detection_result.summary),
                transcript=transcription_result.text if transcription_result else "",
                speaker_match=speaker_result.speaker_name if speaker_result and speaker_result.matched else "",
                speaker_similarity=speaker_result.similarity if speaker_result else 0.0,
                features_json=json.dumps(feature_summary),
                processing_time=detection_result.processing_time,
            )
            save_msg = "<div style='color:#10B981; font-size:0.85rem; margin-top:8px;'>Analysis saved to history database.</div>"
        except Exception as e:
            save_msg = f"<div style='color:#F59E0B; font-size:0.85rem; margin-top:8px;'>Could not save to history: {html.escape(str(e))}</div>"

        detection_cards_html += save_msg

        report = {
            "filename": filename,
            "audio_info": info,
            "detection": {
                "fake_probability": detection_result.fake_probability,
                "risk_level": detection_result.risk_level,
                "method": AUDIO_ENGINE_LABELS.get(detection_result.method, detection_result.method),
                "summary": _clean_summary_text(detection_result.summary),
                "processing_time": detection_result.processing_time,
                "features": {
                    s.name: {
                        "score": s.score,
                        "anomaly_level": s.anomaly_level,
                        "evidence": s.evidence,
                    }
                    for s in detection_result.feature_scores
                } if detection_result.feature_scores else {},
            },
            "speaker": {
                "matched": speaker_result.matched if speaker_result else False,
                "name": speaker_result.speaker_name if speaker_result else "",
                "similarity": speaker_result.similarity if speaker_result else 0,
                "scores": speaker_result.all_scores if speaker_result else {},
            } if speaker_result else None,
            "transcript": transcription_result.text if transcription_result else "",
        }
        json_export = (f"{base_name}_report.json", json.dumps(report, indent=2, default=str))

    return {
        "detection_cards_html": detection_cards_html,
        "engine_analytics_md": engine_analytics_md,
        "fig_radar": fig_radar,
        "fig_breakdown": fig_breakdown,
        "fig_spec": fig_spec,
        "fig_mfcc": fig_mfcc,
        "biometric_html": biometric_html,
        "feature_evidence_html": feature_evidence_html,
        "speaker_html": speaker_html,
        "fig_speaker": fig_speaker,
        "transcript_html": transcript_html,
        "segments_html": segments_html,
        "security_html": security_html,
        "raw_llm_output": raw_llm_output,
        "txt_export": txt_export,
        "srt_export": srt_export,
        "sec_report_export": sec_report_export,
        "json_export": json_export,
    }


def execute_image_analysis(file_bytes: bytes, filename: str) -> Dict[str, str]:
    from core.image_detector import ImageDeepfakeDetector

    models_to_run = ["prithivMLmods", "buildborderless", "SynthID & C2PA"]
    results = {}
    errors = []

    for m_name in models_to_run:
        try:
            detector = ImageDeepfakeDetector(method=m_name)
            results[m_name] = detector.detect(file_bytes)
        except Exception as e:
            display_name = IMAGE_ENGINE_LABELS.get(m_name, m_name)
            errors.append(f"{display_name} failed: {e}")

    cards_html = ""
    analytics_md_parts = []

    if results:
        cards = []
        for m_name, result in results.items():
            badge_cls = _risk_badge_class(result.risk_level)
            display_name = IMAGE_ENGINE_LABELS.get(m_name, m_name)
            cards.append(f"""
            <div class="minimal-card" style="text-align: center;">
                <h4 style="color: #FAFAFA; margin-top: 0;">{html.escape(display_name)}</h4>
                <div class="badge {badge_cls}" style="font-size: 0.9rem; padding: 8px 18px; margin-bottom: 14px;">
                    {html.escape(result.risk_label)}
                </div>
                <div style="color: #A1A1AA; font-size: 0.9rem; line-height: 1.7;">
                    <b style="color: #FAFAFA;">AI Probability:</b> {result.fake_probability:.1f}%<br>
                    <b style="color: #FAFAFA;">Processing Time:</b> {result.processing_time:.2f}s
                </div>
                <div style="color: #D4D4D8; font-size: 0.85rem; margin-top: 14px; padding: 12px;
                    background: #111111; border: 1px solid #262626; border-radius: 8px; text-align: left;">
                    {html.escape(result.summary)}
                </div>
            </div>
            """)

            if result.model_analytics:
                a = result.model_analytics
                if m_name == "prithivMLmods":
                    analytics_md_parts.append(
                        f"### {display_name}\n"
                        f"- **Accuracy:** `{a['accuracy']}`\n"
                        f"- **Precision (Real/Fake):** `{a['precision_real']}` / `{a['precision_fake']}`\n"
                        f"- **Recall (Real/Fake):** `{a['recall_real']}` / `{a['recall_fake']}`\n"
                        f"- **F1-Score (Real/Fake):** `{a['f1_real']}` / `{a['f1_fake']}`\n"
                        f"- **Support:** `{a['support_total']}` samples\n"
                        f"- **Description:** Vision classifier trained to distinguish authentic photographs from synthetic images.\n"
                    )
                elif m_name == "buildborderless":
                    analytics_md_parts.append(
                        f"### {display_name}\n"
                        f"- **Accuracy:** `{a['accuracy']}`\n"
                        f"- **F1-Score:** `{a['f1_score']}`\n"
                        f"- **AUC-ROC:** `{a['auc_roc']}`\n"
                        f"- **False Positive Rate:** `{a['fp_rate']}`\n"
                        f"- **Training Data:** `{a['training_data']}`\n"
                        f"- **Description:** Large-scale vision forensics classifier covering thousands of image generators.\n"
                    )
                elif m_name == "SynthID & C2PA":
                    part = (
                        f"### {display_name}\n"
                        f"- **Accuracy:** `{a['accuracy']}`\n"
                        f"- **Description:** Scans image EXIF data, PNG headers, and binary manifests for embedded provenance signatures and watermarks.\n"
                    )
                    if "raw_metadata" in a and a["raw_metadata"]:
                        part += "\n**Extracted Metadata:**\n"
                        for k, v in a["raw_metadata"].items():
                            part += f"- **{k}:** `{v}`\n"
                    analytics_md_parts.append(part)

        cards_html = f"<div class='cards-grid-3'>{''.join(cards)}</div>"

        try:
            db = Database()
            primary_result = max(results.values(), key=lambda r: r.fake_probability)
            db.save_analysis(
                filename=filename,
                duration=0.0,
                result="FAKE" if primary_result.is_fake else "REAL",
                fake_probability=primary_result.fake_probability,
                risk_level=primary_result.risk_level,
                method="Ensemble (Image)",
                summary=f"Analyzed with multimodal vision detectors. Highest confidence: {primary_result.fake_probability:.1f}%",
                processing_time=sum(r.processing_time for r in results.values()),
                media_type="image",
            )
            cards_html += "<div style='color:#10B981; font-size:0.85rem; margin-top:8px;'>Analysis saved to history database.</div>"
        except Exception as e:
            cards_html += f"<div style='color:#F59E0B; font-size:0.85rem; margin-top:8px;'>Could not save to history: {html.escape(str(e))}</div>"

    if errors:
        cards_html += "".join(
            f"<div class='minimal-card' style='color:#EF4444;'>{html.escape(err)}</div>"
            for err in errors
        )

    return {
        "cards_html": cards_html,
        "analytics_md": "\n\n".join(analytics_md_parts),
    }


def enroll_speaker_profile(speaker_name: str, uploaded_files: List[Any]) -> str:
    name_clean = (speaker_name or "").strip()
    if not name_clean:
        return "<div class='minimal-card' style='color:#F59E0B;'>Enter a speaker name to begin enrollment.</div>"
    if not uploaded_files:
        return "<div class='minimal-card' style='color:#F59E0B;'>Upload at least one audio sample.</div>"

    try:
        from biometrics.voicecheck import MODELS, extract_all, save_profile
        from core.audio_processor import load_audio

        feature_bank = {k: [] for k in MODELS}
        files_used = []

        for uf in uploaded_files:
            wav, _ = load_audio(uf.getvalue())
            feats = extract_all(wav, spinner=False)
            for k, v in feats.items():
                if v is not None:
                    feature_bank[k].append(v)
            files_used.append(uf.name)

        centroid_bank = {}
        for model_name, feat_list in feature_bank.items():
            if not feat_list:
                continue
            mat = np.stack(feat_list)
            centroid = mat.mean(0)
            n = np.linalg.norm(centroid)
            if n > 1e-9:
                centroid = centroid / n
            centroid_bank[model_name] = {"centroid": centroid, "samples": feat_list}

        save_profile(name_clean, centroid_bank, files_used)

        return f"""
        <div class="minimal-card" style="border-left: 4px solid #10B981;">
            <div style="color: #10B981; font-weight: 700; margin-bottom: 6px;">Speaker Enrolled Successfully</div>
            <div style="color: #D4D4D8; font-size: 0.9rem;">
                <b>Profile:</b> {html.escape(name_clean)}<br>
                <b>Files processed:</b> {len(files_used)}<br>
                <b>Active feature channels extracted:</b> {len(centroid_bank)} / 12
            </div>
        </div>
        """
    except Exception as e:
        return (
            f"<div class='minimal-card' style='border-color:#EF4444; color:#EF4444;'>"
            f"Enrollment failed: {html.escape(str(e))}</div>"
        )


def test_speaker_match(file_bytes: bytes, threshold: float) -> Dict[str, str]:
    from biometrics.voicecheck import MODELS, PROFILES_DIR, compute_score, extract_all, load_profile
    from core.audio_processor import load_audio

    profiles = sorted([p.stem for p in PROFILES_DIR.glob("*.json")]) if PROFILES_DIR.exists() else []
    if not profiles:
        return {
            "verdict_html": "<div class='minimal-card' style='color:#F59E0B;'>No speaker profiles enrolled. Enroll speakers first.</div>",
            "breakdown_html": "",
        }

    try:
        wav, _ = load_audio(file_bytes)
        test_feats = extract_all(wav, spinner=False)

        best_name = None
        best_score = -1.0

        for profile_name in profiles:
            prof = load_profile(profile_name)
            scores = {}
            for name in MODELS:
                if name not in prof.get("features", {}):
                    scores[name] = None
                    continue
                scores[name] = compute_score(name, test_feats.get(name), prof["features"][name])

            valid = [s for s in scores.values() if s is not None]
            if valid:
                weights, w_scores = [], []
                for name, s in scores.items():
                    if s is None:
                        continue
                    w = 2.0 if name.startswith("GE2E") else 1.0
                    weights.append(w)
                    w_scores.append(s * w)
                final_score = sum(w_scores) / sum(weights)
            else:
                final_score = 0.0

            if final_score > best_score:
                best_score = final_score
                best_name = profile_name

        if best_name and best_score >= threshold:
            prof = load_profile(best_name)
            final_scores = {}
            for name in MODELS:
                if name not in prof.get("features", {}):
                    continue
                final_scores[name] = compute_score(name, test_feats.get(name), prof["features"][name])

            valid_scores = [s for s in final_scores.values() if s is not None]
            genuine_votes = sum(1 for s in valid_scores if s >= threshold)
            total_votes = len(valid_scores)
            is_genuine = best_score >= threshold and genuine_votes > (total_votes / 2)

            if is_genuine:
                color = "#10B981"
                verdict_text = "GENUINE MATCH"
                desc = "Voice biometrically matches the enrolled profile."
            else:
                color = "#F59E0B"
                verdict_text = "AI CLONE DETECTED"
                desc = "Acoustic mismatch. This audio may be synthetic or a deepfake clone."

            verdict_html = f"""
            <div class="minimal-card" style="text-align: center; border-color: {color};">
                <div style="font-size: 1.4rem; font-weight: 700; color: {color}; margin-bottom: 6px;">
                    {html.escape(best_name)}
                </div>
                <div style="color: #FAFAFA; font-weight: 700; letter-spacing: 0.04em;">
                    {verdict_text}
                </div>
                <div style="color: #A1A1AA; font-size: 0.9rem; margin-top: 8px;">
                    {desc}
                </div>
                <hr class="section-divider" style="margin: 14px 0;">
                <div style="display: flex; justify-content: space-between; font-size: 0.85rem; color: #A1A1AA;">
                    <span>Ensemble Score</span>
                    <span style="color: #FAFAFA; font-weight: 700; font-family: 'JetBrains Mono', monospace;">{best_score:.4f}</span>
                </div>
                <div style="display: flex; justify-content: space-between; font-size: 0.85rem; color: #A1A1AA; margin-top: 6px;">
                    <span>Consensus Votes</span>
                    <span style="color: #FAFAFA; font-weight: 700; font-family: 'JetBrains Mono', monospace;">{genuine_votes} / {total_votes}</span>
                </div>
            </div>
            """

            bars = ["<div class='minimal-card'><div style='font-weight:600; color:#FAFAFA; margin-bottom:12px;'>Biometric Feature Breakdown</div>"]
            for name, score in final_scores.items():
                if score is None:
                    continue
                display_feat = BIOMETRIC_FEATURE_LABELS.get(name, name)
                bar_color = "#10B981" if score >= threshold else "#EF4444"
                pct = min(100.0, max(0.0, score * 100.0))
                bars.append(f"""
                <div style="margin-bottom: 10px;">
                    <div style="display: flex; justify-content: space-between; font-size: 0.82rem; margin-bottom: 3px;">
                        <span style="color: #FAFAFA;">{html.escape(display_feat)}</span>
                        <span style="color: {bar_color}; font-weight: 600; font-family: 'JetBrains Mono', monospace;">{score:.4f}</span>
                    </div>
                    <div style="height: 6px; background: #1F1F1F; border-radius: 3px; overflow: hidden;">
                        <div style="height: 100%; width: {pct:.1f}%; background: {bar_color}; border-radius: 3px;"></div>
                    </div>
                </div>
                """)
            bars.append("</div>")
            return {"verdict_html": verdict_html, "breakdown_html": "".join(bars)}

        return {
            "verdict_html": f"""
            <div class="minimal-card" style="text-align: center; border-color: #EF4444;">
                <div style="font-size: 1.3rem; font-weight: 700; color: #EF4444;">Unknown Speaker</div>
                <div style="color: #A1A1AA; margin-top: 6px;">
                    No match above threshold ({threshold:.2f}). Best score: {best_score:.4f}
                </div>
            </div>
            """,
            "breakdown_html": "",
        }
    except Exception as e:
        return {
            "verdict_html": (
                f"<div class='minimal-card' style='border-color:#EF4444; color:#EF4444;'>"
                f"Verification error: {html.escape(str(e))}</div>"
            ),
            "breakdown_html": "",
        }


def execute_standalone_transcription(
    file_bytes: bytes,
    filename: str,
    language: str,
    model_size: str,
    audit_backend: str,
) -> Dict[str, Any]:
    try:
        from core.audio_processor import get_audio_info, load_audio
        from core.llm_analyzer import LLMAnalyzer
        from core.transcriber import Transcriber, result_to_srt, result_to_txt

        base_name = filename.rsplit(".", 1)[0]
        waveform, sr = load_audio(file_bytes)
        info = get_audio_info(waveform, sr)

        lang_param = None if language == "Auto-detect" else language
        transcriber = Transcriber(model_size=model_size)
        result = transcriber.transcribe(waveform, sr, language=lang_param)

        if not result.text:
            return {
                "metrics_html": "<div class='minimal-card' style='color:#A1A1AA;'>No speech detected in the audio.</div>",
            }

        metrics_html = f"""
        <div class="stat-grid">
            <div class="stat-card">
                <div class="stat-value" style="font-size: 1.5rem;">{info['duration_str']}</div>
                <div class="stat-label">Duration</div>
            </div>
            <div class="stat-card">
                <div class="stat-value" style="font-size: 1.5rem;">{html.escape(result.language.upper())}</div>
                <div class="stat-label">Language</div>
            </div>
            <div class="stat-card">
                <div class="stat-value" style="font-size: 1.5rem;">{len(result.segments)}</div>
                <div class="stat-label">Segments</div>
            </div>
        </div>
        """

        transcript_html = f"""
        <div class="minimal-card">
            <div style="font-weight: 600; color: #FAFAFA; font-size: 1rem; margin-bottom: 10px;">Full Transcript</div>
            <div style="color: #E5E5E5; font-size: 0.95rem; line-height: 1.75; padding: 14px;
                background: #111111; border: 1px solid #262626; border-radius: 8px; white-space: pre-wrap;">{html.escape(result.text)}</div>
        </div>
        """

        seg_blocks = []
        for i, seg in enumerate(result.segments):
            seg_blocks.append(f"""
            <div style="padding: 10px 14px; margin: 4px 0; background: #0A0A0A;
                border: 1px solid #262626; border-left: 3px solid #FAFAFA; border-radius: 6px;">
                <div style="display: flex; justify-content: space-between; align-items: center;">
                    <span style="color: #FAFAFA; font-family: 'JetBrains Mono', monospace; font-size: 0.8rem;
                        padding: 2px 8px; background: #1A1A1A; border: 1px solid #333333; border-radius: 4px;">
                        {seg.start:.1f}s - {seg.end:.1f}s
                    </span>
                    <span style="color: #71717A; font-size: 0.75rem;">Segment {i + 1} | {html.escape(seg.speaker_name)}</span>
                </div>
                <div style="color: #E5E5E5; font-size: 0.94rem; margin-top: 8px; line-height: 1.6;">
                    {html.escape(seg.text)}
                </div>
            </div>
            """)
        segments_html = "".join(seg_blocks)

        txt_export = (f"{base_name}_transcript.txt", result_to_txt(result))
        srt_export = (f"{base_name}_transcript.srt", result_to_srt(result))
        raw_export = (f"{base_name}_raw.txt", result.text)

        analyzer = LLMAnalyzer()
        eval_result = analyzer.analyze_transcript(
            result.text,
            provider=_resolve_provider(audit_backend),
        )

        sec_export = None
        raw_llm = ""
        if "error" in eval_result:
            security_html = (
                f"<div class='minimal-card' style='border-color:#F59E0B; color:#F59E0B;'>"
                f"Security Evaluation Unavailable: {html.escape(eval_result['error'])}</div>"
            )
        else:
            is_threat = eval_result.get("threat_detected", False)
            border_color = "#EF4444" if is_threat else "#10B981"
            status_text = "SECURITY THREAT DETECTED" if is_threat else "No Security Threats Detected"
            threats_str = ", ".join(eval_result.get("threat_types", [])) or "None"

            security_html = f"""
            <div class="minimal-card" style="border-left: 4px solid {border_color};">
                <div style="font-weight: 700; color: {border_color}; margin-bottom: 10px;">{status_text}</div>
                <p style="color: #FAFAFA; margin: 6px 0;"><b>Threat Types:</b> <span style="color: {border_color};">{html.escape(threats_str)}</span></p>
                <p style="color: #D4D4D8; line-height: 1.6; margin: 6px 0;"><b>Analysis:</b> {html.escape(str(eval_result.get('analysis', '')))}</p>
                <p style="color: #D4D4D8; line-height: 1.6; margin: 6px 0;"><b>Recommended Action:</b> {html.escape(str(eval_result.get('recommended_action', '')))}</p>
            </div>
            """
            raw_llm = eval_result.get("raw_response", "")

            md_report = "# Security Evaluation Report\n\n"
            md_report += f"**Threat Detected:** {'Yes' if is_threat else 'No'}\n\n"
            md_report += f"**Threat Types:** {threats_str}\n\n"
            md_report += f"## Analysis\n{eval_result.get('analysis', '')}\n\n"
            md_report += f"## Recommended Action\n{eval_result.get('recommended_action', '')}\n\n"
            md_report += "---\n## Timestamped Segments\n\n"
            for seg in result.segments:
                md_report += f"**[{seg.start:.1f}s - {seg.end:.1f}s]** {seg.text}\n\n"

            sec_export = (f"{base_name}_security_report.md", md_report)

        return {
            "metrics_html": metrics_html,
            "transcript_html": transcript_html,
            "segments_html": segments_html,
            "security_html": security_html,
            "raw_llm": raw_llm,
            "txt_export": txt_export,
            "srt_export": srt_export,
            "raw_export": raw_export,
            "sec_export": sec_export,
        }
    except Exception as e:
        return {
            "metrics_html": (
                f"<div class='minimal-card' style='border-color:#EF4444; color:#EF4444;'>"
                f"Transcription error: {html.escape(str(e))}</div>"
            )
        }


def execute_chat_analysis(uploaded_files: List[Any], audit_backend: str) -> Dict[str, Any]:
    analyzer = get_vision_analyzer()
    db = Database()
    provider = _resolve_provider(audit_backend)

    results_html = []
    ocr_parts = []
    raw_parts = []
    report_exports = []

    for uf in uploaded_files:
        fname = uf.name
        image = Image.open(BytesIO(uf.getvalue()))

        start_time = time.time()
        eval_result = analyzer.analyze_chat_screenshot(image, provider=provider)
        proc_time = time.time() - start_time

        if "error" in eval_result:
            results_html.append(
                f"<div class='minimal-card' style='border-color:#EF4444; color:#EF4444;'>"
                f"<b>{html.escape(fname)}:</b> Security Evaluation Unavailable: {html.escape(eval_result['error'])}"
                f"</div>"
            )
            continue

        is_threat = eval_result.get("threat_detected", False)
        border_color = "#EF4444" if is_threat else "#10B981"
        status_text = "SECURITY THREAT DETECTED" if is_threat else "No Security Threats Detected"
        threats_str = ", ".join(eval_result.get("threat_types", [])) or "None"

        db.save_analysis(
            filename=fname,
            duration=0.0,
            result="Threat Detected" if is_threat else "Clean",
            fake_probability=100.0 if is_threat else 0.0,
            risk_level="CONFIRMED_FAKE" if is_threat else "AUTHENTIC",
            method="vision_llm",
            summary=f"Threats: {threats_str}. Analysis: {eval_result.get('analysis', '')}",
            transcript=eval_result.get("ocr_text", ""),
            processing_time=proc_time,
            media_type="image",
        )

        results_html.append(f"""
        <div class="minimal-card" style="border-left: 4px solid {border_color};">
            <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 10px;">
                <b style="color: #FAFAFA; font-size: 1rem;">{html.escape(fname)}</b>
                <span style="color: {border_color}; font-weight: 700; font-size: 0.85rem;">{status_text}</span>
            </div>
            <p style="color: #FAFAFA; margin: 6px 0;"><b>Threat Types:</b> <span style="color: {border_color};">{html.escape(threats_str)}</span></p>
            <p style="color: #D4D4D8; line-height: 1.6; margin: 6px 0;"><b>Analysis:</b> {html.escape(str(eval_result.get('analysis', '')))}</p>
            <p style="color: #D4D4D8; line-height: 1.6; margin: 6px 0;"><b>Recommended Action:</b> {html.escape(str(eval_result.get('recommended_action', '')))}</p>
        </div>
        """)

        ocr_text = eval_result.get("ocr_text", "No text extracted.")
        ocr_parts.append(f"=== {fname} ===\n{ocr_text}")

        if "raw_response" in eval_result:
            raw_parts.append(f"=== {fname} ===\n{eval_result['raw_response']}")

        md_report = f"# Chat Security Evaluation: {fname}\n\n"
        md_report += f"**Threat Detected:** {'Yes' if is_threat else 'No'}\n\n"
        md_report += f"**Threat Types:** {threats_str}\n\n"
        md_report += f"## Analysis\n{eval_result.get('analysis', '')}\n\n"
        md_report += f"## Recommended Action\n{eval_result.get('recommended_action', '')}\n\n"
        md_report += f"---\n## Extracted OCR Text\n```text\n{ocr_text}\n```\n"

        report_exports.append((f"{fname.rsplit('.', 1)[0]}_chat_security_report.md", md_report))

    return {
        "results_html": "".join(results_html),
        "ocr_text": "\n\n".join(ocr_parts),
        "raw_text": "\n\n".join(raw_parts),
        "report_exports": report_exports,
    }


def build_history_data(risk_filter: str) -> Dict[str, Any]:
    try:
        db = Database()
        stats = db.get_stats()
    except Exception:
        return {
            "stats_html": "<div class='minimal-card' style='color:#EF4444;'>Database unavailable.</div>",
            "list_html": "",
            "export_json": "",
        }

    stats_html = f"""
    <div class="stat-grid">
        <div class="stat-card">
            <div class="stat-value">{stats.get('total', 0)}</div>
            <div class="stat-label">Total</div>
        </div>
        <div class="stat-card">
            <div class="stat-value" style="color: #10B981;">{stats.get('authentic', 0)}</div>
            <div class="stat-label">Authentic</div>
        </div>
        <div class="stat-card">
            <div class="stat-value" style="color: #F59E0B;">{stats.get('suspicious', 0)}</div>
            <div class="stat-label">Suspicious</div>
        </div>
        <div class="stat-card">
            <div class="stat-value" style="color: #F97316;">{stats.get('likely_fake', 0)}</div>
            <div class="stat-label">Likely Fake</div>
        </div>
        <div class="stat-card">
            <div class="stat-value" style="color: #EF4444;">{stats.get('confirmed_fake', 0)}</div>
            <div class="stat-label">Confirmed Fake</div>
        </div>
    </div>
    """

    risk_param = None if risk_filter == "All" else risk_filter
    items, total = db.list_analyses(limit=50, risk_level=risk_param)

    if not items:
        list_html = """
        <div class="minimal-card" style="text-align: center; padding: 36px;">
            <div style="font-size: 1.1rem; color: #FAFAFA; font-weight: 600;">No Analyses Found</div>
            <div style="color: #A1A1AA; margin-top: 6px;">
                Run an audio, image, or chat analysis to populate the history log.
            </div>
        </div>
        """
    else:
        rows = [
            f"<div style='color:#A1A1AA; font-size:0.85rem; margin-bottom:10px;'>"
            f"Showing {len(items)} of {total} record(s)</div>"
        ]
        for item in items:
            risk_level = item.get("risk_level", "AUTHENTIC")
            color = RISK_COLORS.get(risk_level, "#A1A1AA")
            created = item.get("created_at", "")[:19].replace("T", " ")
            speaker_part = f" | Speaker: {html.escape(item['speaker_match'])}" if item.get("speaker_match") else ""
            summary_clean = html.escape(_clean_summary_text(item.get("summary", "No summary available"))[:220])
            raw_method = item.get("method", "heuristic")
            method_display = HISTORY_METHOD_LABELS.get(raw_method, raw_method)

            rows.append(f"""
            <div class="minimal-card" style="border-left: 4px solid {color}; padding: 14px 18px;">
                <div style="display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 8px;">
                    <div>
                        <span style="font-weight: 600; color: #FAFAFA; font-size: 0.98rem;">
                            {html.escape(item.get('filename', 'Unknown'))}
                        </span>
                        <span style="color: #71717A; font-size: 0.8rem; margin-left: 10px; font-family: 'JetBrains Mono', monospace;">
                            {html.escape(created)}
                        </span>
                    </div>
                    <div style="display: flex; gap: 12px; align-items: center;">
                        <span style="color: {color}; font-weight: 600; font-family: 'JetBrains Mono', monospace;">
                            {item.get('fake_probability', 0):.1f}%
                        </span>
                        <span style="color: {color}; font-size: 0.78rem; padding: 3px 10px;
                            background: rgba(255,255,255,0.03); border: 1px solid {color}; border-radius: 999px;">
                            {html.escape(risk_level.replace('_', ' '))}
                        </span>
                    </div>
                </div>
                <div style="color: #A1A1AA; font-size: 0.85rem; margin-top: 8px;">
                    {summary_clean}
                </div>
                <div style="color: #71717A; font-size: 0.75rem; margin-top: 6px; font-family: 'JetBrains Mono', monospace;">
                    Type: {html.escape(item.get('media_type', 'audio'))} |
                    Duration: {item.get('duration', 0):.1f}s |
                    Engine: {html.escape(method_display)} |
                    Processing: {item.get('processing_time', 0):.2f}s{speaker_part}
                </div>
            </div>
            """)
        list_html = "".join(rows)

    return {
        "stats_html": stats_html,
        "list_html": list_html,
        "export_json": db.export_to_json(),
    }


# ──────────────────────────────────────────────
# UI Tab Renderers
# ──────────────────────────────────────────────

def render_overview_tab():
    if st.button("Refresh Statistics", key="dash_refresh_btn"):
        pass

    st.markdown(render_dashboard_stats_html(), unsafe_allow_html=True)
    st.markdown(DASHBOARD_OVERVIEW_HTML, unsafe_allow_html=True)

    with st.expander("Detection Engines & Research Basis", expanded=False):
        st.markdown(DETECTION_METHODS_MD)


def render_analyze_audio_tab():
    col_input, col_info = st.columns([2, 1])

    with col_input:
        uploaded_audio = st.file_uploader(
            "Upload Audio File",
            type=sorted(SUPPORTED_FORMATS),
            key="analyze_audio_uploader",
        )
        recorded_audio = None
        if hasattr(st, "audio_input"):
            recorded_audio = st.audio_input(
                "Or Record Audio via Microphone",
                sample_rate=16000,
                key="analyze_audio_mic",
            )

    active_audio = uploaded_audio if uploaded_audio is not None else recorded_audio

    if active_audio is not None:
        audio_bytes = active_audio.getvalue()
        audio_name = getattr(active_audio, "name", None) or "microphone_recording.wav"
        preview_sig = (audio_name, len(audio_bytes))

        if st.session_state.get("audio_preview_sig") != preview_sig:
            with st.spinner("Loading audio diagnostics..."):
                st.session_state["audio_preview_data"] = compute_audio_preview(audio_bytes, audio_name)
                st.session_state["audio_preview_sig"] = preview_sig

        preview = st.session_state["audio_preview_data"]
        with col_input:
            st.iframe(preview["viz_raw"], height=365, alt="Interactive audio spectrum visualizer")
        with col_info:
            st.markdown(preview["info_html"], unsafe_allow_html=True)

        p_col1, p_col2 = st.columns(2)
        with p_col1:
            st.plotly_chart(preview["fig_spec"], width="stretch", theme=None, key="preview_spec_chart")
        with p_col2:
            st.plotly_chart(preview["fig_wave"], width="stretch", theme=None, key="preview_wave_chart")
    else:
        with col_info:
            st.markdown(
                """
                <div class="minimal-card" style="text-align: center; padding: 36px;">
                    <div style="font-size: 1.1rem; font-weight: 600; color: #FAFAFA;">Upload an Audio File to Begin</div>
                    <div style="color: #A1A1AA; font-size: 0.9rem; margin-top: 6px;">
                        Supported formats: WAV, MP3, FLAC, OGG, M4A, WMA, AAC, OPUS
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("<hr class='section-divider'>", unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        chk_detection = st.checkbox("Deepfake Detection", value=True, key="chk_detection")
        chk_biometric = st.checkbox("Biometric Dual-Layer Check", value=True, key="chk_biometric")
    with c2:
        profiles = _list_speaker_profiles()
        selected_profile = st.selectbox(
            "Target Speaker Profile (for Dual-Layer Check)",
            options=profiles if profiles else ["(No profiles enrolled)"],
            disabled=not bool(profiles),
            key="audio_profile_select",
        )
        if not profiles:
            selected_profile = None
        if st.button("Refresh Profiles", key="refresh_audio_profiles_btn"):
            st.rerun()
    with c3:
        chk_speaker = st.checkbox("Speaker Identification", value=True, key="chk_speaker")
        chk_transcribe = st.checkbox("Transcription & Security Audit", value=True, key="chk_transcribe")
    with c4:
        audio_audit_backend = st.radio(
            "Security Audit Backend",
            options=AUDIT_BACKEND_CHOICES,
            index=_default_audit_backend_index(),
            key="audio_audit_backend",
        )
        st.caption(_audit_backend_status_md())

    if st.button("Run Analysis", type="primary", width="stretch", key="analyze_audio_btn"):
        if active_audio is None:
            st.session_state["audio_analysis_result"] = {
                "error_html": "<div class='minimal-card' style='color:#F59E0B;'>Please upload or record an audio file first.</div>"
            }
        else:
            with st.spinner("Running multimodal audio forensic pipeline..."):
                st.session_state["audio_analysis_result"] = execute_audio_analysis(
                    file_bytes=active_audio.getvalue(),
                    filename=getattr(active_audio, "name", None) or "microphone_recording.wav",
                    run_detection=chk_detection,
                    use_biometric_layer=chk_biometric,
                    selected_profile=selected_profile,
                    run_speaker=chk_speaker,
                    run_transcribe=chk_transcribe,
                    audit_backend=audio_audit_backend,
                )

    st.markdown("<hr class='section-divider'>", unsafe_allow_html=True)

    res = st.session_state.get("audio_analysis_result")
    if res:
        if "error_html" in res:
            st.markdown(res["error_html"], unsafe_allow_html=True)
            return

        if res.get("detection_cards_html"):
            st.markdown(res["detection_cards_html"], unsafe_allow_html=True)
        if res.get("engine_analytics_md"):
            st.markdown(res["engine_analytics_md"])

        if res.get("fig_radar") or res.get("fig_breakdown"):
            r_col, b_col = st.columns(2)
            with r_col:
                if res.get("fig_radar"):
                    st.plotly_chart(res["fig_radar"], width="stretch", theme=None, key="result_radar_chart")
            with b_col:
                if res.get("fig_breakdown"):
                    st.plotly_chart(res["fig_breakdown"], width="stretch", theme=None, key="result_breakdown_chart")

        if res.get("fig_spec") or res.get("fig_mfcc"):
            with st.expander("Detailed Acoustic Visualizations", expanded=False):
                d_col1, d_col2 = st.columns(2)
                with d_col1:
                    if res.get("fig_spec"):
                        st.plotly_chart(res["fig_spec"], width="stretch", theme=None, key="detail_spec_chart")
                with d_col2:
                    if res.get("fig_mfcc"):
                        st.plotly_chart(res["fig_mfcc"], width="stretch", theme=None, key="detail_mfcc_chart")

        if res.get("biometric_html"):
            st.markdown(res["biometric_html"], unsafe_allow_html=True)

        if res.get("feature_evidence_html"):
            with st.expander("Per-Feature Evidence", expanded=False):
                st.markdown(res["feature_evidence_html"], unsafe_allow_html=True)

        if res.get("speaker_html") or res.get("fig_speaker"):
            s_col1, s_col2 = st.columns(2)
            with s_col1:
                if res.get("speaker_html"):
                    st.markdown(res["speaker_html"], unsafe_allow_html=True)
            with s_col2:
                if res.get("fig_speaker"):
                    st.plotly_chart(res["fig_speaker"], width="stretch", theme=None, key="speaker_scores_chart")

        if res.get("transcript_html"):
            st.markdown(res["transcript_html"], unsafe_allow_html=True)

        if res.get("segments_html"):
            with st.expander("Timestamped Segments", expanded=False):
                st.markdown(res["segments_html"], unsafe_allow_html=True)

        if res.get("security_html"):
            st.markdown(res["security_html"], unsafe_allow_html=True)

        if res.get("raw_llm_output"):
            with st.expander("Raw Security Audit Output", expanded=False):
                st.code(res["raw_llm_output"], language="json")

        exports = [
            ("Download Transcript (.txt)", res.get("txt_export"), "text/plain", "dl_audio_txt"),
            ("Download Subtitles (.srt)", res.get("srt_export"), "text/plain", "dl_audio_srt"),
            ("Download Security Report (.md)", res.get("sec_report_export"), "text/markdown", "dl_audio_sec"),
            ("Download Full Report (.json)", res.get("json_export"), "application/json", "dl_audio_json"),
        ]
        active_exports = [e for e in exports if e[1] is not None]
        if active_exports:
            dl_cols = st.columns(len(active_exports))
            for idx, (label, item, mime, key) in enumerate(active_exports):
                fname, content = item
                with dl_cols[idx]:
                    st.download_button(
                        label=label,
                        data=content,
                        file_name=fname,
                        mime=mime,
                        width="stretch",
                        key=key,
                    )


def render_analyze_image_tab():
    col_left, col_right = st.columns(2)

    with col_left:
        uploaded_img = st.file_uploader(
            "Upload Image File (JPG, PNG, WebP)",
            type=["jpg", "jpeg", "png", "webp"],
            key="analyze_image_uploader",
        )
        if uploaded_img is not None:
            st.image(uploaded_img.getvalue(), caption=uploaded_img.name, width="stretch")

        if st.button("Run Image Analysis", type="primary", width="stretch", key="analyze_image_btn"):
            if uploaded_img is None:
                st.session_state["image_analysis_result"] = {
                    "cards_html": "<div class='minimal-card' style='color:#F59E0B;'>Please upload an image file first.</div>",
                    "analytics_md": "",
                }
            else:
                with st.spinner("Running vision detectors and provenance metadata scan..."):
                    st.session_state["image_analysis_result"] = execute_image_analysis(
                        uploaded_img.getvalue(),
                        uploaded_img.name,
                    )

    with col_right:
        img_res = st.session_state.get("image_analysis_result")
        if img_res:
            st.markdown(img_res["cards_html"], unsafe_allow_html=True)
        else:
            st.markdown(
                """
                <div class="minimal-card" style="text-align: center; padding: 48px 24px;">
                    <div style="font-size: 1.1rem; font-weight: 600; color: #FAFAFA;">Upload an Image File to Begin</div>
                    <div style="color: #A1A1AA; font-size: 0.9rem; margin-top: 8px;">
                        Vision classifiers and provenance metadata scanners will analyze the image for AI generation.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    img_res = st.session_state.get("image_analysis_result")
    if img_res and img_res.get("analytics_md"):
        with st.expander("Detector Analytics & Extracted Metadata", expanded=False):
            st.markdown(img_res["analytics_md"])


def render_speaker_profiles_tab():
    sub_enroll, sub_manage, sub_verify = st.tabs([
        "Enroll Speaker",
        "Manage Profiles",
        "Test Match (Dual Verification)",
    ])

    with sub_enroll:
        st.markdown("Upload one or more audio samples of a known speaker to build a 12-feature biometric voice profile.")
        e_col1, e_col2 = st.columns(2)
        with e_col1:
            enroll_name = st.text_input("Speaker Name", placeholder="e.g., Alice", key="enroll_speaker_name")
        with e_col2:
            enroll_files = st.file_uploader(
                "Upload Voice Samples",
                type=sorted(SUPPORTED_FORMATS),
                accept_multiple_files=True,
                key="enroll_speaker_files",
            )

        if st.button("Enroll Speaker", type="primary", key="enroll_speaker_btn"):
            with st.spinner("Extracting 12 biometric feature channels..."):
                st.session_state["enroll_status_html"] = enroll_speaker_profile(enroll_name, enroll_files)

        if st.session_state.get("enroll_status_html"):
            st.markdown(st.session_state["enroll_status_html"], unsafe_allow_html=True)

    with sub_manage:
        from biometrics.voicecheck import PROFILES_DIR

        if st.button("Refresh Profiles", key="manage_refresh_btn"):
            st.session_state.pop("delete_status_html", None)

        profiles = sorted(PROFILES_DIR.glob("*.json")) if PROFILES_DIR.exists() else []
        names = [p.stem for p in profiles]

        if not profiles:
            st.markdown(
                """
                <div class="minimal-card" style="text-align: center; padding: 36px;">
                    <div style="font-size: 1.1rem; color: #FAFAFA; font-weight: 600;">No Speakers Enrolled</div>
                    <div style="color: #A1A1AA; margin-top: 8px;">
                        Use the Enroll Speaker tab to register biometric voice profiles.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            cards = [
                f"<div style='color:#A1A1AA; font-size:0.85rem; margin-bottom:10px;'>"
                f"{len(profiles)} enrolled profile(s)</div>"
            ]
            for profile_path in profiles:
                prof_name = profile_path.stem
                try:
                    prof_data = json.loads(profile_path.read_text(encoding="utf-8"))
                    files_count = len(prof_data.get("files", []))
                    active_models = len(prof_data.get("features", {}))
                except Exception:
                    files_count = 0
                    active_models = 0

                cards.append(f"""
                <div class="minimal-card" style="display: flex; align-items: center; gap: 16px;">
                    <div style="width: 44px; height: 44px; border-radius: 50%; background: #18181B; border: 1px solid #3F3F46;
                        display: flex; align-items: center; justify-content: center; font-size: 1.1rem; color: #FAFAFA; font-weight: 700; flex-shrink: 0;">
                        {html.escape(prof_name[0].upper())}
                    </div>
                    <div>
                        <div style="font-weight: 600; color: #FAFAFA; font-size: 1rem;">{html.escape(prof_name)}</div>
                        <div style="color: #A1A1AA; font-size: 0.82rem;">
                            Audio samples: {files_count} | Active feature channels: {active_models}
                        </div>
                    </div>
                </div>
                """)
            st.markdown("".join(cards), unsafe_allow_html=True)

            d_col1, d_col2 = st.columns([3, 1])
            with d_col1:
                delete_target = st.selectbox(
                    "Select Profile to Delete",
                    options=names,
                    key="delete_profile_select",
                )
            with d_col2:
                st.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
                if st.button("Delete Selected Profile", key="delete_profile_btn"):
                    target = PROFILES_DIR / f"{delete_target}.json"
                    if target.exists():
                        target.unlink()
                        st.session_state["delete_status_html"] = (
                            f"<div style='color:#10B981;'>Deleted speaker profile: {html.escape(delete_target)}</div>"
                        )
                        st.rerun()
                    else:
                        st.session_state["delete_status_html"] = (
                            f"<div style='color:#EF4444;'>Profile not found: {html.escape(delete_target)}</div>"
                        )

        if st.session_state.get("delete_status_html"):
            st.markdown(st.session_state["delete_status_html"], unsafe_allow_html=True)

    with sub_verify:
        st.markdown("Evaluate test audio against all enrolled speaker profiles using weighted ensemble scoring and majority consensus.")
        v_col1, v_col2 = st.columns(2)
        with v_col1:
            test_audio = st.file_uploader(
                "Upload Test Audio",
                type=sorted(SUPPORTED_FORMATS),
                key="test_match_uploader",
            )
            test_mic = None
            if hasattr(st, "audio_input"):
                test_mic = st.audio_input("Or Record Test Audio", sample_rate=16000, key="test_match_mic")
        with v_col2:
            test_threshold = st.slider(
                "Verification Threshold",
                min_value=0.50,
                max_value=0.90,
                value=0.65,
                step=0.01,
                key="test_match_threshold",
            )

        active_test_audio = test_audio if test_audio is not None else test_mic

        if st.button("Run Dual Verification", type="primary", key="test_match_btn"):
            if active_test_audio is None:
                st.session_state["test_match_result"] = {
                    "verdict_html": "<div class='minimal-card' style='color:#F59E0B;'>Upload or record a test audio file first.</div>",
                    "breakdown_html": "",
                }
            else:
                with st.spinner("Running 12-channel biometric consensus..."):
                    st.session_state["test_match_result"] = test_speaker_match(
                        active_test_audio.getvalue(),
                        test_threshold,
                    )

        tm_res = st.session_state.get("test_match_result")
        if tm_res:
            r1, r2 = st.columns(2)
            with r1:
                st.markdown(tm_res.get("verdict_html", ""), unsafe_allow_html=True)
            with r2:
                if tm_res.get("breakdown_html"):
                    st.markdown(tm_res["breakdown_html"], unsafe_allow_html=True)


def render_transcription_tab():
    t_col1, t_col2, t_col3 = st.columns(3)
    with t_col1:
        tr_language = st.selectbox(
            "Language",
            options=["Auto-detect", "en", "es", "fr", "de", "it", "pt", "ru", "zh", "ja", "ko", "ar", "hi"],
            index=0,
            key="tr_language_select",
        )
    with t_col2:
        tr_model_size = st.selectbox(
            "Transcription Quality Tier",
            options=["tiny", "base", "small", "medium", "large"],
            index=1,
            key="tr_model_size_select",
        )
    with t_col3:
        tr_audit_backend = st.radio(
            "Security Audit Backend",
            options=AUDIT_BACKEND_CHOICES,
            index=_default_audit_backend_index(),
            key="tr_audit_backend",
        )
    st.caption(_audit_backend_status_md())

    tr_uploaded = st.file_uploader(
        "Upload Audio File",
        type=sorted(SUPPORTED_FORMATS),
        key="tr_audio_uploader",
    )
    tr_mic = None
    if hasattr(st, "audio_input"):
        tr_mic = st.audio_input("Or Record Audio", sample_rate=16000, key="tr_audio_mic")

    active_tr_audio = tr_uploaded if tr_uploaded is not None else tr_mic

    if st.button("Transcribe & Audit", type="primary", width="stretch", key="tr_run_btn"):
        if active_tr_audio is None:
            st.session_state["transcription_result"] = {
                "metrics_html": "<div class='minimal-card' style='color:#F59E0B;'>Upload or record an audio file to transcribe.</div>"
            }
        else:
            with st.spinner("Transcribing audio and running security audit..."):
                st.session_state["transcription_result"] = execute_standalone_transcription(
                    file_bytes=active_tr_audio.getvalue(),
                    filename=getattr(active_tr_audio, "name", None) or "recording.wav",
                    language=tr_language,
                    model_size=tr_model_size,
                    audit_backend=tr_audit_backend,
                )

    tr_res = st.session_state.get("transcription_result")
    if tr_res:
        if tr_res.get("metrics_html"):
            st.markdown(tr_res["metrics_html"], unsafe_allow_html=True)
        if tr_res.get("transcript_html"):
            st.markdown(tr_res["transcript_html"], unsafe_allow_html=True)
        if tr_res.get("segments_html"):
            with st.expander("Timestamped Segments", expanded=False):
                st.markdown(tr_res["segments_html"], unsafe_allow_html=True)
        if tr_res.get("security_html"):
            st.markdown(tr_res["security_html"], unsafe_allow_html=True)
        if tr_res.get("raw_llm"):
            with st.expander("Raw Security Audit Output", expanded=False):
                st.code(tr_res["raw_llm"], language="json")

        exports = [
            ("Plain Text (.txt)", tr_res.get("txt_export"), "text/plain", "dl_tr_txt"),
            ("Subtitles (.srt)", tr_res.get("srt_export"), "text/plain", "dl_tr_srt"),
            ("Raw Text (.txt)", tr_res.get("raw_export"), "text/plain", "dl_tr_raw"),
            ("Security Report (.md)", tr_res.get("sec_export"), "text/markdown", "dl_tr_sec"),
        ]
        active_exports = [e for e in exports if e[1] is not None]
        if active_exports:
            dl_cols = st.columns(len(active_exports))
            for idx, (label, item, mime, key) in enumerate(active_exports):
                fname, content = item
                with dl_cols[idx]:
                    st.download_button(
                        label=label,
                        data=content,
                        file_name=fname,
                        mime=mime,
                        width="stretch",
                        key=key,
                    )


def render_chat_analysis_tab():
    st.markdown(
        "Upload chat screenshots (PNG, JPG, JPEG). Automated OCR extracts text and "
        "local or Hack Club AI analysis evaluates both text and visual layout for social engineering, phishing, or data leaks."
    )

    chat_audit_backend = st.radio(
        "Security Audit Backend",
        options=AUDIT_BACKEND_CHOICES,
        index=_default_audit_backend_index(),
        key="chat_audit_backend",
    )
    st.caption(_audit_backend_status_md())

    chat_files = st.file_uploader(
        "Upload Chat Screenshots",
        type=["png", "jpg", "jpeg"],
        accept_multiple_files=True,
        key="chat_files_uploader",
    )

    if st.button("Run OCR & Security Scan", type="primary", width="stretch", key="chat_scan_btn"):
        if not chat_files:
            st.session_state["chat_analysis_result"] = {
                "results_html": "<div class='minimal-card' style='color:#F59E0B;'>Upload one or more chat screenshot images first.</div>",
                "ocr_text": "",
                "raw_text": "",
                "report_exports": [],
            }
        else:
            with st.spinner("Running OCR and chat security audit..."):
                st.session_state["chat_analysis_result"] = execute_chat_analysis(
                    chat_files,
                    chat_audit_backend,
                )

    chat_res = st.session_state.get("chat_analysis_result")
    if chat_res:
        if chat_res.get("results_html"):
            st.markdown(chat_res["results_html"], unsafe_allow_html=True)
        if chat_res.get("ocr_text"):
            with st.expander("Extracted OCR Text", expanded=False):
                st.text_area("OCR Text", value=chat_res["ocr_text"], height=220, key="chat_ocr_display")
        if chat_res.get("raw_text"):
            with st.expander("Raw Security Audit Output", expanded=False):
                st.text_area("Raw Response", value=chat_res["raw_text"], height=220, key="chat_raw_display")
        if chat_res.get("report_exports"):
            for idx, (fname, content) in enumerate(chat_res["report_exports"]):
                st.download_button(
                    label=f"Download Security Report: {fname}",
                    data=content,
                    file_name=fname,
                    mime="text/markdown",
                    key=f"dl_chat_report_{idx}",
                )


def render_history_tab():
    h_col1, h_col2, h_col3 = st.columns([3, 1, 1])
    with h_col1:
        risk_filter = st.selectbox(
            "Filter by Risk Level",
            options=["All", "AUTHENTIC", "SUSPICIOUS", "LIKELY_FAKE", "CONFIRMED_FAKE"],
            index=0,
            key="hist_risk_filter",
        )
    with h_col2:
        st.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
        if st.button("Refresh History", width="stretch", key="hist_refresh_btn"):
            st.session_state.pop("hist_clear_msg", None)
    with h_col3:
        st.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
        if st.button("Clear All History", width="stretch", key="hist_clear_btn"):
            db = Database()
            count = db.clear_all_analyses()
            st.session_state["hist_clear_msg"] = (
                f"<div style='color:#10B981; font-size:0.85rem; margin-bottom:8px;'>"
                f"Cleared {count} analysis record(s).</div>"
            )

    if st.session_state.get("hist_clear_msg"):
        st.markdown(st.session_state["hist_clear_msg"], unsafe_allow_html=True)

    hist_data = build_history_data(risk_filter)
    st.markdown(hist_data["stats_html"], unsafe_allow_html=True)
    st.markdown(hist_data["list_html"], unsafe_allow_html=True)

    if hist_data.get("export_json"):
        st.download_button(
            label="Export All History (JSON)",
            data=hist_data["export_json"],
            file_name="cyber_trident_history.json",
            mime="application/json",
            key="hist_export_btn",
        )


# ──────────────────────────────────────────────
# Main Application Entry Point
# ──────────────────────────────────────────────

def main():
    st.markdown(f"<style>{CUSTOM_CSS}</style>", unsafe_allow_html=True)

    st.markdown(
        f"""
        <div class="app-header">
            <div>
                <h1 class="app-title">{html.escape(APP_NAME)}</h1>
                <div class="app-subtitle">{html.escape(APP_TAGLINE)} | Multimodal Audio &amp; Image AI Forensics</div>
            </div>
            <div class="app-meta">v{html.escape(APP_VERSION)} | Local Inference</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tabs = st.tabs([
        "Overview",
        "Analyze Audio",
        "Analyze Image",
        "Speaker Profiles",
        "Transcription",
        "Chat Analysis",
        "History",
    ])

    with tabs[0]:
        render_overview_tab()
    with tabs[1]:
        render_analyze_audio_tab()
    with tabs[2]:
        render_analyze_image_tab()
    with tabs[3]:
        render_speaker_profiles_tab()
    with tabs[4]:
        render_transcription_tab()
    with tabs[5]:
        render_chat_analysis_tab()
    with tabs[6]:
        render_history_tab()

    st.markdown(
        f"""
        <div style="text-align: center; color: #52525B; font-size: 0.8rem; padding: 28px 0 12px 0; border-top: 1px solid #18181B; margin-top: 28px;">
            {html.escape(APP_NAME)} v{html.escape(APP_VERSION)} | Local Processing | No Data Leaves Your Machine
        </div>
        """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
