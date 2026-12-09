"""
Cyber Trident — Multimodal AI Forensics & Cybersecurity Analysis Platform
Gradio web application entry point.
"""

import html
import inspect
import json
import re
import tempfile
import time
from pathlib import Path
from typing import List, Optional, Tuple

import gradio as gr
import numpy as np
from PIL import Image

try:
    import spaces
except ImportError:
    spaces = None


def _spaces_gpu(duration: int = 120):
    """Register a Gradio handler with @spaces.GPU when running on HF Spaces ZeroGPU."""
    def decorator(fn):
        if spaces is not None and hasattr(spaces, "GPU"):
            return spaces.GPU(duration=duration)(fn)
        return fn
    return decorator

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


# ──────────────────────────────────────────────
# Helpers & Cached Resources
# ──────────────────────────────────────────────

_vision_analyzer = None
_EXPORT_DIR = Path(tempfile.gettempdir()) / "cyber_trident_exports"
_EXPORT_DIR.mkdir(parents=True, exist_ok=True)


def get_vision_analyzer():
    """Lazily initialize and cache the VisionOCRAnalyzer."""
    global _vision_analyzer
    if _vision_analyzer is None:
        from core.vision_analyzer import VisionOCRAnalyzer
        _vision_analyzer = VisionOCRAnalyzer(vision_model="qwen3.5:9b")
    return _vision_analyzer


def _write_export_file(filename: str, content: str) -> str:
    """Write text content to a temporary export file and return its path."""
    safe_name = "".join(c if c.isalnum() or c in "._-" else "_" for c in filename)
    out_path = _EXPORT_DIR / safe_name
    out_path.write_text(content, encoding="utf-8")
    return str(out_path)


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


AUDIT_BACKEND_CHOICES = ["Local Security Auditor", "Hack Club AI API"]


def _default_audit_backend() -> str:
    status = get_hackclub_status()
    return "Hack Club AI API" if status["configured"] else "Local Security Auditor"


def _resolve_provider(backend_label: str) -> str:
    return "hackclub" if backend_label == "Hack Club AI API" else "local"


def _audit_backend_status_md() -> str:
    status = get_hackclub_status()
    if status["in_hf_spaces"] and status["configured"]:
        return "Security Audit Secret: `HACKCLUB_AI_API_KEY` active in Hugging Face Spaces."
    if status["in_hf_spaces"]:
        return "Running on Hugging Face Spaces. Configure `HACKCLUB_AI_API_KEY` in Space Settings -> Secrets to enable Hack Club AI API."
    return "Running locally. The `HACKCLUB_AI_API_KEY` secret is only available inside Hugging Face Spaces."


# ──────────────────────────────────────────────
# Minimal Black Theme & CSS
# ──────────────────────────────────────────────

MINIMAL_BLACK_THEME = gr.themes.Base(
    primary_hue=gr.themes.colors.neutral,
    secondary_hue=gr.themes.colors.neutral,
    neutral_hue=gr.themes.colors.neutral,
    font=[gr.themes.GoogleFont("Inter"), "ui-sans-serif", "system-ui", "sans-serif"],
    font_mono=[gr.themes.GoogleFont("JetBrains Mono"), "ui-monospace", "Consolas", "monospace"],
).set(
    body_background_fill="#000000",
    body_background_fill_dark="#000000",
    body_text_color="#FAFAFA",
    body_text_color_dark="#FAFAFA",
    body_text_color_subdued="#A1A1AA",
    body_text_color_subdued_dark="#A1A1AA",
    background_fill_primary="#000000",
    background_fill_primary_dark="#000000",
    background_fill_secondary="#0A0A0A",
    background_fill_secondary_dark="#0A0A0A",
    block_background_fill="#0A0A0A",
    block_background_fill_dark="#0A0A0A",
    block_border_color="#262626",
    block_border_color_dark="#262626",
    block_border_width="1px",
    block_label_background_fill="#0A0A0A",
    block_label_background_fill_dark="#0A0A0A",
    block_label_text_color="#D4D4D8",
    block_label_text_color_dark="#D4D4D8",
    block_title_text_color="#FAFAFA",
    block_title_text_color_dark="#FAFAFA",
    border_color_primary="#262626",
    border_color_primary_dark="#262626",
    border_color_accent="#52525B",
    border_color_accent_dark="#52525B",
    input_background_fill="#111111",
    input_background_fill_dark="#111111",
    input_border_color="#262626",
    input_border_color_dark="#262626",
    input_border_color_focus="#52525B",
    input_border_color_focus_dark="#52525B",
    button_primary_background_fill="#FAFAFA",
    button_primary_background_fill_dark="#FAFAFA",
    button_primary_background_fill_hover="#E5E5E5",
    button_primary_background_fill_hover_dark="#E5E5E5",
    button_primary_text_color="#000000",
    button_primary_text_color_dark="#000000",
    button_primary_border_color="#FAFAFA",
    button_primary_border_color_dark="#FAFAFA",
    button_secondary_background_fill="#141414",
    button_secondary_background_fill_dark="#141414",
    button_secondary_background_fill_hover="#1F1F1F",
    button_secondary_background_fill_hover_dark="#1F1F1F",
    button_secondary_text_color="#FAFAFA",
    button_secondary_text_color_dark="#FAFAFA",
    button_secondary_border_color="#2E2E2E",
    button_secondary_border_color_dark="#2E2E2E",
    panel_background_fill="#0A0A0A",
    panel_background_fill_dark="#0A0A0A",
    panel_border_color="#262626",
    panel_border_color_dark="#262626",
    table_even_background_fill="#0A0A0A",
    table_even_background_fill_dark="#0A0A0A",
    table_odd_background_fill="#111111",
    table_odd_background_fill_dark="#111111",
    table_border_color="#262626",
    table_border_color_dark="#262626",
    checkbox_background_color="#111111",
    checkbox_background_color_dark="#111111",
    checkbox_background_color_selected="#FAFAFA",
    checkbox_background_color_selected_dark="#FAFAFA",
    checkbox_border_color="#404040",
    checkbox_border_color_dark="#404040",
    slider_color="#FAFAFA",
    slider_color_dark="#FAFAFA",
)

CUSTOM_CSS = """
body, .gradio-container {
    background-color: #000000 !important;
    color: #FAFAFA !important;
    font-family: 'Inter', sans-serif !important;
}
.gradio-container {
    max-width: 1440px !important;
    margin: 0 auto !important;
}
.app-header {
    border-bottom: 1px solid #262626;
    padding: 24px 0 18px 0;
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
}
.app-subtitle {
    font-size: 0.92rem;
    color: #A1A1AA;
    margin-top: 4px;
}
.app-meta {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.78rem;
    color: #71717A;
    border: 1px solid #262626;
    background: #0A0A0A;
    padding: 6px 12px;
    border-radius: 6px;
}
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
    font-family: 'JetBrains Mono', monospace;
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
    align-items: center;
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
    font-family: 'JetBrains Mono', monospace;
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
.tabs > .tab-nav {
    border-bottom: 1px solid #262626 !important;
    background: #000000 !important;
}
.tabs > .tab-nav > button {
    color: #A1A1AA !important;
    font-weight: 500 !important;
    border: none !important;
    background: transparent !important;
}
.tabs > .tab-nav > button.selected {
    color: #FAFAFA !important;
    border-bottom: 2px solid #FAFAFA !important;
    background: #0A0A0A !important;
}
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
# Dashboard Logic
# ──────────────────────────────────────────────

def render_dashboard_stats() -> str:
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
            Local speech-to-text with speaker diarization and local security auditing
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
# Analyze Audio Tab Logic
# ──────────────────────────────────────────────

def preview_uploaded_audio(audio_path: Optional[str]):
    if not audio_path:
        empty_html = """
        <div class="minimal-card" style="text-align: center; padding: 36px;">
            <div style="font-size: 1.1rem; font-weight: 600; color: #FAFAFA;">Upload an Audio File to Begin</div>
            <div style="color: #A1A1AA; font-size: 0.9rem; margin-top: 6px;">
                Supported formats: WAV, MP3, FLAC, OGG, M4A, WMA, AAC, OPUS
            </div>
        </div>
        """
        return empty_html, "", None, None

    import base64
    from core.audio_processor import get_audio_info, load_audio, quality_check
    from core.html_visualizer import get_audio_visualizer_html
    from core.visualizer import plot_spectrogram_plotly, plot_waveform

    p = Path(audio_path)
    file_bytes = p.read_bytes()
    filename = p.name

    waveform, sr = load_audio(file_bytes)
    quality = quality_check(waveform, sr)
    info = get_audio_info(waveform, sr)

    ext = p.suffix.lstrip(".").lower() or "wav"
    mime = f"audio/{ext}"
    b64_audio = base64.b64encode(file_bytes).decode("utf-8")
    viz_raw = get_audio_visualizer_html(b64_audio, mime)
    viz_iframe = (
        f'<iframe srcdoc="{html.escape(viz_raw, quote=True)}" '
        'style="width:100%; height:365px; border:none; border-radius:10px; background:#000000;"></iframe>'
    )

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

    return info_html, viz_iframe, fig_spec, fig_wave


@_spaces_gpu(duration=180)
def run_audio_analysis(
    audio_path: Optional[str],
    run_detection: bool,
    use_biometric_layer: bool,
    selected_profile: Optional[str],
    run_speaker: bool,
    run_transcribe: bool,
    audit_backend: str,
):
    if not audio_path:
        return (
            "<div class='minimal-card' style='color:#F59E0B;'>Please upload an audio file first.</div>",
            "",
            None,
            None,
            None,
            None,
            "",
            "",
            "",
            None,
            "",
            "",
            "",
            None,
            None,
            None,
            None,
            None,
        )

    from core.audio_processor import get_audio_info, load_audio, quality_check

    p = Path(audio_path)
    file_bytes = p.read_bytes()
    filename = p.name
    base_name = filename.rsplit(".", 1)[0]

    waveform, sr = load_audio(file_bytes)
    quality = quality_check(waveform, sr)
    info = get_audio_info(waveform, sr)

    if not quality.is_acceptable:
        issues_str = "; ".join(quality.issues) or "Audio failed quality checks."
        return (
            f"<div class='minimal-card' style='border-color:#EF4444; color:#EF4444;'>Quality Check Failed: {html.escape(issues_str)}</div>",
            "",
            None,
            None,
            None,
            None,
            "",
            "",
            "",
            None,
            "",
            "",
            "",
            None,
            None,
            None,
            None,
            None,
        )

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
                biometric_html = f"<div class='minimal-card' style='color:#EF4444;'>Biometric verification failed: {html.escape(str(e))}</div>"

        # Per-feature evidence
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
            speaker_html = "<div class='minimal-card' style='color:#A1A1AA;'>No speaker profiles enrolled. Go to Speaker Profiles to enroll speakers first.</div>"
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
                speaker_html = f"<div class='minimal-card' style='color:#EF4444;'>Speaker recognition error: {html.escape(str(e))}</div>"

    # ── 3. Transcription & Security Audit ──
    transcription_result = None
    transcript_html = ""
    segments_html = ""
    security_html = ""
    raw_llm_output = ""
    txt_file_path = None
    srt_file_path = None
    sec_report_path = None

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

                txt_file_path = _write_export_file(f"{base_name}_transcript.txt", result_to_txt(transcription_result))
                srt_file_path = _write_export_file(f"{base_name}_transcript.srt", result_to_srt(transcription_result))
            else:
                transcript_html = "<div class='minimal-card' style='color:#A1A1AA;'>No speech detected in the audio.</div>"

            # Security Audit
            analyzer = LLMAnalyzer()
            eval_result = analyzer.analyze_transcript(
                transcription_result.text,
                provider=_resolve_provider(audit_backend),
            )

            if "error" in eval_result:
                security_html = f"<div class='minimal-card' style='border-color:#F59E0B; color:#F59E0B;'>Security Evaluation Unavailable: {html.escape(eval_result['error'])}</div>"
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

                sec_report_path = _write_export_file(f"{base_name}_security_report.md", md_report)

        except Exception as e:
            transcript_html = f"<div class='minimal-card' style='border-color:#EF4444; color:#EF4444;'>Transcription error: {html.escape(str(e))}</div>"

    # ── 4. Save to DB & Full JSON Export ──
    json_report_path = None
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
        json_report_path = _write_export_file(f"{base_name}_report.json", json.dumps(report, indent=2, default=str))

    return (
        detection_cards_html,
        engine_analytics_md,
        fig_radar,
        fig_breakdown,
        fig_spec,
        fig_mfcc,
        biometric_html,
        feature_evidence_html,
        speaker_html,
        fig_speaker,
        transcript_html,
        segments_html,
        security_html,
        raw_llm_output,
        txt_file_path,
        srt_file_path,
        sec_report_path,
        json_report_path,
    )


# ──────────────────────────────────────────────
# Analyze Image Tab Logic
# ──────────────────────────────────────────────

@_spaces_gpu(duration=120)
def run_image_analysis(image_path: Optional[str]) -> Tuple[str, str]:
    if not image_path:
        return (
            "<div class='minimal-card' style='color:#F59E0B;'>Please upload an image file first.</div>",
            "",
        )

    p = Path(image_path)
    file_bytes = p.read_bytes()
    filename = p.name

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

    return cards_html, "\n\n".join(analytics_md_parts)


# ──────────────────────────────────────────────
# Speaker Profiles Tab Logic
# ──────────────────────────────────────────────

def enroll_speaker_profile(speaker_name: str, files: Optional[List[str]]):
    name_clean = (speaker_name or "").strip()
    if not name_clean:
        return "<div class='minimal-card' style='color:#F59E0B;'>Enter a speaker name to begin enrollment.</div>"
    if not files:
        return "<div class='minimal-card' style='color:#F59E0B;'>Upload at least one audio sample.</div>"

    try:
        from biometrics.voicecheck import MODELS, extract_all, save_profile
        from core.audio_processor import load_audio

        feature_bank = {k: [] for k in MODELS}
        files_used = []

        for f_path in files:
            p = Path(f_path)
            wav, _ = load_audio(p.read_bytes())
            feats = extract_all(wav, spinner=False)
            for k, v in feats.items():
                if v is not None:
                    feature_bank[k].append(v)
            files_used.append(p.name)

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
        return f"<div class='minimal-card' style='border-color:#EF4444; color:#EF4444;'>Enrollment failed: {html.escape(str(e))}</div>"


def list_profiles_ui():
    from biometrics.voicecheck import PROFILES_DIR

    profiles = sorted(PROFILES_DIR.glob("*.json")) if PROFILES_DIR.exists() else []
    names = [p.stem for p in profiles]

    if not profiles:
        cards_html = """
        <div class="minimal-card" style="text-align: center; padding: 36px;">
            <div style="font-size: 1.1rem; color: #FAFAFA; font-weight: 600;">No Speakers Enrolled</div>
            <div style="color: #A1A1AA; margin-top: 8px;">
                Use the Enroll Speaker tab to register biometric voice profiles.
            </div>
        </div>
        """
    else:
        cards = [f"<div style='color:#A1A1AA; font-size:0.85rem; margin-bottom:10px;'>{len(profiles)} enrolled profile(s)</div>"]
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
        cards_html = "".join(cards)

    return cards_html, gr.update(choices=names, value=names[0] if names else None), gr.update(choices=names, value=names[0] if names else None)


def delete_speaker_profile(profile_name: Optional[str]):
    from biometrics.voicecheck import PROFILES_DIR

    if not profile_name:
        cards_html, dd1, dd2 = list_profiles_ui()
        return "<div style='color:#F59E0B;'>Select a profile to delete.</div>", cards_html, dd1, dd2

    target = PROFILES_DIR / f"{profile_name}.json"
    if target.exists():
        target.unlink()
        status = f"<div style='color:#10B981;'>Deleted speaker profile: {html.escape(profile_name)}</div>"
    else:
        status = f"<div style='color:#EF4444;'>Profile not found: {html.escape(profile_name)}</div>"

    cards_html, dd1, dd2 = list_profiles_ui()
    return status, cards_html, dd1, dd2


def test_speaker_match(test_audio_path: Optional[str], threshold: float) -> Tuple[str, str]:
    if not test_audio_path:
        return "<div class='minimal-card' style='color:#F59E0B;'>Upload a test audio file first.</div>", ""

    from biometrics.voicecheck import MODELS, PROFILES_DIR, compute_score, extract_all, load_profile
    from core.audio_processor import load_audio

    profiles = sorted([p.stem for p in PROFILES_DIR.glob("*.json")]) if PROFILES_DIR.exists() else []
    if not profiles:
        return "<div class='minimal-card' style='color:#F59E0B;'>No speaker profiles enrolled. Enroll speakers first.</div>", ""

    try:
        wav, _ = load_audio(Path(test_audio_path).read_bytes())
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
            breakdown_html = "".join(bars)
            return verdict_html, breakdown_html

        return f"""
        <div class="minimal-card" style="text-align: center; border-color: #EF4444;">
            <div style="font-size: 1.3rem; font-weight: 700; color: #EF4444;">Unknown Speaker</div>
            <div style="color: #A1A1AA; margin-top: 6px;">
                No match above threshold ({threshold:.2f}). Best score: {best_score:.4f}
            </div>
        </div>
        """, ""
    except Exception as e:
        return f"<div class='minimal-card' style='border-color:#EF4444; color:#EF4444;'>Verification error: {html.escape(str(e))}</div>", ""


# ──────────────────────────────────────────────
# Transcription Tab Logic
# ──────────────────────────────────────────────

@_spaces_gpu(duration=180)
def run_standalone_transcription(
    audio_path: Optional[str],
    language: str,
    model_size: str,
    audit_backend: str,
):
    if not audio_path:
        return (
            "<div class='minimal-card' style='color:#F59E0B;'>Upload an audio file to transcribe.</div>",
            "",
            "",
            "",
            "",
            None,
            None,
            None,
            None,
        )

    try:
        from core.audio_processor import get_audio_info, load_audio
        from core.llm_analyzer import LLMAnalyzer
        from core.transcriber import Transcriber, result_to_srt, result_to_txt

        p = Path(audio_path)
        file_bytes = p.read_bytes()
        base_name = p.name.rsplit(".", 1)[0]

        waveform, sr = load_audio(file_bytes)
        info = get_audio_info(waveform, sr)

        lang_param = None if language == "Auto-detect" else language
        transcriber = Transcriber(model_size=model_size)
        result = transcriber.transcribe(waveform, sr, language=lang_param)

        if not result.text:
            return (
                "<div class='minimal-card' style='color:#A1A1AA;'>No speech detected in the audio.</div>",
                "",
                "",
                "",
                "",
                None,
                None,
                None,
                None,
            )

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

        txt_path = _write_export_file(f"{base_name}_transcript.txt", result_to_txt(result))
        srt_path = _write_export_file(f"{base_name}_transcript.srt", result_to_srt(result))
        raw_path = _write_export_file(f"{base_name}_raw.txt", result.text)

        analyzer = LLMAnalyzer()
        eval_result = analyzer.analyze_transcript(
            result.text,
            provider=_resolve_provider(audit_backend),
        )

        sec_report_path = None
        raw_llm = ""
        if "error" in eval_result:
            security_html = f"<div class='minimal-card' style='border-color:#F59E0B; color:#F59E0B;'>Security Evaluation Unavailable: {html.escape(eval_result['error'])}</div>"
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

            sec_report_path = _write_export_file(f"{base_name}_security_report.md", md_report)

        return (
            metrics_html,
            transcript_html,
            segments_html,
            security_html,
            raw_llm,
            txt_path,
            srt_path,
            raw_path,
            sec_report_path,
        )
    except Exception as e:
        return (
            f"<div class='minimal-card' style='border-color:#EF4444; color:#EF4444;'>Transcription error: {html.escape(str(e))}</div>",
            "",
            "",
            "",
            "",
            None,
            None,
            None,
            None,
        )


# ──────────────────────────────────────────────
# Chat Analysis Tab Logic
# ──────────────────────────────────────────────

def run_chat_analysis(files: Optional[List[str]], audit_backend: str) -> Tuple[str, str, str, List[str]]:
    if not files:
        return (
            "<div class='minimal-card' style='color:#F59E0B;'>Upload one or more chat screenshot images first.</div>",
            "",
            "",
            [],
        )

    analyzer = get_vision_analyzer()
    db = Database()
    provider = _resolve_provider(audit_backend)

    results_html = []
    ocr_parts = []
    raw_parts = []
    report_files = []

    for f_path in files:
        p = Path(f_path)
        fname = p.name
        image = Image.open(p)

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

        report_files.append(
            _write_export_file(f"{fname.rsplit('.', 1)[0]}_chat_security_report.md", md_report)
        )

    return (
        "".join(results_html),
        "\n\n".join(ocr_parts),
        "\n\n".join(raw_parts),
        report_files,
    )


# ──────────────────────────────────────────────
# History Tab Logic
# ──────────────────────────────────────────────

def load_history_ui(risk_filter: str) -> Tuple[str, str, Optional[str]]:
    try:
        db = Database()
        stats = db.get_stats()
    except Exception:
        return (
            "<div class='minimal-card' style='color:#EF4444;'>Database unavailable.</div>",
            "",
            None,
        )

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
        rows = [f"<div style='color:#A1A1AA; font-size:0.85rem; margin-bottom:10px;'>Showing {len(items)} of {total} record(s)</div>"]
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

    export_path = _write_export_file("cyber_trident_history.json", db.export_to_json())
    return stats_html, list_html, export_path


def clear_history_ui(risk_filter: str):
    db = Database()
    count = db.clear_all_analyses()
    stats_html, list_html, export_path = load_history_ui(risk_filter)
    msg = f"<div style='color:#10B981; font-size:0.85rem; margin-bottom:8px;'>Cleared {count} analysis record(s).</div>"
    return stats_html, msg + list_html, export_path


# ──────────────────────────────────────────────
# Gradio App Construction
# ──────────────────────────────────────────────

def build_app() -> gr.Blocks:
    blocks_kwargs = {"title": f"{APP_NAME} - {APP_TAGLINE}"}
    blocks_params = inspect.signature(gr.Blocks.__init__).parameters
    if "theme" in blocks_params:
        blocks_kwargs["theme"] = MINIMAL_BLACK_THEME
    if "css" in blocks_params:
        blocks_kwargs["css"] = CUSTOM_CSS

    with gr.Blocks(**blocks_kwargs) as demo:
        if "theme" not in blocks_params:
            demo._deprecated_theme = MINIMAL_BLACK_THEME
        if "css" not in blocks_params:
            demo._deprecated_css = CUSTOM_CSS
        gr.HTML(f"""
        <div class="app-header">
            <div>
                <h1 class="app-title">{html.escape(APP_NAME)}</h1>
                <div class="app-subtitle">{html.escape(APP_TAGLINE)} | Multimodal Audio &amp; Image AI Forensics</div>
            </div>
            <div class="app-meta">v{html.escape(APP_VERSION)} | Local Inference</div>
        </div>
        """)

        with gr.Tabs():
            # ── TAB 1: Overview ──
            with gr.Tab("Overview"):
                dash_stats_html = gr.HTML(value=render_dashboard_stats())
                refresh_dash_btn = gr.Button("Refresh Statistics", size="sm")
                refresh_dash_btn.click(fn=render_dashboard_stats, outputs=[dash_stats_html])

                gr.HTML(DASHBOARD_OVERVIEW_HTML)

                with gr.Accordion("Detection Engines & Research Basis", open=False):
                    gr.Markdown(DETECTION_METHODS_MD)

            # ── TAB 2: Analyze Audio ──
            with gr.Tab("Analyze Audio"):
                with gr.Row():
                    with gr.Column(scale=2):
                        audio_input = gr.Audio(
                            label="Upload Audio File",
                            type="filepath",
                            sources=["upload", "microphone"],
                        )
                        audio_viz_html = gr.HTML()
                    with gr.Column(scale=1):
                        audio_info_html = gr.HTML(value=preview_uploaded_audio(None)[0])

                with gr.Row():
                    preview_spec_plot = gr.Plot(label="Mel Spectrogram")
                    preview_wave_plot = gr.Plot(label="Waveform")

                audio_input.change(
                    fn=preview_uploaded_audio,
                    inputs=[audio_input],
                    outputs=[audio_info_html, audio_viz_html, preview_spec_plot, preview_wave_plot],
                )

                gr.HTML("<hr class='section-divider'>")

                with gr.Row():
                    with gr.Column():
                        chk_detection = gr.Checkbox(label="Deepfake Detection", value=True)
                        chk_biometric = gr.Checkbox(label="Biometric Dual-Layer Check", value=True)
                    with gr.Column():
                        initial_profiles = _list_speaker_profiles()
                        profile_dropdown = gr.Dropdown(
                            label="Target Speaker Profile (for Dual-Layer Check)",
                            choices=initial_profiles,
                            value=initial_profiles[0] if initial_profiles else None,
                        )
                        refresh_audio_profiles_btn = gr.Button("Refresh Profiles", size="sm")
                    with gr.Column():
                        chk_speaker = gr.Checkbox(label="Speaker Identification", value=True)
                        chk_transcribe = gr.Checkbox(label="Transcription & Security Audit", value=True)
                    with gr.Column():
                        audio_audit_backend = gr.Radio(
                            label="Security Audit Backend",
                            choices=AUDIT_BACKEND_CHOICES,
                            value=_default_audit_backend(),
                        )
                        gr.Markdown(_audit_backend_status_md())

                refresh_audio_profiles_btn.click(
                    fn=lambda: gr.update(
                        choices=_list_speaker_profiles(),
                        value=_list_speaker_profiles()[0] if _list_speaker_profiles() else None,
                    ),
                    outputs=[profile_dropdown],
                )

                analyze_audio_btn = gr.Button("Run Analysis", variant="primary")

                gr.HTML("<hr class='section-divider'>")

                audio_detection_cards = gr.HTML()
                engine_analytics_box = gr.Markdown()

                with gr.Row():
                    radar_plot = gr.Plot(label="Feature Anomaly Radar")
                    breakdown_plot = gr.Plot(label="Feature Anomaly Breakdown")

                with gr.Accordion("Detailed Acoustic Visualizations", open=False):
                    with gr.Row():
                        detail_spec_plot = gr.Plot(label="Mel Spectrogram")
                        detail_mfcc_plot = gr.Plot(label="MFCC Heatmap")

                biometric_result_html = gr.HTML()

                with gr.Accordion("Per-Feature Evidence", open=False):
                    per_feature_html = gr.HTML()

                with gr.Row():
                    speaker_id_html = gr.HTML()
                    speaker_scores_plot = gr.Plot(label="Speaker Similarity Scores")

                transcript_result_html = gr.HTML()
                with gr.Accordion("Timestamped Segments", open=False):
                    transcript_segments_html = gr.HTML()

                security_eval_html = gr.HTML()
                with gr.Accordion("Raw Security Audit Output", open=False):
                    raw_llm_box = gr.Code(label="Raw JSON Output", language="json")

                with gr.Row():
                    dl_txt_file = gr.File(label="Transcript (.txt)")
                    dl_srt_file = gr.File(label="Subtitles (.srt)")
                    dl_sec_file = gr.File(label="Security Report (.md)")
                    dl_json_file = gr.File(label="Full Report (.json)")

                analyze_audio_btn.click(
                    fn=run_audio_analysis,
                    inputs=[
                        audio_input,
                        chk_detection,
                        chk_biometric,
                        profile_dropdown,
                        chk_speaker,
                        chk_transcribe,
                        audio_audit_backend,
                    ],
                    outputs=[
                        audio_detection_cards,
                        engine_analytics_box,
                        radar_plot,
                        breakdown_plot,
                        detail_spec_plot,
                        detail_mfcc_plot,
                        biometric_result_html,
                        per_feature_html,
                        speaker_id_html,
                        speaker_scores_plot,
                        transcript_result_html,
                        transcript_segments_html,
                        security_eval_html,
                        raw_llm_box,
                        dl_txt_file,
                        dl_srt_file,
                        dl_sec_file,
                        dl_json_file,
                    ],
                )

            # ── TAB 3: Analyze Image ──
            with gr.Tab("Analyze Image"):
                with gr.Row():
                    with gr.Column(scale=1):
                        image_input = gr.Image(
                            label="Upload Image File (JPG, PNG, WebP)",
                            type="filepath",
                        )
                        analyze_image_btn = gr.Button("Run Image Analysis", variant="primary")
                    with gr.Column(scale=1):
                        image_results_html = gr.HTML(
                            value="""
                            <div class="minimal-card" style="text-align: center; padding: 48px 24px;">
                                <div style="font-size: 1.1rem; font-weight: 600; color: #FAFAFA;">Upload an Image File to Begin</div>
                                <div style="color: #A1A1AA; font-size: 0.9rem; margin-top: 8px;">
                                    Vision classifiers and provenance metadata scanners will analyze the image for AI generation.
                                </div>
                            </div>
                            """
                        )

                with gr.Accordion("Detector Analytics & Extracted Metadata", open=False):
                    image_analytics_md = gr.Markdown()

                analyze_image_btn.click(
                    fn=run_image_analysis,
                    inputs=[image_input],
                    outputs=[image_results_html, image_analytics_md],
                )

            # ── TAB 4: Speaker Profiles ──
            with gr.Tab("Speaker Profiles"):
                with gr.Tabs():
                    with gr.Tab("Enroll Speaker"):
                        gr.Markdown("Upload one or more audio samples of a known speaker to build a 12-feature biometric voice profile.")
                        with gr.Row():
                            enroll_name = gr.Textbox(label="Speaker Name", placeholder="e.g., Alice")
                            enroll_files = gr.File(
                                label="Upload Voice Samples",
                                file_count="multiple",
                                file_types=[f".{ext}" for ext in SUPPORTED_FORMATS],
                            )
                        enroll_btn = gr.Button("Enroll Speaker", variant="primary")
                        enroll_status_html = gr.HTML()

                    with gr.Tab("Manage Profiles"):
                        manage_refresh_btn = gr.Button("Refresh Profiles", size="sm")
                        profiles_list_html = gr.HTML()
                        with gr.Row():
                            delete_profile_dd = gr.Dropdown(label="Select Profile to Delete", choices=initial_profiles)
                            delete_profile_btn = gr.Button("Delete Selected Profile", variant="stop")
                        delete_status_html = gr.HTML()

                    with gr.Tab("Test Match (Dual Verification)"):
                        gr.Markdown("Evaluate test audio against all enrolled speaker profiles using weighted ensemble scoring and majority consensus.")
                        with gr.Row():
                            test_match_audio = gr.Audio(label="Upload Test Audio", type="filepath")
                            test_threshold = gr.Slider(
                                label="Verification Threshold",
                                minimum=0.50,
                                maximum=0.90,
                                value=0.65,
                                step=0.01,
                            )
                        test_match_btn = gr.Button("Run Dual Verification", variant="primary")
                        with gr.Row():
                            test_verdict_html = gr.HTML()
                            test_breakdown_html = gr.HTML()

                        test_match_btn.click(
                            fn=test_speaker_match,
                            inputs=[test_match_audio, test_threshold],
                            outputs=[test_verdict_html, test_breakdown_html],
                        )

                enroll_btn.click(
                    fn=enroll_speaker_profile,
                    inputs=[enroll_name, enroll_files],
                    outputs=[enroll_status_html],
                ).then(
                    fn=list_profiles_ui,
                    outputs=[profiles_list_html, delete_profile_dd, profile_dropdown],
                )

                manage_refresh_btn.click(
                    fn=list_profiles_ui,
                    outputs=[profiles_list_html, delete_profile_dd, profile_dropdown],
                )

                delete_profile_btn.click(
                    fn=delete_speaker_profile,
                    inputs=[delete_profile_dd],
                    outputs=[delete_status_html, profiles_list_html, delete_profile_dd, profile_dropdown],
                )

                demo.load(
                    fn=list_profiles_ui,
                    outputs=[profiles_list_html, delete_profile_dd, profile_dropdown],
                )

            # ── TAB 5: Transcription ──
            with gr.Tab("Transcription"):
                with gr.Row():
                    tr_language = gr.Dropdown(
                        label="Language",
                        choices=["Auto-detect", "en", "es", "fr", "de", "it", "pt", "ru", "zh", "ja", "ko", "ar", "hi"],
                        value="Auto-detect",
                    )
                    tr_model_size = gr.Dropdown(
                        label="Transcription Quality Tier",
                        choices=["tiny", "base", "small", "medium", "large"],
                        value="base",
                    )
                    tr_audit_backend = gr.Radio(
                        label="Security Audit Backend",
                        choices=AUDIT_BACKEND_CHOICES,
                        value=_default_audit_backend(),
                    )
                gr.Markdown(_audit_backend_status_md())
                tr_audio_input = gr.Audio(label="Upload Audio File", type="filepath")
                tr_btn = gr.Button("Transcribe & Audit", variant="primary")

                tr_metrics_html = gr.HTML()
                tr_full_html = gr.HTML()
                with gr.Accordion("Timestamped Segments", open=False):
                    tr_segments_html = gr.HTML()
                tr_security_html = gr.HTML()
                with gr.Accordion("Raw Security Audit Output", open=False):
                    tr_raw_llm = gr.Code(label="Raw JSON Output", language="json")
                with gr.Row():
                    tr_dl_txt = gr.File(label="Plain Text (.txt)")
                    tr_dl_srt = gr.File(label="Subtitles (.srt)")
                    tr_dl_raw = gr.File(label="Raw Text (.txt)")
                    tr_dl_sec = gr.File(label="Security Report (.md)")

                tr_btn.click(
                    fn=run_standalone_transcription,
                    inputs=[tr_audio_input, tr_language, tr_model_size, tr_audit_backend],
                    outputs=[
                        tr_metrics_html,
                        tr_full_html,
                        tr_segments_html,
                        tr_security_html,
                        tr_raw_llm,
                        tr_dl_txt,
                        tr_dl_srt,
                        tr_dl_raw,
                        tr_dl_sec,
                    ],
                )

            # ── TAB 6: Chat Analysis ──
            with gr.Tab("Chat Analysis"):
                gr.Markdown("Upload chat screenshots (PNG, JPG, JPEG). Automated OCR extracts text and local or Hack Club AI analysis evaluates both text and visual layout for social engineering, phishing, or data leaks.")
                chat_audit_backend = gr.Radio(
                    label="Security Audit Backend",
                    choices=AUDIT_BACKEND_CHOICES,
                    value=_default_audit_backend(),
                )
                gr.Markdown(_audit_backend_status_md())
                chat_files_input = gr.File(
                    label="Upload Chat Screenshots",
                    file_count="multiple",
                    file_types=[".png", ".jpg", ".jpeg"],
                )
                chat_scan_btn = gr.Button("Run OCR & Security Scan", variant="primary")
                chat_results_html = gr.HTML()
                with gr.Accordion("Extracted OCR Text", open=False):
                    chat_ocr_box = gr.Textbox(label="OCR Text", lines=10)
                with gr.Accordion("Raw Security Audit Output", open=False):
                    chat_raw_box = gr.Textbox(label="Raw Response", lines=10)
                chat_reports_files = gr.File(label="Download Security Reports (.md)")

                chat_scan_btn.click(
                    fn=run_chat_analysis,
                    inputs=[chat_files_input, chat_audit_backend],
                    outputs=[chat_results_html, chat_ocr_box, chat_raw_box, chat_reports_files],
                )

            # ── TAB 7: History ──
            with gr.Tab("History"):
                with gr.Row():
                    hist_filter = gr.Dropdown(
                        label="Filter by Risk Level",
                        choices=["All", "AUTHENTIC", "SUSPICIOUS", "LIKELY_FAKE", "CONFIRMED_FAKE"],
                        value="All",
                    )
                    hist_refresh_btn = gr.Button("Refresh History")
                    hist_clear_btn = gr.Button("Clear All History", variant="stop")

                hist_stats_html = gr.HTML()
                hist_list_html = gr.HTML()
                hist_export_file = gr.File(label="Export All History (JSON)")

                hist_refresh_btn.click(
                    fn=load_history_ui,
                    inputs=[hist_filter],
                    outputs=[hist_stats_html, hist_list_html, hist_export_file],
                )
                hist_filter.change(
                    fn=load_history_ui,
                    inputs=[hist_filter],
                    outputs=[hist_stats_html, hist_list_html, hist_export_file],
                )
                hist_clear_btn.click(
                    fn=clear_history_ui,
                    inputs=[hist_filter],
                    outputs=[hist_stats_html, hist_list_html, hist_export_file],
                )
                demo.load(
                    fn=load_history_ui,
                    inputs=[hist_filter],
                    outputs=[hist_stats_html, hist_list_html, hist_export_file],
                )

        gr.HTML(f"""
        <div style="text-align: center; color: #52525B; font-size: 0.8rem; padding: 28px 0 12px 0; border-top: 1px solid #18181B; margin-top: 28px;">
            {html.escape(APP_NAME)} v{html.escape(APP_VERSION)} | Local Processing | No Data Leaves Your Machine
        </div>
        """)

    return demo


app = build_app()


if __name__ == "__main__":
    launch_kwargs = {}
    launch_params = inspect.signature(app.launch).parameters
    if "theme" in launch_params:
        launch_kwargs["theme"] = MINIMAL_BLACK_THEME
    if "css" in launch_params:
        launch_kwargs["css"] = CUSTOM_CSS
    app.launch(**launch_kwargs)
