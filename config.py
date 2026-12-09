"""
VoxSentinel — Central Configuration
All tuneable parameters for the audio deepfake detection platform.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()


# ──────────────────────────────────────────────
# Paths
# ──────────────────────────────────────────────
BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
SPEAKER_PROFILES_DIR = DATA_DIR / "speaker_profiles"
MODELS_DIR = BASE_DIR / "models" / "weights"
DATABASE_PATH = DATA_DIR / "voxsentinel.db"

# Create directories on import
for d in [DATA_DIR, SPEAKER_PROFILES_DIR, MODELS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# ──────────────────────────────────────────────
# Audio Processing
# ──────────────────────────────────────────────
SAMPLE_RATE = 16000               # Standard for speech processing
N_MFCC = 40                       # Number of MFCC coefficients
N_FFT = 2048                      # FFT window size
HOP_LENGTH = 512                  # Hop length for STFT
N_MELS = 128                      # Number of Mel filter banks
MAX_AUDIO_DURATION = 300           # Max duration in seconds (5 min)
MIN_AUDIO_DURATION = 0.5           # Min duration in seconds
SILENCE_THRESHOLD_DB = -40         # dB threshold for silence removal
MIN_SNR_DB = 5                     # Minimum acceptable SNR

SUPPORTED_FORMATS = {
    "wav", "mp3", "flac", "ogg", "m4a", "wma", "aac", "opus",
}

# ──────────────────────────────────────────────
# Feature Extraction
# ──────────────────────────────────────────────
SEGMENT_LENGTH_SEC = 3.0           # Segment length for batch processing
MFCC_STATS_FEATURES = [            # Statistical features per MFCC coeff
    "mean", "std", "skew", "kurtosis", "median", "min", "max",
]

# ──────────────────────────────────────────────
# Deepfake Detection — Heuristic Thresholds
# (Derived from published research on real vs synthetic speech)
# ──────────────────────────────────────────────
HEURISTIC_WEIGHTS = {
    "mfcc_variance":        0.15,   # Real speech has higher MFCC variance
    "spectral_flatness":    0.10,   # Synthetic = unnaturally uniform
    "high_freq_energy":     0.15,   # TTS under-represents > 8kHz
    "temporal_consistency":  0.10,   # Pitch transition smoothness
    "silence_regularity":   0.10,   # Synthetic pauses too regular
    "harmonic_ratio":       0.10,   # Harmonic-to-noise ratio patterns
    "delta_variance":       0.10,   # MFCC delta patterns
    "spectral_bandwidth":   0.05,   # Overall spectral spread
    "cqt_variance":         0.10,   # CQT captures complex spectral structures
    "lps_high_freq":        0.05,   # LPS high-frequency artefacts
}

# Risk level thresholds (0-100 fake probability)
RISK_THRESHOLDS = {
    "AUTHENTIC":    (0, 25),
    "SUSPICIOUS":   (25, 50),
    "LIKELY_FAKE":  (50, 75),
    "CONFIRMED_FAKE": (75, 100),
}

RISK_LABELS = {
    "AUTHENTIC":       "AUTHENTIC - Likely genuine audio",
    "SUSPICIOUS":      "SUSPICIOUS - Manual review recommended",
    "LIKELY_FAKE":     "LIKELY FAKE - High probability of synthesis",
    "CONFIRMED_FAKE":  "CONFIRMED FAKE - Strong deepfake indicators",
}

RISK_COLORS = {
    "AUTHENTIC":       "#10B981",
    "SUSPICIOUS":      "#F59E0B",
    "LIKELY_FAKE":     "#F97316",
    "CONFIRMED_FAKE":  "#EF4444",
}

# ──────────────────────────────────────────────
# Speaker Recognition
# ──────────────────────────────────────────────
SPEAKER_MATCH_THRESHOLD = 0.75     # Cosine similarity threshold
SPEAKER_STRONG_MATCH = 0.85        # Strong match threshold
MIN_ENROLLMENT_SAMPLES = 1         # Minimum audio files for enrollment

# ──────────────────────────────────────────────
# Transcription (Whisper)
# ──────────────────────────────────────────────
WHISPER_MODEL_SIZE = os.getenv("WHISPER_MODEL", "base")
WHISPER_LANGUAGE = None             # None = auto-detect

# ──────────────────────────────────────────────
# Training
# ──────────────────────────────────────────────
TRAIN_BATCH_SIZE = 32
TRAIN_EPOCHS = 50
TRAIN_LR = 0.001
TRAIN_VAL_SPLIT = 0.2

# ──────────────────────────────────────────────
# Security Audit Backends & HF Spaces Secrets
# ──────────────────────────────────────────────
def is_hf_spaces() -> bool:
    """Return True when running inside a Hugging Face Spaces runtime."""
    return bool(
        os.getenv("SPACE_ID")
        or os.getenv("SPACE_HOST")
        or os.getenv("HF_SPACE_ID")
    )


def get_hf_space_secret(name: str, default: str = "") -> str:
    """
    Read a secret environment variable ONLY when running inside Hugging Face Spaces.
    Outside HF Spaces this always returns `default` so Space secrets are never exposed locally.
    """
    if not is_hf_spaces():
        return default
    return os.getenv(name, default).strip()


HACKCLUB_AI_BASE_URL = "https://ai.hackclub.com/proxy/v1"
HACKCLUB_AI_DEFAULT_MODEL = "deepseek/deepseek-v4.1-flash-1017"


# ──────────────────────────────────────────────
# UI Constants
# ──────────────────────────────────────────────
APP_NAME = "Cyber Trident"
APP_VERSION = "2.0.0-beta"
APP_TAGLINE = "AI-Powered Deepfake & Cybersecurity Analysis Platform"
APP_ICON = ""

# ──────────────────────────────────────────────
# Branding & Colors (Minimal Black Theme)
# ──────────────────────────────────────────────
COLORS = {
    "primary": "#E5E5E5",       # Off-White Accent
    "secondary": "#A3A3A3",     # Neutral Gray
    "accent": "#F59E0B",        # Amber (Warning/Status)
    "background": "#000000",    # Pure Black
    "surface": "#0A0A0A",       # Charcoal Black
    "text": "#FAFAFA",          # Crisp White
    "text_muted": "#A1A1AA",    # Zinc 400
    "success": "#10B981",       # Emerald (Status)
    "warning": "#F59E0B",       # Amber (Status)
    "danger": "#EF4444",        # Red (Status)
    "info": "#D4D4D8"           # Zinc 300
}
