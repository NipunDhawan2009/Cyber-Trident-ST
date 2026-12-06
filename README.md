---
title: Cyber Trident
sdk: streamlit
app_file: app.py
python_version: "3.12"
---

# Cyber Trident

**Multimodal AI Forensics, Biometric Voice Verification, and Zero-Trust Threat Auditing Platform**

Cyber Trident is an end-to-end defensive cybersecurity suite built to detect synthetic audio deepfakes, AI-generated images, biometric voice cloning, and social engineering attacks across voice and chat communications. Engineered with a distraction-free, minimal monochrome interface in Streamlit, it combines multi-engine signal processing, deep learning, 12-channel vocal tract biometrics, and automated security auditing into a unified investigative workspace.

---

## Why Cyber Trident

Generative AI has lowered the cost of realistic voice cloning, synthetic imagery, and targeted pretexting attacks to near zero. Single-metric detectors fail easily against modern vocoders and diffusion pipelines, and cloud-only tools violate data privacy for sensitive investigations.

Cyber Trident solves this with **defense-in-depth**:

1. **No Single Point of Failure:** Audio verification fuses statistical signal forensics, classical pattern classification, a multi-branch temporal neural network, and an audio transformer alongside a 12-channel biometric consensus engine.
2. **Explainable Forensic Evidence:** Every verdict is backed by interactive anomaly radar charts, per-dimension evidence breakdowns, Mel spectrograms, and cepstral heatmaps rather than an opaque binary label.
3. **Zero-Trust Privacy First:** Core detection, transcription, diarization, OCR, and local security auditing run on-device, with optional cloud auditing configured via Streamlit Secrets (`st.secrets`).
4. **Actionable Audit Trail:** Every analysis persists to a local SQLite forensic ledger and exports structured JSON, Markdown security reports, plain-text logs, and timestamped SRT subtitles.

---

## System Architecture

```mermaid
flowchart LR
    A["Media Input<br/>(Audio / Image / Chat Screenshot)"] --> B["Preprocessing & Quality Gate<br/>(SNR, Clipping, Silence, EXIF)"]
    B --> C1["Audio Forensics<br/>(4 Detection Engines)"]
    B --> C2["12-Channel Voice Biometrics<br/>(Enrollment & Dual Verification)"]
    B --> C3["Vision & Provenance<br/>(Dual Classifiers + Header Scan)"]
    B --> C4["ASR, Diarization & OCR<br/>(Timestamped Extraction)"]
    C1 --> D["Explainable Forensics UI<br/>(Radar, Spectrogram, Breakdown)"]
    C2 --> D
    C3 --> D
    C4 --> E["Security Threat Auditor<br/>(Local Auditor / Hack Club AI API)"]
    D --> F["SQLite Audit Ledger & Exports<br/>(JSON / MD / TXT / SRT)"]
    E --> F
```

---

## Core Capabilities

### 1. Multi-Engine Audio Deepfake Detection
Evaluates uploaded or recorded audio across four independent engines (`core/deepfake_detector.py`):
- **Engine 1 — Statistical Forensics (`models/heuristic_detector.py`):** Evaluates 13 acoustic dimensions without requiring training data, including higher-order MFCC variance, spectral flatness CV, high-frequency energy ratio above 8 kHz, inter-onset temporal consistency, pause regularity, harmonic contrast, MFCC delta dynamics, spectral bandwidth spread, CQT structural complexity, Log Power Spectrum (LPS) high-frequency depletion, spectral truncation cutoffs, pitch derivative micro-tremor smoothness, and STFT phase coherence.
- **Engine 2 — Pattern Classifier (`models/svm_detector.py`):** Calibrated classical ML classifier operating on 7-statistic MFCC summary vectors (`mean`, `std`, `skew`, `kurtosis`, `median`, `min`, `max`).
- **Engine 3 — Temporal Neural Network (`models/cnn_lstm.py`):** Multi-branch architecture processing parallel MFCC, Mel spectrogram, and Constant-Q Transform (CQT) representations through convolutional blocks fused into a bidirectional LSTM sequence head.
- **Engine 4 — Audio Transformer:** Neural audio sequence classifier providing high-confidence probability scoring.

### 2. 12-Channel Biometric Speaker Verification & Clone Defense
Implemented in `biometrics/voicecheck.py`, speakers can be enrolled from one or more genuine reference recordings into centroid-normalized profiles stored in `data/speaker_profiles/`. Verification runs **dual-layer consensus**:
- Evaluates 12 complementary biometric and acoustic channels: dual embedding similarity (centroid and max-similarity), cepstral delta-delta statistics, log filter-bank energies, spectral sub-band centroids, pitch naturalness, formant trajectories (F1–F3), constant-Q cepstral coefficients (CQCC), spectral statistics, STFT group-delay phase coherence, harmonics-to-noise ratio with jitter/shimmer, and LPC residual energy ratio.
- Requires both a weighted ensemble score above threshold and majority consensus across channels, surfacing voice-cloning attempts even when a single speaker-embedding score appears plausible.

### 3. Image Forensics & Provenance Scanning
Implemented in `core/image_detector.py`:
- Runs dual vision forensics classifiers to detect synthetic generation artifacts.
- Performs a **Metadata & Provenance Scanner** pass inspecting EXIF tags, EXIF IFD blocks, PNG text chunks, and raw binary file headers for embedded provenance manifests and watermark traces.

### 4. Diarized Transcription & Automated Security Auditing
Implemented in `core/transcriber.py`, `core/llm_analyzer.py`, `core/vision_analyzer.py`, and `core/hackclub_client.py`:
- **Audio Transcription & Diarization:** Extracts speech-to-text, aligns word timestamps to speaker turns, and cross-references speaker audio chunks against enrolled biometric profiles. Exports `.txt` and `.srt` transcripts.
- **Chat Screenshot OCR & Visual Auditing:** Extracts text from uploaded chat screenshots and evaluates both visual layout and extracted text for phishing links, authority spoofing, urgency manipulation, pretexting, and PII/credential leaks.
- **Selectable Audit Backends:** Switch seamlessly between the **Local Security Auditor** (air-gapped) and the **Hack Club AI API** (`https://ai.hackclub.com/proxy/v1`), which reads `HACKCLUB_AI_API_KEY` from Streamlit Secrets (`.streamlit/secrets.toml` or platform Secrets).

### 5. Minimal Monochrome Forensic Interface & Interactive Charts
Designed in `app.py`, `.streamlit/config.toml`, `core/visualizer.py`, and `core/html_visualizer.py`:
- **Minimal Black Theme (`#000000` / `#0A0A0A`):** High-contrast, distraction-free Streamlit interface engineered for clarity during forensic review.
- **Interactive Acoustic Diagnostics:** Real-time Web Audio API frequency and particle visualizer alongside Plotly waveforms, Mel spectrograms, MFCC heatmaps, anomaly radar charts, horizontal feature breakdowns, and speaker similarity plots.
- **Persistent Forensic History (`database/db.py`):** SQLite ledger tracking all audio, image, and chat audits with risk-level filtering, aggregate statistics, and one-click JSON export.

---

## Project Structure

```text
.
├── app.py                        # Streamlit application, minimal black theme, and UI workflows
├── config.py                     # Central configuration, thresholds, paths, and Streamlit secrets helper
├── .streamlit/
│   ├── config.toml               # Minimal black Streamlit theme configuration
│   └── secrets.toml.example      # Example Streamlit secrets template for Hack Club AI API
├── requirements.txt              # Python dependencies (pinned numpy<2.0.0 & numba compatibility)
├── biometrics/
│   ├── __init__.py
│   └── voicecheck.py             # 12-channel biometric enrollment & dual-layer verification engine
├── core/
│   ├── audio_processor.py        # Audio decoding, resampling, SNR estimation, and quality checks
│   ├── deepfake_detector.py      # 4-engine audio detection orchestrator
│   ├── feature_extractor.py      # MFCC, Mel, CQT, LPS, spectral, pitch, and phase extraction
│   ├── hackclub_client.py        # Hack Club AI API client (Streamlit Secrets-backed)
│   ├── html_visualizer.py        # Interactive Web Audio API canvas visualizer
│   ├── image_detector.py         # Dual vision classifiers and EXIF/PNG/binary provenance scanner
│   ├── llm_analyzer.py           # Transcript security threat auditor
│   ├── transcriber.py            # ASR transcription, diarization alignment, and SRT/TXT export
│   ├── vision_analyzer.py        # OCR + multimodal chat screenshot security auditor
│   └── visualizer.py             # Plotly forensic charts (radar, breakdown, spectrograms, waveforms)
├── database/
│   └── db.py                     # SQLite persistence layer for analysis history & aggregate stats
├── models/
│   ├── cnn_lstm.py               # Multi-branch CNN-BiLSTM deepfake detector
│   ├── heuristic_detector.py     # 13-dimension acoustic statistical forensic analyzer
│   ├── svm_detector.py           # Calibrated SVM / Gradient Boosting classifier
│   └── weights/                  # Pre-trained neural network weights
└── train/
    └── train_detector.py         # Training pipeline for classical ML and CNN-BiLSTM detectors
```

---

## Quick Start (Local)

1. **Create and activate the Python 3.12 virtual environment** (ensuring `numpy<2.0.0` compatibility for `numba` and `librosa`):
   ```bash
   python -m venv .venv
   # Windows
   .venv\Scripts\activate
   # Linux / macOS
   source .venv/bin/activate
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Launch the Streamlit application:**
   ```bash
   streamlit run app.py
   ```

---

## Streamlit Community Cloud Deployment & Secrets

1. **Python Version (`3.12` Recommended / `3.14` Compatible):** Streamlit Community Cloud defaults to Python 3.14 and does not read `.python-version` or `runtime.txt`. `requirements.txt` uses PEP 508 environment markers so both Python 3.12 (with `numpy<2.0.0`, `numba<0.62.0`, and `resemblyzer`) and Python 3.14 (with `numpy>=2.0.0`, `numba>=0.63.0`, `pyworld-prebuilt`, and `webrtcvad-wheels`) resolve cleanly. For full 12-channel `resemblyzer` support, select **Python 3.12** under **Advanced settings** when deploying.
2. **System Packages (`packages.txt`):** Included at the repo root (`ffmpeg`, `libsndfile1`, `build-essential`) for audio decoding and native C extensions.
3. **Secrets Configuration:**
   Cyber Trident reads the Hack Club AI API key (`https://ai.hackclub.com/proxy/v1`) from Streamlit Secrets (`st.secrets`):
   - For local runs, copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml` and set `HACKCLUB_AI_API_KEY`:
     ```toml
     HACKCLUB_AI_API_KEY = "your-hackclub-ai-api-key"
     ```
   - For Streamlit Community Cloud, add `HACKCLUB_AI_API_KEY` in **App Settings -> Secrets**.
   - `config.py` exposes `get_streamlit_secret()` which reads top-level keys (or an optional `[hackclub]` section) safely from `st.secrets`.

---

## Training Custom Audio Detectors

To train the classical pattern classifier or the multi-branch temporal neural network on your own labeled dataset (`real/` and `fake/` subdirectories):
```bash
python train/train_detector.py --dataset_dir path/to/dataset --model both
```
