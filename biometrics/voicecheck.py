#!/usr/bin/env python3
"""
voicecheck — Multi-model deepfake / AI-generated audio detector
═══════════════════════════════════════════════════════════════
Based on the Person-of-Interest speaker-verification methodology from:
  Pianese et al. "Deepfake audio detection by speaker verification" arXiv:2209.14098
  and ACM DDAM 2025 (10.1145/3745812.3745895)

12 independent detectors are fused into a single verdict:

  MODEL 1  · GE2E-CB      — Resemblyzer GE2E embedding, Centroid-Based
  MODEL 2  · GE2E-MS      — Resemblyzer GE2E embedding, Maximum-Similarity
  MODEL 3  · MFCC-δδ      — MFCC + delta + delta-delta stats profile
  MODEL 4  · LogFBank      — Log Mel filter-bank energy profile
  MODEL 5  · SSC           — Spectral Sub-band Centroid profile
  MODEL 6  · F0/Pitch      — Pitch naturalness via WORLD HARVEST vocoder
  MODEL 7  · Formant       — Formant trajectory via Praat (parselmouth)
  MODEL 8  · CQT-Cepstral  — Constant-Q cepstral coefficients (CQCC)
  MODEL 9  · Spectral      — Spectral flux, rolloff, centroid, bandwidth
  MODEL 10 · Phase         — Phase discontinuity (STFT phase coherence)
  MODEL 11 · HNR           — Harmonics-to-noise ratio & jitter/shimmer
  MODEL 12 · LPC-Residual  — Linear Predictive Coding residual energy

Usage
─────
  python voicecheck.py enrol  <profile> <audio1> [audio2 …]
  python voicecheck.py check  <profile> <test_audio> [--threshold 0.65]
  python voicecheck.py list
  python voicecheck.py delete <profile>
"""

import argparse, json, os, sys, warnings, time
from pathlib import Path

import numpy as np
import librosa
import soundfile as sf
from scipy import signal, stats
from scipy.spatial.distance import cosine as cosine_dist

warnings.filterwarnings("ignore")

# ── paths ──────────────────────────────────────────────────────────────────
try:
    from config import SPEAKER_PROFILES_DIR as PROFILES_DIR
except ImportError:
    PROFILES_DIR = Path(__file__).resolve().parent.parent / "data" / "speaker_profiles"
PROFILES_DIR.mkdir(parents=True, exist_ok=True)
SR = 16000          # internal sample-rate

# ══════════════════════════════════════════════════════════════════════════
#  UTILITIES
# ══════════════════════════════════════════════════════════════════════════

def load_wav(path: str) -> np.ndarray:
    p = Path(path)
    if not p.exists():
        sys.exit(f"Error: File not found: {path}")
    try:
        wav, sr_ = librosa.load(str(p), sr=SR, mono=True)
    except Exception as e:
        sys.exit(f"Error: Could not read '{path}': {e}")
    if len(wav) < SR * 0.5:
        sys.exit(f"Error: Audio too short (< 0.5 s): {path}")
    return wav.astype(np.float32)


def cosine_sim(a, b):
    a, b = np.array(a, dtype=np.float64), np.array(b, dtype=np.float64)
    n = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.dot(a, b) / n) if n > 1e-9 else 0.0


def profile_path(name: str) -> Path:
    return PROFILES_DIR / f"{name}.json"


def load_profile(name: str) -> dict:
    p = profile_path(name)
    if not p.exists():
        sys.exit(f"Error: Profile '{name}' not found. Enrol first.")
    with open(p) as f:
        d = json.load(f)
    # restore numpy arrays
    for k in list(d["features"].keys()):
        feat = d["features"][k]
        feat["centroid"] = np.array(feat["centroid"])
        feat["samples"]  = [np.array(s) for s in feat["samples"]]
    return d


def save_profile(name: str, feature_bank: dict, files: list):
    out = {"name": name, "files": files, "features": {}}
    for k, v in feature_bank.items():
        out["features"][k] = {
            "centroid": v["centroid"].tolist(),
            "samples":  [s.tolist() for s in v["samples"]],
        }
    with open(profile_path(name), "w") as f:
        json.dump(out, f)


# ══════════════════════════════════════════════════════════════════════════
#  FEATURE EXTRACTORS  (one per model)
# ══════════════════════════════════════════════════════════════════════════

# ── MODEL 1 & 2 : GE2E speaker embeddings (resemblyzer) ──────────────────
_ge2e_encoder = None

def _get_ge2e():
    global _ge2e_encoder
    if _ge2e_encoder is None:
        from resemblyzer import VoiceEncoder, preprocess_wav
        _ge2e_encoder = (VoiceEncoder(), preprocess_wav)
    return _ge2e_encoder

def feat_ge2e(wav: np.ndarray) -> np.ndarray:
    encoder, preprocess_wav = _get_ge2e()
    pwav = preprocess_wav(wav, source_sr=SR)
    emb  = encoder.embed_utterance(pwav)
    emb  = emb / (np.linalg.norm(emb) + 1e-9)
    return emb


# ── MODEL 3 : MFCC + delta + delta-delta statistics ───────────────────────
def feat_mfcc(wav: np.ndarray) -> np.ndarray:
    from python_speech_features import mfcc, delta
    m  = mfcc(wav, SR, numcep=20, nfilt=40, nfft=512)
    d1 = delta(m, 2)
    d2 = delta(d1, 2)
    all_feats = np.hstack([m, d1, d2])          # (T, 60)
    # summarise with mean + std + skewness per coefficient
    feat = np.concatenate([
        all_feats.mean(0),
        all_feats.std(0),
        stats.skew(all_feats, axis=0),
    ])
    return feat.astype(np.float32)


# ── MODEL 4 : Log Mel filter-bank energies ────────────────────────────────
def feat_logfbank(wav: np.ndarray) -> np.ndarray:
    from python_speech_features import logfbank
    fb   = logfbank(wav, SR, nfilt=40, nfft=512)   # (T, 40)
    feat = np.concatenate([fb.mean(0), fb.std(0)])
    return feat.astype(np.float32)


# ── MODEL 5 : Spectral Sub-band Centroids (SSC) ───────────────────────────
def feat_ssc(wav: np.ndarray) -> np.ndarray:
    from python_speech_features import ssc
    s    = ssc(wav, SR, nfilt=26, nfft=512)          # (T, 26)
    feat = np.concatenate([s.mean(0), s.std(0)])
    return feat.astype(np.float32)


# ── MODEL 6 : F0 / Pitch naturalness (WORLD HARVEST vocoder) ──────────────
def feat_f0(wav: np.ndarray) -> np.ndarray:
    import pyworld as pw
    wav64 = wav.astype(np.float64)
    f0, t = pw.harvest(wav64, SR, frame_period=10.0)
    # Keep only voiced frames
    voiced = f0[f0 > 0]
    if len(voiced) < 5:
        return np.zeros(8, dtype=np.float32)
    log_f0   = np.log(voiced + 1e-6)
    feat = np.array([
        log_f0.mean(),
        log_f0.std(),
        stats.skew(log_f0),
        stats.kurtosis(log_f0),
        # F0 continuity: % voiced frames
        len(voiced) / max(len(f0), 1),
        # micro-prosody: mean absolute successive diff
        np.abs(np.diff(log_f0)).mean(),
        np.abs(np.diff(log_f0)).std(),
        np.percentile(log_f0, 75) - np.percentile(log_f0, 25),  # IQR
    ], dtype=np.float32)
    return feat


# ── MODEL 7 : Formant trajectories (Praat via parselmouth) ────────────────
def feat_formant(wav: np.ndarray) -> np.ndarray:
    import parselmouth
    from parselmouth.praat import call
    snd  = parselmouth.Sound(wav, sampling_frequency=SR)
    frm  = call(snd, "To Formant (burg)", 0, 5, 5500, 0.025, 50)
    n    = call(frm, "Get number of frames")
    F1, F2, F3 = [], [], []
    for i in range(1, n + 1):
        t_ = call(frm, "Get time from frame number", i)
        for lst, k in [(F1,1),(F2,2),(F3,3)]:
            v = call(frm, "Get value at time", k, t_, "Hertz", "Linear")
            if v == v:  # not NaN
                lst.append(v)
    def stats_vec(arr):
        if len(arr) < 2:
            return np.zeros(4, dtype=np.float32)
        a = np.array(arr, dtype=np.float32)
        return np.array([a.mean(), a.std(),
                         float(stats.skew(a)), np.abs(np.diff(a)).mean()])
    return np.concatenate([stats_vec(F1), stats_vec(F2), stats_vec(F3)])


# ── MODEL 8 : Constant-Q Cepstral Coefficients (CQCC) ────────────────────
def feat_cqcc(wav: np.ndarray) -> np.ndarray:
    C   = librosa.cqt(wav, sr=SR, n_bins=84, bins_per_octave=12)
    mag = np.abs(C)
    log_mag = np.log(mag + 1e-9)
    # DCT along frequency axis → cepstrum
    cep = np.real(np.fft.rfft(log_mag, axis=0))[:20, :]   # first 20 quefrencies
    feat = np.concatenate([cep.mean(1), cep.std(1)])
    return feat.astype(np.float32)


# ── MODEL 9 : Spectral statistics (librosa) ───────────────────────────────
def feat_spectral(wav: np.ndarray) -> np.ndarray:
    S    = np.abs(librosa.stft(wav, n_fft=512, hop_length=128))
    feat = np.concatenate([
        librosa.feature.spectral_centroid(S=S, sr=SR)[0],          # centroid / frame
        librosa.feature.spectral_bandwidth(S=S, sr=SR)[0],
        librosa.feature.spectral_rolloff(S=S, sr=SR)[0],
        librosa.feature.spectral_flatness(S=S)[0],
    ])
    # summarise
    summary = np.concatenate([feat.reshape(4,-1).mean(1),
                               feat.reshape(4,-1).std(1),
                               stats.skew(feat.reshape(4,-1), axis=1)])
    return summary.astype(np.float32)


# ── MODEL 10 : Phase coherence / discontinuity ────────────────────────────
def feat_phase(wav: np.ndarray) -> np.ndarray:
    _, _, Z = signal.stft(wav, fs=SR, nperseg=512, noverlap=448)
    phase   = np.angle(Z)                           # (F, T)
    # group delay: diff over time
    gd      = np.diff(phase, axis=1)
    # wrap to [-π, π]
    gd      = (gd + np.pi) % (2 * np.pi) - np.pi
    feat = np.array([
        gd.mean(),
        gd.std(),
        np.abs(gd).mean(),                          # mean absolute group delay
        stats.skew(gd.ravel()),
        stats.kurtosis(gd.ravel()),
        # inter-frame phase coherence (mean cosine similarity of adjacent frames)
        float(np.mean(np.cos(gd))),
        # variance across frequencies (synthetic audio tends to be smoother)
        float(np.var(gd.mean(1))),
        float(np.var(gd.std(1))),
    ], dtype=np.float32)
    return feat


# ── MODEL 11 : Harmonics-to-Noise Ratio, jitter, shimmer (Praat) ─────────
def feat_hnr(wav: np.ndarray) -> np.ndarray:
    import parselmouth
    from parselmouth.praat import call
    snd   = parselmouth.Sound(wav, sampling_frequency=SR)
    # HNR
    harm  = call(snd, "To Harmonicity (cc)", 0.01, 75, 0.1, 1.0)
    hnr_v = call(harm, "Get mean", 0, 0)
    # Point process for jitter/shimmer
    pp    = call(snd, "To PointProcess (periodic, cc)", 75, 600)
    jitter_local = call(pp, "Get jitter (local)", 0, 0, 0.0001, 0.02, 1.3)
    jitter_rap   = call(pp, "Get jitter (rap)",   0, 0, 0.0001, 0.02, 1.3)
    shimmer_l    = call([snd,pp], "Get shimmer (local)",    0,0,0.0001,0.02,1.3,1.6)
    shimmer_apq3 = call([snd,pp], "Get shimmer (apq3)",     0,0,0.0001,0.02,1.3,1.6)
    def safe(v):
        return float(v) if v == v and v is not None else 0.0
    return np.array([
        safe(hnr_v),
        safe(jitter_local),
        safe(jitter_rap),
        safe(shimmer_l),
        safe(shimmer_apq3),
    ], dtype=np.float32)


# ── MODEL 12 : LPC residual energy ratio ─────────────────────────────────
def feat_lpc(wav: np.ndarray) -> np.ndarray:
    order = 16
    # Frame the signal
    frames = librosa.util.frame(wav, frame_length=512, hop_length=128).T
    residuals = []
    for frame in frames:
        frame = frame * np.hanning(len(frame))
        try:
            a = librosa.lpc(frame, order=order)
            pred = np.convolve(frame, -a[1:], mode='full')[:len(frame)]
            res  = frame - pred
            residuals.append(np.var(res) / (np.var(frame) + 1e-9))
        except Exception:
            pass
    if not residuals:
        return np.zeros(5, dtype=np.float32)
    r = np.array(residuals, dtype=np.float32)
    return np.array([r.mean(), r.std(), float(stats.skew(r)),
                     float(stats.kurtosis(r)), np.percentile(r, 90)],
                    dtype=np.float32)


# ══════════════════════════════════════════════════════════════════════════
#  REGISTRY  — all 12 models
# ══════════════════════════════════════════════════════════════════════════
MODELS = {
    "GE2E-CB":     {"fn": feat_ge2e,     "desc": "GE2E Resemblyzer embedding (Centroid-Based)"},
    "GE2E-MS":     {"fn": feat_ge2e,     "desc": "GE2E Resemblyzer embedding (Max-Similarity)"},
    "MFCC-δδ":     {"fn": feat_mfcc,     "desc": "MFCC + Δ + ΔΔ statistics (60-dim)"},
    "LogFBank":    {"fn": feat_logfbank, "desc": "Log Mel filter-bank energies (40-dim)"},
    "SSC":         {"fn": feat_ssc,      "desc": "Spectral Sub-band Centroids (26-dim)"},
    "F0/Pitch":    {"fn": feat_f0,       "desc": "Pitch naturalness via WORLD HARVEST vocoder"},
    "Formant":     {"fn": feat_formant,  "desc": "Formant trajectory via Praat (F1/F2/F3)"},
    "CQT-Cepstral":{"fn": feat_cqcc,    "desc": "Constant-Q Cepstral Coefficients (CQCC)"},
    "Spectral":    {"fn": feat_spectral, "desc": "Spectral centroid / bandwidth / rolloff / flatness"},
    "Phase":       {"fn": feat_phase,    "desc": "STFT phase coherence & group delay"},
    "HNR":         {"fn": feat_hnr,      "desc": "HNR, jitter & shimmer (Praat)"},
    "LPC-Residual":{"fn": feat_lpc,      "desc": "LPC residual energy ratio"},
}

# models whose strategy is Maximum-Similarity (not centroid)
MS_MODELS = {"GE2E-MS"}


# ══════════════════════════════════════════════════════════════════════════
#  SCORING
# ══════════════════════════════════════════════════════════════════════════

def extract_all(wav: np.ndarray, spinner=True) -> dict:
    """Extract features for all models from a single waveform."""
    results = {}
    for name, info in MODELS.items():
        if spinner:
            print(f"    [{name:12s}] … ", end="", flush=True)
        try:
            feat = info["fn"](wav)
            results[name] = np.array(feat, dtype=np.float32)
            if spinner:
                print("OK")
        except Exception as ex:
            results[name] = None
            if spinner:
                print(f"skipped ({ex})")
    return results


def compute_score(model_name: str, test_feat: np.ndarray,
                  ref: dict) -> float | None:
    """Return similarity score in [0,1] between test and reference profile."""
    if test_feat is None:
        return None
    centroid = np.array(ref["centroid"])
    samples  = [np.array(s) for s in ref["samples"]]
    
    if model_name.startswith("GE2E"):
        if model_name in MS_MODELS:
            # Maximum-Similarity strategy for embeddings
            sims = [cosine_sim(test_feat, s) for s in samples]
            raw  = max(sims) if sims else 0.0
        else:
            # Centroid-Based strategy for embeddings
            raw = cosine_sim(test_feat, centroid)
        # map cosine [-1,1] → [0,1]
        return float((raw + 1.0) / 2.0)
    else:
        # Non-embedding statistical models (MFCC, F0, etc.)
        # Cosine similarity is invalid here. Use exponential relative Euclidean distance.
        dists = [np.linalg.norm(test_feat - s) / (np.linalg.norm(s) + 1e-9) for s in samples]
        min_dist = min(dists) if dists else 1.0
        
        # Empirical mapping: distance of 0 -> score 1.0. Distance of 0.28 (28% variance) -> score 0.65
        score = np.exp(-1.5 * min_dist)
        return float(score)


# ══════════════════════════════════════════════════════════════════════════
#  DISPLAY
# ══════════════════════════════════════════════════════════════════════════

def bar(score: float, width: int = 30) -> str:
    filled = int(round(score * width))
    return "█" * filled + "░" * (width - filled)


def color(score: float, threshold: float) -> str:
    """ANSI colour escape."""
    if score >= threshold + 0.05:   return "\033[92m"   # green
    if score >= threshold - 0.05:   return "\033[93m"   # yellow
    return "\033[91m"                                    # red

RESET = "\033[0m"
BOLD  = "\033[1m"
DIM   = "\033[2m"


def print_results(profile_name: str, test_audio: str,
                  scores: dict, threshold: float):

    print()
    print(f"{BOLD}╔══════════════════════════════════════════════════════════════════╗{RESET}")
    print(f"{BOLD}║         VOICECHECK — Multi-Model Analysis Report                ║{RESET}")
    print(f"{BOLD}╚══════════════════════════════════════════════════════════════════╝{RESET}")
    print(f"  Profile   : {profile_name}")
    print(f"  Test file : {test_audio}")
    print(f"  Threshold : {threshold:.2f}")
    print()

    # per-model table
    print(f"{'Model':<15} {'Score':>6}  {'Bar (0 ──────────────────────── 1)':35}  Verdict")
    print("─" * 78)

    valid_scores = []
    verdicts     = []
    for name, score in scores.items():
        desc = MODELS[name]["desc"]
        if score is None:
            print(f"  {name:<13} {'N/A':>6}  {'(extraction failed)':35}  —")
            continue
        clr    = color(score, threshold)
        filled = bar(score, 35)
        v      = "GENUINE" if score >= threshold else "FAKE"
        print(f"  {name:<13} {clr}{score:6.4f}{RESET}  {clr}{filled}{RESET}  {v}")
        valid_scores.append(score)
        verdicts.append(score >= threshold)

    # ensemble
    print("─" * 78)
    if not valid_scores:
        print("  No valid scores — cannot determine verdict.")
        return

    ensemble_mean   = float(np.mean(valid_scores))
    ensemble_median = float(np.median(valid_scores))
    genuine_votes   = sum(verdicts)
    total_votes     = len(verdicts)
    vote_pct        = genuine_votes / total_votes

    # weighted: give GE2E models 2x weight (paper shows they outperform)
    weights, w_scores = [], []
    for name, score in scores.items():
        if score is None: continue
        w = 2.0 if name.startswith("GE2E") else 1.0
        weights.append(w);  w_scores.append(score * w)
    ensemble_weighted = float(sum(w_scores) / sum(weights))

    final_score   = ensemble_weighted
    final_verdict = final_score >= threshold and vote_pct > 0.5

    clr_e = color(final_score, threshold)
    print(f"\n  {'Mean':<13} {clr_e}{ensemble_mean:6.4f}{RESET}  {clr_e}{bar(ensemble_mean, 35)}{RESET}")
    print(f"  {'Median':<13} {clr_e}{ensemble_median:6.4f}{RESET}  {clr_e}{bar(ensemble_median, 35)}{RESET}")
    print(f"  {'Weighted':<13} {clr_e}{final_score:6.4f}{RESET}  {clr_e}{bar(final_score, 35)}{RESET}  ← ensemble")

    print()
    print(f"  Vote tally : {genuine_votes}/{total_votes} models say GENUINE "
          f"({vote_pct:.0%})")

    print()
    print(f"{BOLD}╔══════════════════════════════════════════════════════════════════╗{RESET}")
    if final_verdict:
        print(f"{BOLD}║  FINAL VERDICT: GENUINE  (score {final_score:.4f} >= {threshold:.2f})               ║{RESET}")
        print(f"{BOLD}║     Voice biometrically matches profile '{profile_name}'           ║{RESET}")
    else:
        print(f"{BOLD}║  FINAL VERDICT: SUSPICIOUS / LIKELY AI-GENERATED                 ║{RESET}")
        print(f"{BOLD}║     score {final_score:.4f} < {threshold:.2f} or majority vote failed           ║{RESET}")
        print(f"{BOLD}║     This audio may be synthetic or from a different speaker.     ║{RESET}")
    print(f"{BOLD}╚══════════════════════════════════════════════════════════════════╝{RESET}")
    print()


# ══════════════════════════════════════════════════════════════════════════
#  COMMANDS
# ══════════════════════════════════════════════════════════════════════════

def cmd_enrol(args):
    print(f"\nEnrolling profile '{args.profile}' with {len(args.audio_files)} file(s) ...\n")
    # Accumulate features per model
    feature_bank = {name: [] for name in MODELS}
    files = []

    for audio_file in args.audio_files:
        print(f"  > {audio_file}")
        wav  = load_wav(audio_file)
        feats = extract_all(wav, spinner=True)
        for name, feat in feats.items():
            if feat is not None:
                feature_bank[name].append(feat)
        files.append(audio_file)
        print()

    # Build centroid per model
    centroid_bank = {}
    for name, feat_list in feature_bank.items():
        if not feat_list:
            continue
        mat = np.stack(feat_list)
        centroid = mat.mean(0)
        n = np.linalg.norm(centroid)
        if n > 1e-9:
            centroid = centroid / n
        centroid_bank[name] = {"centroid": centroid, "samples": feat_list}

    save_profile(args.profile, centroid_bank, files)
    print(f"Profile '{args.profile}' saved — "
          f"{len(files)} reference(s), {len(centroid_bank)} active model(s).")
    print(f"    Stored at: {profile_path(args.profile)}\n")


def cmd_check(args):
    print(f"\nAnalysing '{args.audio}' vs profile '{args.profile}' ...\n")
    profile   = load_profile(args.profile)
    threshold = args.threshold

    wav   = load_wav(args.audio)
    feats = extract_all(wav, spinner=True)

    scores = {}
    for name in MODELS:
        if name not in profile["features"]:
            scores[name] = None
            continue
        scores[name] = compute_score(name, feats.get(name), profile["features"][name])

    print_results(args.profile, args.audio, scores, threshold)

    valid = [s for s in scores.values() if s is not None]
    if not valid:
        return 2
    weights, w_scores = [], []
    for name, score in scores.items():
        if score is None: continue
        w = 2.0 if name.startswith("GE2E") else 1.0
        weights.append(w); w_scores.append(score * w)
    final = sum(w_scores) / sum(weights)
    genuine_votes = sum(s >= threshold for s in valid)
    return 0 if (final >= threshold and genuine_votes > len(valid)/2) else 1


def cmd_list(args):
    profiles = sorted(PROFILES_DIR.glob("*.json"))
    if not profiles:
        print("No profiles enrolled yet.")
        return
    print(f"\n{'Profile':<25}  {'Files':<6}  {'Models':<8}  Path")
    print("─" * 75)
    for p in profiles:
        with open(p) as f:
            d = json.load(f)
        n_files  = len(d.get("files", []))
        n_models = len(d.get("features", {}))
        print(f"  {d['name']:<23}  {n_files:<6}  {n_models:<8}  {p}")
    print()


def cmd_delete(args):
    p = profile_path(args.profile)
    if not p.exists():
        sys.exit(f"Error: Profile '{args.profile}' not found.")
    p.unlink()
    print(f"Profile '{args.profile}' deleted.")


# ══════════════════════════════════════════════════════════════════════════
#  CLI
# ══════════════════════════════════════════════════════════════════════════

def build_parser():
    parser = argparse.ArgumentParser(
        prog="voicecheck",
        description=(
            "Multi-model deepfake audio detector — 12 independent models fused.\n"
            "Based on Pianese et al. (arXiv:2209.14098) + ACM DDAM 2025."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Models used
───────────
  GE2E-CB / GE2E-MS   Resemblyzer GE2E speaker embeddings (centroid & max-sim)
  MFCC-δδ             MFCC + delta + delta-delta stats
  LogFBank            Log Mel filter-bank energies
  SSC                 Spectral sub-band centroids
  F0/Pitch            Pitch naturalness (WORLD HARVEST vocoder)
  Formant             Formant trajectory (Praat / parselmouth)
  CQT-Cepstral        Constant-Q cepstral coefficients
  Spectral            Spectral centroid / bandwidth / rolloff / flatness
  Phase               STFT phase coherence & group delay
  HNR                 Harmonics-to-noise ratio, jitter, shimmer
  LPC-Residual        LPC residual energy ratio

Examples
────────
  # Enrol a speaker (more samples → better profile)
  python voicecheck.py enrol alice alice_1.wav alice_2.wav alice_3.wav

  # Analyse a suspicious recording (all 12 models, default threshold=0.65)
  python voicecheck.py check alice suspect.wav

  # Stricter threshold
  python voicecheck.py check alice suspect.wav --threshold 0.72

  # List all enrolled profiles
  python voicecheck.py list

  # Delete a profile
  python voicecheck.py delete alice
        """,
    )
    sub = parser.add_subparsers(dest="command", required=True)

    enrol = sub.add_parser("enrol", help="Register genuine voice samples for a speaker")
    enrol.add_argument("profile",     help="Profile name (e.g. 'alice')")
    enrol.add_argument("audio_files", nargs="+",
                       help="Genuine audio files (.wav / .mp3 / .flac / …)")

    check = sub.add_parser("check", help="Check if audio is genuine or AI-generated")
    check.add_argument("profile", help="Speaker profile to compare against")
    check.add_argument("audio",   help="Audio file to analyse")
    check.add_argument(
        "--threshold", type=float, default=0.65,
        help="Cosine-similarity threshold (default 0.65; lower=more permissive)",
    )

    sub.add_parser("list",   help="List enrolled profiles")

    delete = sub.add_parser("delete", help="Delete a profile")
    delete.add_argument("profile")

    return parser


def main():
    parser  = build_parser()
    args    = parser.parse_args()
    dispatch = {"enrol": cmd_enrol, "check": cmd_check,
                "list": cmd_list, "delete": cmd_delete}
    sys.exit(dispatch[args.command](args) or 0)


if __name__ == "__main__":
    main()
