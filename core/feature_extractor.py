"""
VoxSentinel — Feature Extractor
Extracts MFCC, Mel spectrogram, spectral, and statistical features from audio.
"""

import numpy as np
import librosa
from scipy import stats as scipy_stats
from typing import Dict, Tuple

from config import (
    SAMPLE_RATE, N_MFCC, N_FFT, HOP_LENGTH, N_MELS,
)


def extract_mfcc(
    waveform: np.ndarray,
    sr: int = SAMPLE_RATE,
    n_mfcc: int = N_MFCC,
    n_fft: int = N_FFT,
    hop_length: int = HOP_LENGTH,
) -> np.ndarray:
    """
    Extract MFCC features from audio.
    
    Returns:
        MFCC matrix of shape (n_mfcc, time_frames).
    """
    mfcc = librosa.feature.mfcc(
        y=waveform,
        sr=sr,
        n_mfcc=n_mfcc,
        n_fft=n_fft,
        hop_length=hop_length,
        n_mels=N_MELS,
    )
    return mfcc


def extract_mfcc_deltas(
    waveform: np.ndarray,
    sr: int = SAMPLE_RATE,
    n_mfcc: int = N_MFCC,
) -> np.ndarray:
    """
    Extract MFCC + delta + delta-delta (first and second derivatives).
    
    Returns:
        Stacked features of shape (3 * n_mfcc, time_frames).
    """
    mfcc = extract_mfcc(waveform, sr, n_mfcc)
    mfcc_delta = librosa.feature.delta(mfcc, order=1)
    mfcc_delta2 = librosa.feature.delta(mfcc, order=2)

    return np.vstack([mfcc, mfcc_delta, mfcc_delta2])


def extract_mel_spectrogram(
    waveform: np.ndarray,
    sr: int = SAMPLE_RATE,
    n_mels: int = N_MELS,
    n_fft: int = N_FFT,
    hop_length: int = HOP_LENGTH,
    to_db: bool = True,
) -> np.ndarray:
    """
    Extract Mel spectrogram.
    
    Returns:
        Mel spectrogram of shape (n_mels, time_frames), optionally in dB scale.
    """
    mel_spec = librosa.feature.melspectrogram(
        y=waveform,
        sr=sr,
        n_mels=n_mels,
        n_fft=n_fft,
        hop_length=hop_length,
    )

    if to_db:
        mel_spec = librosa.power_to_db(mel_spec, ref=np.max)

    return mel_spec


def extract_cqt(
    waveform: np.ndarray,
    sr: int = SAMPLE_RATE,
    hop_length: int = HOP_LENGTH,
) -> np.ndarray:
    """
    Extract Constant-Q Transform.
    Provides higher frequency resolution in the low-frequency range.
    """
    try:
        # Fmin defaults to C1 (~32.7 Hz). Number of bins defaults to 84 (7 octaves).
        cqt = np.abs(librosa.cqt(y=waveform, sr=sr, hop_length=hop_length))
    except Exception:
        # Fallback if waveform is too short for the required CQT filter banks
        cqt = np.zeros((84, 1))
    return cqt


def extract_lps(
    waveform: np.ndarray,
    n_fft: int = N_FFT,
    hop_length: int = HOP_LENGTH,
) -> np.ndarray:
    """
    Extract Log Power Spectrum (LPS).
    Enhances weak signals and compresses strong ones to reveal artefacts.
    """
    S = np.abs(librosa.stft(y=waveform, n_fft=n_fft, hop_length=hop_length))
    # Power spectrum is S**2, LPS takes the log
    lps = librosa.power_to_db(S**2, ref=np.max)
    return lps


def extract_spectral_features(
    waveform: np.ndarray,
    sr: int = SAMPLE_RATE,
    n_fft: int = N_FFT,
    hop_length: int = HOP_LENGTH,
) -> Dict[str, np.ndarray]:
    """
    Extract various spectral features for analysis.
    
    Returns:
        Dictionary of feature arrays (each shape (1, time_frames) or (time_frames,)).
    """
    features = {}

    # Spectral centroid — center of mass of the spectrum
    features["spectral_centroid"] = librosa.feature.spectral_centroid(
        y=waveform, sr=sr, n_fft=n_fft, hop_length=hop_length
    )[0]

    # Spectral bandwidth — width of the spectrum
    features["spectral_bandwidth"] = librosa.feature.spectral_bandwidth(
        y=waveform, sr=sr, n_fft=n_fft, hop_length=hop_length
    )[0]

    # Spectral rolloff — frequency below which 85% of energy is concentrated
    features["spectral_rolloff"] = librosa.feature.spectral_rolloff(
        y=waveform, sr=sr, n_fft=n_fft, hop_length=hop_length
    )[0]

    # Spectral flatness — how noise-like vs tonal the signal is
    features["spectral_flatness"] = librosa.feature.spectral_flatness(
        y=waveform, n_fft=n_fft, hop_length=hop_length
    )[0]

    # Spectral contrast
    features["spectral_contrast"] = librosa.feature.spectral_contrast(
        y=waveform, sr=sr, n_fft=n_fft, hop_length=hop_length
    )

    # Zero crossing rate
    features["zcr"] = librosa.feature.zero_crossing_rate(
        y=waveform, frame_length=n_fft, hop_length=hop_length
    )[0]

    # RMS energy
    features["rms"] = librosa.feature.rms(
        y=waveform, frame_length=n_fft, hop_length=hop_length
    )[0]

    # Chroma features
    features["chroma"] = librosa.feature.chroma_stft(
        y=waveform, sr=sr, n_fft=n_fft, hop_length=hop_length
    )

    return features


def extract_pitch(
    waveform: np.ndarray,
    sr: int = SAMPLE_RATE,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Extract fundamental frequency (pitch) contour.
    
    Returns:
        (f0, voiced_flag) — pitch values and voicing decisions.
    """
    f0, voiced_flag, voiced_probs = librosa.pyin(
        waveform,
        fmin=librosa.note_to_hz("C2"),   # ~65 Hz
        fmax=librosa.note_to_hz("C7"),   # ~2093 Hz
        sr=sr,
    )
    return f0, voiced_flag


def extract_statistical_features(mfcc: np.ndarray) -> np.ndarray:
    """
    Compute statistical summary of MFCC coefficients.
    Used by SVM and Gradient Boosting classifiers.
    
    For each MFCC coefficient, computes:
        mean, std, skewness, kurtosis, median, min, max
    
    Returns:
        1D feature vector of shape (n_mfcc * 7,).
    """
    stats = []
    for i in range(mfcc.shape[0]):
        coeff = mfcc[i]
        stats.extend([
            np.mean(coeff),
            np.std(coeff),
            float(scipy_stats.skew(coeff)),
            float(scipy_stats.kurtosis(coeff)),
            np.median(coeff),
            np.min(coeff),
            np.max(coeff),
        ])

    return np.array(stats, dtype=np.float32)


def extract_high_frequency_features(
    waveform: np.ndarray,
    sr: int = SAMPLE_RATE,
    cutoff_hz: int = 8000,
) -> Dict[str, float]:
    """
    Analyze high-frequency content (> cutoff_hz).
    Synthetic speech often under-represents high frequencies.
    """
    # Compute full spectrogram
    S = np.abs(librosa.stft(waveform, n_fft=N_FFT, hop_length=HOP_LENGTH))
    freqs = librosa.fft_frequencies(sr=sr, n_fft=N_FFT)

    # Find the frequency bin for cutoff
    cutoff_bin = np.argmin(np.abs(freqs - cutoff_hz))

    # Energy below and above cutoff
    low_energy = np.mean(S[:cutoff_bin] ** 2)
    high_energy = np.mean(S[cutoff_bin:] ** 2)
    total_energy = np.mean(S ** 2)

    # High frequency ratio
    hf_ratio = high_energy / (total_energy + 1e-10)

    # High frequency variance (synthetic speech is smoother)
    hf_variance = np.var(S[cutoff_bin:])
    
    # Check for Spectral Truncation (sharp cliff in energy)
    # Find max frequency where energy is at least 0.1% of max energy
    energy_spectrum = np.mean(S**2, axis=1)
    threshold = np.max(energy_spectrum) * 1e-4
    active_bins = np.where(energy_spectrum > threshold)[0]
    max_active_freq = freqs[active_bins[-1]] if len(active_bins) > 0 else 0

    return {
        "hf_energy_ratio": float(hf_ratio),
        "hf_variance": float(hf_variance),
        "hf_mean": float(np.mean(S[cutoff_bin:])),
        "lf_hf_ratio": float(low_energy / (high_energy + 1e-10)),
        "max_active_freq": float(max_active_freq),
    }

def extract_phase_features(
    waveform: np.ndarray,
    n_fft: int = N_FFT,
    hop_length: int = HOP_LENGTH,
) -> Dict[str, float]:
    """
    Extract Phase Coherence features. Deepfakes often struggle to reconstruct 
    natural phase, leading to unnatural phase continuity across frames.
    """
    D = librosa.stft(waveform, n_fft=n_fft, hop_length=hop_length)
    phase = np.angle(D)
    
    # Phase derivative across time
    phase_diff_time = np.diff(phase, axis=1)
    phase_diff_time = (phase_diff_time + np.pi) % (2 * np.pi) - np.pi
    
    return {
        "time_phase_std": float(np.std(phase_diff_time)),
        "time_phase_mean_abs": float(np.mean(np.abs(phase_diff_time))),
    }

def extract_temporal_features(
    waveform: np.ndarray,
    sr: int = SAMPLE_RATE,
) -> Dict[str, float]:
    """
    Extract temporal/rhythm features.
    Useful for detecting unnatural timing in synthetic speech.
    """
    # Onset detection
    onset_env = librosa.onset.onset_strength(y=waveform, sr=sr)
    onsets = librosa.onset.onset_detect(
        y=waveform, sr=sr, onset_envelope=onset_env, units="time"
    )

    # Inter-onset intervals
    if len(onsets) > 1:
        ioi = np.diff(onsets)
        ioi_mean = float(np.mean(ioi))
        ioi_std = float(np.std(ioi))
        ioi_cv = ioi_std / (ioi_mean + 1e-10)  # Coefficient of variation
    else:
        ioi_mean = 0.0
        ioi_std = 0.0
        ioi_cv = 0.0

    # Tempo estimation
    tempo, _ = librosa.beat.beat_track(y=waveform, sr=sr)
    if isinstance(tempo, np.ndarray):
        tempo = float(tempo[0]) if len(tempo) > 0 else 0.0
    else:
        tempo = float(tempo)

    return {
        "onset_count": len(onsets),
        "onset_rate": len(onsets) / (len(waveform) / sr) if len(waveform) > 0 else 0,
        "ioi_mean": ioi_mean,
        "ioi_std": ioi_std,
        "ioi_cv": ioi_cv,  # Low CV = suspiciously regular timing
        "tempo": tempo,
    }


def extract_all_features(
    waveform: np.ndarray,
    sr: int = SAMPLE_RATE,
) -> Dict:
    """
    Extract all features needed for deepfake detection.
    Returns a comprehensive feature dictionary.
    """
    mfcc = extract_mfcc(waveform, sr)
    mfcc_deltas = extract_mfcc_deltas(waveform, sr)
    mel_spec = extract_mel_spectrogram(waveform, sr)
    spectral = extract_spectral_features(waveform, sr)
    statistical = extract_statistical_features(mfcc)
    hf_features = extract_high_frequency_features(waveform, sr)
    temporal = extract_temporal_features(waveform, sr)
    cqt = extract_cqt(waveform, sr)
    lps = extract_lps(waveform)
    phase = extract_phase_features(waveform)

    # Pitch features
    f0, voiced = extract_pitch(waveform, sr)
    valid_f0 = f0[~np.isnan(f0)] if f0 is not None else np.array([0])
    
    if len(valid_f0) > 1:
        delta_pitch = np.diff(valid_f0)
        pitch_derivative_std = float(np.std(delta_pitch))
    else:
        pitch_derivative_std = 0.0

    pitch_features = {
        "pitch_mean": float(np.mean(valid_f0)) if len(valid_f0) > 0 else 0,
        "pitch_std": float(np.std(valid_f0)) if len(valid_f0) > 0 else 0,
        "pitch_range": float(np.ptp(valid_f0)) if len(valid_f0) > 0 else 0,
        "voiced_ratio": float(np.mean(voiced)) if voiced is not None else 0,
        "pitch_derivative_std": pitch_derivative_std,
    }

    return {
        "mfcc": mfcc,
        "mfcc_deltas": mfcc_deltas,
        "mel_spectrogram": mel_spec,
        "spectral": spectral,
        "statistical": statistical,
        "high_frequency": hf_features,
        "temporal": temporal,
        "pitch": pitch_features,
        "cqt": cqt,
        "lps": lps,
        "phase": phase,
    }
