"""
VoxSentinel — Audio Processor
Handles loading, normalization, silence removal, segmentation, and quality checks.
"""

import io
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
import numpy as np
import librosa
import soundfile as sf
from dataclasses import dataclass, field
from typing import Optional, Tuple

from config import (
    SAMPLE_RATE, MAX_AUDIO_DURATION, MIN_AUDIO_DURATION,
    SILENCE_THRESHOLD_DB, MIN_SNR_DB, SEGMENT_LENGTH_SEC,
)


@dataclass
class QualityReport:
    """Audio quality assessment result."""
    is_acceptable: bool = True
    duration: float = 0.0
    sample_rate_original: int = 0
    snr_db: float = 0.0
    peak_amplitude: float = 0.0
    clipping_detected: bool = False
    silence_ratio: float = 0.0
    issues: list = field(default_factory=list)
    warnings: list = field(default_factory=list)


def _decode_with_ffmpeg(
    input_path: str,
    target_sr: int,
    mono: bool,
) -> Optional[Tuple[np.ndarray, int]]:
    """Decode any audio container to float32 PCM WAV via ffmpeg."""
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        return None

    fd_out, wav_path = tempfile.mkstemp(suffix=".wav")
    os.close(fd_out)
    try:
        cmd = [
            ffmpeg_bin,
            "-y",
            "-loglevel", "error",
            "-i", input_path,
            "-vn",
            "-acodec", "pcm_f32le",
            "-ar", str(target_sr),
        ]
        if mono:
            cmd.extend(["-ac", "1"])
        cmd.append(wav_path)

        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        if proc.returncode == 0 and os.path.getsize(wav_path) > 44:
            waveform, sr = sf.read(wav_path, dtype="float32")
            return waveform, sr
    except Exception:
        pass
    finally:
        try:
            os.remove(wav_path)
        except Exception:
            pass
    return None


def load_audio(
    file_bytes: bytes,
    target_sr: int = SAMPLE_RATE,
    mono: bool = True,
    filename: Optional[str] = None,
) -> Tuple[np.ndarray, int]:
    """
    Load audio from uploaded file bytes.
    
    Returns:
        (waveform, sample_rate) — normalized to target_sr, mono channel.
    """
    # Read with soundfile first (handles wav, flac, ogg well)
    try:
        audio_io = io.BytesIO(file_bytes)
        waveform, sr = sf.read(audio_io, dtype="float32")
    except Exception:
        # Fallback for mp3, m4a, aac, opus, wma, webm, etc.
        suffix = Path(filename).suffix if filename and Path(filename).suffix else ".tmpaudio"
        fd, temp_path = tempfile.mkstemp(suffix=suffix)
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(file_bytes)

            decoded = _decode_with_ffmpeg(temp_path, target_sr=target_sr, mono=mono)
            if decoded is not None:
                waveform, sr = decoded
            else:
                waveform, sr = librosa.load(temp_path, sr=None, mono=mono)
        finally:
            try:
                os.remove(temp_path)
            except Exception:
                pass
    # Convert to mono if stereo
    if waveform.ndim > 1:
        waveform = np.mean(waveform, axis=1)

    # Resample to target sample rate
    if sr != target_sr:
        waveform = librosa.resample(waveform, orig_sr=sr, target_sr=target_sr)

    # Ensure float32
    waveform = waveform.astype(np.float32)

    return waveform, target_sr


def normalize_volume(waveform: np.ndarray, target_peak: float = 0.95) -> np.ndarray:
    """Peak-normalize audio to target amplitude."""
    peak = np.max(np.abs(waveform))
    if peak > 0:
        waveform = waveform * (target_peak / peak)
    return waveform


def remove_silence(
    waveform: np.ndarray,
    sr: int = SAMPLE_RATE,
    threshold_db: float = SILENCE_THRESHOLD_DB,
    min_silence_len: float = 0.3,
) -> np.ndarray:
    """
    Remove leading/trailing silence and compress long internal silences.
    """
    # Get non-silent intervals
    intervals = librosa.effects.split(
        waveform,
        top_db=abs(threshold_db),
        frame_length=2048,
        hop_length=512,
    )

    if len(intervals) == 0:
        return waveform

    # Concatenate non-silent segments with short gaps
    min_gap_samples = int(min_silence_len * sr)
    segments = []
    gap = np.zeros(min(min_gap_samples, int(0.05 * sr)), dtype=np.float32)

    for i, (start, end) in enumerate(intervals):
        segments.append(waveform[start:end])
        if i < len(intervals) - 1:
            segments.append(gap)

    return np.concatenate(segments) if segments else waveform


def segment_audio(
    waveform: np.ndarray,
    sr: int = SAMPLE_RATE,
    segment_length: float = SEGMENT_LENGTH_SEC,
    overlap: float = 0.5,
) -> list:
    """
    Split audio into overlapping fixed-length segments.
    
    Returns:
        List of (segment_waveform, start_time, end_time) tuples.
    """
    segment_samples = int(segment_length * sr)
    hop_samples = int(segment_samples * (1 - overlap))

    segments = []
    total_samples = len(waveform)

    if total_samples <= segment_samples:
        # Pad short audio
        padded = np.zeros(segment_samples, dtype=np.float32)
        padded[:total_samples] = waveform
        segments.append((padded, 0.0, total_samples / sr))
    else:
        start = 0
        while start < total_samples:
            end = min(start + segment_samples, total_samples)
            segment = waveform[start:end]

            # Pad last segment if needed
            if len(segment) < segment_samples:
                padded = np.zeros(segment_samples, dtype=np.float32)
                padded[:len(segment)] = segment
                segment = padded

            segments.append((
                segment,
                start / sr,
                min(end, total_samples) / sr,
            ))

            start += hop_samples
            if end >= total_samples:
                break

    return segments


def compute_snr(waveform: np.ndarray, sr: int = SAMPLE_RATE) -> float:
    """
    Estimate Signal-to-Noise Ratio in dB.
    Uses a simple approach: signal power from voiced frames, noise from unvoiced.
    """
    frame_length = int(0.025 * sr)  # 25ms frames
    hop = int(0.010 * sr)           # 10ms hop

    # Compute RMS per frame
    frames = librosa.util.frame(waveform, frame_length=frame_length, hop_length=hop)
    rms = np.sqrt(np.mean(frames ** 2, axis=0))

    if len(rms) == 0:
        return 0.0

    # Sort RMS values — bottom 20% approximates noise floor
    sorted_rms = np.sort(rms)
    noise_cutoff = max(1, int(len(sorted_rms) * 0.2))
    signal_cutoff = max(1, int(len(sorted_rms) * 0.2))

    noise_rms = np.mean(sorted_rms[:noise_cutoff])
    signal_rms = np.mean(sorted_rms[-signal_cutoff:])

    if noise_rms <= 0:
        return 60.0  # Very clean audio

    snr = 20 * np.log10(signal_rms / noise_rms)
    return float(np.clip(snr, 0, 60))


def quality_check(
    waveform: np.ndarray,
    sr: int = SAMPLE_RATE,
    original_sr: int = None,
) -> QualityReport:
    """
    Comprehensive audio quality assessment.
    """
    report = QualityReport()
    report.duration = len(waveform) / sr
    report.sample_rate_original = original_sr or sr

    # Duration check
    if report.duration < MIN_AUDIO_DURATION:
        report.is_acceptable = False
        report.issues.append(
            f"Audio too short: {report.duration:.1f}s (minimum {MIN_AUDIO_DURATION}s)"
        )

    if report.duration > MAX_AUDIO_DURATION:
        report.is_acceptable = False
        report.issues.append(
            f"Audio too long: {report.duration:.1f}s (maximum {MAX_AUDIO_DURATION}s)"
        )

    # Peak amplitude
    report.peak_amplitude = float(np.max(np.abs(waveform)))

    # Clipping detection
    clip_threshold = 0.99
    clipped_samples = np.sum(np.abs(waveform) >= clip_threshold)
    report.clipping_detected = clipped_samples > 10
    if report.clipping_detected:
        report.warnings.append(
            f"Clipping detected: {clipped_samples} samples at max amplitude"
        )

    # SNR check
    report.snr_db = compute_snr(waveform, sr)
    if report.snr_db < MIN_SNR_DB:
        report.warnings.append(
            f"Low SNR: {report.snr_db:.1f} dB (recommended ≥ {MIN_SNR_DB} dB)"
        )

    # Silence ratio
    non_silent = librosa.effects.split(waveform, top_db=abs(SILENCE_THRESHOLD_DB))
    if len(non_silent) > 0:
        speech_samples = sum(end - start for start, end in non_silent)
        report.silence_ratio = 1.0 - (speech_samples / len(waveform))
    else:
        report.silence_ratio = 1.0
        report.is_acceptable = False
        report.issues.append("No speech detected — audio appears to be silent")

    if report.silence_ratio > 0.9:
        report.warnings.append(
            f"Very high silence ratio: {report.silence_ratio:.0%}"
        )

    # Zero amplitude check
    if report.peak_amplitude < 1e-6:
        report.is_acceptable = False
        report.issues.append("Audio is empty (zero amplitude)")

    return report


def get_audio_info(waveform: np.ndarray, sr: int = SAMPLE_RATE) -> dict:
    """Get basic audio information for display."""
    return {
        "duration": len(waveform) / sr,
        "duration_str": format_duration(len(waveform) / sr),
        "sample_rate": sr,
        "samples": len(waveform),
        "channels": 1,
        "peak_db": float(20 * np.log10(max(np.max(np.abs(waveform)), 1e-10))),
        "rms_db": float(20 * np.log10(max(np.sqrt(np.mean(waveform**2)), 1e-10))),
    }


def format_duration(seconds: float) -> str:
    """Format seconds into MM:SS or HH:MM:SS."""
    mins, secs = divmod(int(seconds), 60)
    hours, mins = divmod(mins, 60)
    if hours > 0:
        return f"{hours}:{mins:02d}:{secs:02d}"
    return f"{mins}:{secs:02d}"
