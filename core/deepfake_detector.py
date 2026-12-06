"""
VoxSentinel — Deepfake Detection Orchestrator
Coordinates feature extraction and detection backends.
"""

import numpy as np
import time
from dataclasses import dataclass, field
from typing import Dict, Optional, List

# Fix for transformers compatibility issue with torch.library.register_fake
try:
    import torch
    if not hasattr(torch.library, "register_fake"):
        import torch.library
        torch.library.register_fake = lambda *args, **kwargs: (lambda f: f)
except Exception:
    pass

from core.audio_processor import quality_check, normalize_volume, remove_silence
from core.feature_extractor import extract_all_features
from models.heuristic_detector import HeuristicDetector, HeuristicResult
from config import RISK_THRESHOLDS, RISK_LABELS, RISK_COLORS, SAMPLE_RATE


@dataclass
class DetectionResult:
    """Complete detection analysis result."""
    is_fake: bool = False
    fake_probability: float = 0.0
    risk_level: str = "AUTHENTIC"
    risk_label: str = ""
    risk_color: str = "#10B981"
    method: str = "heuristic"
    summary: str = ""
    processing_time: float = 0.0
    feature_scores: List = field(default_factory=list)
    features: Optional[Dict] = None
    quality_report: Optional[object] = None


class DeepfakeDetector:
    """
    Main deepfake detection engine.
    
    Supports three detection backends:
    - 'heuristic' (default): Statistical analysis, no training needed
    - 'svm': SVM/Gradient Boosting on MFCC stats (requires trained model)
    - 'cnn_lstm': CNN-LSTM on MFCC spectrograms (requires trained model)
    """

    def __init__(self, method: str = "heuristic"):
        self.method = method
        self._heuristic = HeuristicDetector()
        self._svm = None
        self._cnn_lstm = None
        self._hf_pipeline = None

        self.ANALYTICS = {
            "MelodyMachine": {
                "accuracy": "0.9973",
                "loss": "0.0141",
                "epochs": "5",
                "description": "Transformer classifier fine-tuned for synthetic speech detection.",
            }
        }

    def detect(
        self,
        waveform: np.ndarray,
        sr: int = SAMPLE_RATE,
        preprocess: bool = True,
    ) -> DetectionResult:
        """
        Run full detection pipeline on audio.
        
        Args:
            waveform: Audio samples as numpy array
            sr: Sample rate
            preprocess: Whether to normalize and remove silence
            
        Returns:
            DetectionResult with all analysis details.
        """
        start_time = time.time()

        # Preprocess
        if preprocess:
            waveform = normalize_volume(waveform)
            waveform = remove_silence(waveform, sr)

        # Quality check
        qr = quality_check(waveform, sr)

        # Extract features
        features = extract_all_features(waveform, sr)

        # Run detection
        if self.method == "heuristic":
            result = self._detect_heuristic(features)
        elif self.method == "svm":
            result = self._detect_svm(features)
        elif self.method == "cnn_lstm":
            result = self._detect_cnn_lstm(features)
        elif self.method == "MelodyMachine":
            result = self._detect_hf(waveform, sr)
        else:
            result = self._detect_heuristic(features)

        elapsed = time.time() - start_time

        # Determine risk level
        risk_level = "AUTHENTIC"
        for level, (low, high) in RISK_THRESHOLDS.items():
            if low <= result.fake_probability <= high:
                risk_level = level
                break

        return DetectionResult(
            is_fake=result.fake_probability >= 50,
            fake_probability=result.fake_probability,
            risk_level=risk_level,
            risk_label=RISK_LABELS.get(risk_level, ""),
            risk_color=RISK_COLORS.get(risk_level, "#10B981"),
            method=self.method,
            summary=result.summary,
            processing_time=round(elapsed, 2),
            feature_scores=result.scores,
            features=features,
            quality_report=qr,
        )

    def _detect_heuristic(self, features: Dict) -> HeuristicResult:
        """Run heuristic detection."""
        return self._heuristic.detect(features)

    def _detect_svm(self, features: Dict) -> HeuristicResult:
        """Run SVM detection (falls back to heuristic if no model loaded)."""
        try:
            from models.svm_detector import SVMDetector
            if self._svm is None:
                self._svm = SVMDetector()
                self._svm.load()
            
            statistical = features.get("statistical")
            if statistical is not None:
                label, prob = self._svm.predict(statistical)
                fake_prob = prob * 100.0
                conf = prob if label == 1 else (1.0 - prob)
                return HeuristicResult(
                    fake_probability=fake_prob,
                    risk_level="",
                    scores=[],
                    summary=f"Pattern classifier prediction: {'FAKE' if label == 1 else 'REAL'} ({conf:.2%} confidence)",
                )
        except Exception:
            pass

        # Fallback to heuristic
        return self._detect_heuristic(features)

    def _detect_cnn_lstm(self, features: Dict) -> HeuristicResult:
        """Run CNN-LSTM detection (falls back to heuristic if no model loaded)."""
        try:
            from models.cnn_lstm import CNNLSTMDetector
            if self._cnn_lstm is None:
                self._cnn_lstm = CNNLSTMDetector()
                self._cnn_lstm.load()
            
            mfcc = features.get("mfcc")
            mel = features.get("mel_spectrogram")
            cqt = features.get("cqt")
            
            if mfcc is not None and mel is not None and cqt is not None:
                # Pad to align dimensions if they slightly differ due to hop_length edge cases
                min_t = min(mfcc.shape[1], mel.shape[1], cqt.shape[1])
                mfcc_c = mfcc[:, :min_t]
                mel_c = mel[:, :min_t]
                cqt_c = cqt[:, :min_t]
                
                label, prob = self._cnn_lstm.predict(mfcc_c, mel_c, cqt_c)
                fake_prob = prob * 100.0
                conf = prob if label == 1 else (1.0 - prob)
                return HeuristicResult(
                    fake_probability=fake_prob,
                    risk_level="",
                    scores=[],
                    summary=f"Temporal neural prediction: {'FAKE' if label == 1 else 'REAL'} ({conf:.2%} confidence)",
                )
        except Exception:
            pass

        # Fallback to heuristic
        return self._detect_heuristic(features)

    def _detect_hf(self, waveform: np.ndarray, sr: int) -> HeuristicResult:
        """Run Hugging Face MelodyMachine audio classification."""
        try:
            if self._hf_pipeline is None:
                import torch
                from transformers import pipeline
                device = 0 if torch.cuda.is_available() else -1
                self._hf_pipeline = pipeline("audio-classification", model="MelodyMachine/Deepfake-audio-detection-V2", device=device)

            # Pipeline expects 16kHz audio, shape (N,)
            results = self._hf_pipeline({"array": waveform, "sampling_rate": sr})
            
            fake_prob = 0.0
            for res in results:
                lbl = res['label'].lower()
                if 'fake' in lbl or 'spoof' in lbl:
                    fake_prob = res['score'] * 100
                    break
                elif 'real' in lbl or 'bonafide' in lbl:
                    fake_prob = (1.0 - res['score']) * 100
                    break
            
            if len(results) > 0 and 'fake' not in results[0]['label'].lower() and 'real' not in results[0]['label'].lower():
                fake_prob = results[0]['score'] * 100

            return HeuristicResult(
                fake_probability=fake_prob,
                risk_level="",
                scores=[],
                summary=f"Audio transformer prediction. Probability of deepfake: {fake_prob:.1f}%",
            )
        except Exception as e:
            # Fallback
            return HeuristicResult(
                fake_probability=0.0,
                risk_level="AUTHENTIC",
                scores=[],
                summary=f"Audio transformer detection failed: {e}",
            )
