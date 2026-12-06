"""
VoxSentinel — Audio Transcriber
Whisper ASR + Pyannote Diarization backend.
"""

import os
import time
import numpy as np
import torch
import tempfile
import soundfile as sf
from pathlib import Path
from dataclasses import dataclass, field
from typing import List, Optional
import sys
import types

# ── SPEECHBRAIN LAZY MODULE MOCK ──
# Pyannote internally imports speechbrain, which has lazy modules (k2, flair)
# that can raise inspection errors on module scanning.
class MockModule(types.ModuleType):
    pass

if 'k2' not in sys.modules:
    sys.modules['k2'] = MockModule('k2')

if 'flair' not in sys.modules:
    flair = MockModule('flair')
    flair.__path__ = []
    
    flair_data = MockModule('flair.data')
    flair_data.Sentence = lambda *args, **kwargs: None
    
    flair_embeddings = MockModule('flair.embeddings')
    flair_embeddings.Embeddings = lambda *args, **kwargs: None
    
    flair_models = MockModule('flair.models')
    flair_models.SequenceTagger = lambda *args, **kwargs: None
    
    sys.modules['flair'] = flair
    sys.modules['flair.data'] = flair_data
    sys.modules['flair.embeddings'] = flair_embeddings
    sys.modules['flair.models'] = flair_models
# ───────────────────────────────────────────

from config import SAMPLE_RATE


def _ensure_torchaudio_compat():
    """Shim legacy torchaudio attributes removed in torchaudio >= 2.9 for pyannote."""
    try:
        import torchaudio
        from dataclasses import dataclass

        if not hasattr(torchaudio, "AudioMetaData"):
            @dataclass
            class AudioMetaData:
                sample_rate: int
                num_frames: int
                num_channels: int
                bits_per_sample: int = 16
                encoding: str = "PCM_S"

            torchaudio.AudioMetaData = AudioMetaData

        if not hasattr(torchaudio, "list_audio_backends"):
            torchaudio.list_audio_backends = lambda: ["soundfile"]

        if not hasattr(torchaudio, "info"):
            def _compat_info(filepath, backend=None):
                info = sf.info(str(filepath))
                return torchaudio.AudioMetaData(
                    sample_rate=info.samplerate,
                    num_frames=info.frames,
                    num_channels=info.channels,
                )

            torchaudio.info = _compat_info

        # Ensure soundfile fallback if torchaudio.load fails without torchcodec
        orig_load = getattr(torchaudio, "load", None)
        if orig_load is not None and not getattr(torchaudio, "_ct_load_patched", False):
            def _compat_load(filepath, *args, **kwargs):
                try:
                    return orig_load(filepath, *args, **kwargs)
                except Exception:
                    data, sample_rate = sf.read(str(filepath), dtype="float32", always_2d=True)
                    tensor = torch.from_numpy(data.T.copy())
                    return tensor, sample_rate

            torchaudio.load = _compat_load
            torchaudio._ct_load_patched = True
    except Exception:
        pass

@dataclass
class TranscriptionSegment:
    """A single transcription segment with timestamps."""
    start: float
    end: float
    text: str
    speaker_name: str = "Unknown"

@dataclass
class TranscriptionResult:
    """Complete transcription result."""
    text: str = ""
    segments: List[TranscriptionSegment] = field(default_factory=list)
    language: str = "unknown"
    language_probability: float = 0.0
    duration: float = 0.0

class Transcriber:
    """
    Audio transcription and diarization using Whisper and Pyannote.
    """
    def __init__(self, model_size: str = "base"):
        self.model_size = model_size
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self._whisper_model = None
        self._diarization_pipeline = None

    def _get_whisper(self):
        if self._whisper_model is None:
            import whisper
            self._whisper_model = whisper.load_model(self.model_size, device=self.device)
        return self._whisper_model

    def _get_diarization(self):
        if self._diarization_pipeline is None:
            _ensure_torchaudio_compat()
            from pyannote.audio import Pipeline
            self._diarization_pipeline = Pipeline.from_pretrained(
                "pyannote/speaker-diarization-3.1",
                use_auth_token=True
            )
            self._diarization_pipeline.to(torch.device(self.device))
        return self._diarization_pipeline

    def transcribe(
        self,
        waveform: np.ndarray,
        sr: int = SAMPLE_RATE,
        language: Optional[str] = "en",
    ) -> TranscriptionResult:
        duration = len(waveform) / sr
        
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            temp_wav = f.name
        
        try:
            sf.write(temp_wav, waveform, sr)
            
            # 1. Whisper Transcription
            whisper_model = self._get_whisper()
            options = {
                "word_timestamps": True,
                "verbose": False,
                "task": "transcribe"
            }
            if language:
                options["language"] = language
                
            result = whisper_model.transcribe(temp_wav, **options)
            detected_lang = result.get("language", "unknown")
            
            words = []
            for seg in result.get("segments", []):
                for w in seg.get("words", []):
                    words.append({
                        "word": w["word"].strip(),
                        "start": w["start"],
                        "end": w["end"],
                    })

            if not words:
                return TranscriptionResult(duration=duration, language=detected_lang)

            # 2. Speaker Diarization (with graceful fallback to single-speaker segments)
            diarization_segments = []
            try:
                diarization = self._get_diarization()
                diarization_result = diarization(temp_wav)
                for turn, _, speaker in diarization_result.itertracks(yield_label=True):
                    diarization_segments.append((turn.start, turn.end, speaker))
            except Exception:
                diarization_segments = []

            # 3. Align Words to Speakers
            def speaker_at(t):
                if not diarization_segments:
                    return "Speaker 1"
                for start, end, spk in diarization_segments:
                    if start <= t <= end:
                        return spk
                best = min(diarization_segments,
                           key=lambda x: min(abs(t - x[0]), abs(t - x[1])),
                           default=None)
                return best[2] if best else "Unknown"

            labelled = []
            for w in words:
                mid = (w["start"] + w["end"]) / 2
                labelled.append({**w, "speaker": speaker_at(mid)})

            utterances = []
            if labelled:
                cur_speaker = labelled[0]["speaker"]
                cur_words = [labelled[0]]

                for w in labelled[1:]:
                    if w["speaker"] == cur_speaker:
                        cur_words.append(w)
                    else:
                        utterances.append({
                            "speaker": cur_speaker,
                            "start": cur_words[0]["start"],
                            "end": cur_words[-1]["end"],
                            "text": " ".join(ww["word"] for ww in cur_words).strip(),
                        })
                        cur_speaker = w["speaker"]
                        cur_words = [w]

                utterances.append({
                    "speaker": cur_speaker,
                    "start": cur_words[0]["start"],
                    "end": cur_words[-1]["end"],
                    "text": " ".join(ww["word"] for ww in cur_words).strip(),
                })
            
            # 4. VoiceCheck Integration
            import sys
            sys.path.append(str(Path(__file__).parent.parent))
            from biometrics.voicecheck import extract_all, load_profile, compute_score, MODELS, PROFILES_DIR
            
            known_profiles = {}
            if PROFILES_DIR.exists():
                for p_file in PROFILES_DIR.glob("*.json"):
                    name = p_file.stem
                    try:
                        known_profiles[name] = load_profile(name)
                    except Exception:
                        pass
            
            # Extract audio chunks for each generic speaker and rename
            unique_speakers = list(set(u["speaker"] for u in utterances))
            speaker_map = {}
            
            for spk in unique_speakers:
                # Get all audio for this speaker
                spk_chunks = []
                for u in utterances:
                    if u["speaker"] == spk:
                        s_idx = max(0, int(u["start"] * sr))
                        e_idx = min(len(waveform), int(u["end"] * sr))
                        spk_chunks.append(waveform[s_idx:e_idx])
                
                if not spk_chunks:
                    speaker_map[spk] = spk
                    continue
                    
                agg_wave = np.concatenate(spk_chunks)
                if len(agg_wave) < int(0.6 * sr):
                    speaker_map[spk] = spk
                    continue
                    
                try:
                    # Run 12-model extraction
                    feats = extract_all(agg_wave, spinner=False)
                except Exception:
                    feats = None
                
                spk_id = spk
                if feats:
                    best_match_score = 0.0
                    for p_name, p_data in known_profiles.items():
                        p_feats = p_data.get("features", {})
                        scores = {}
                        for m_name in MODELS:
                            if m_name in feats and feats[m_name] is not None and m_name in p_feats:
                                score = compute_score(m_name, feats[m_name], p_feats[m_name])
                                scores[m_name] = score
                        
                        valid = [s for s in scores.values() if s is not None]
                        if valid:
                            # Weighted ensemble score
                            weights, w_scores = [], []
                            for m_name, s in scores.items():
                                if s is None: continue
                                w = 2.0 if m_name.startswith("GE2E") else 1.0
                                weights.append(w); w_scores.append(s * w)
                            final_score = sum(w_scores) / sum(weights) if weights else 0.0
                            
                            # Majority consensus check
                            genuine_votes = sum(1 for s in valid if s >= 0.65)
                            vote_pct = genuine_votes / len(valid)
                            
                            # Only consider it a match if it passes both steps of dual verification
                            if final_score > best_match_score and final_score >= 0.65 and vote_pct > 0.5:
                                best_match_score = final_score
                                spk_id = p_name
                    
                    if best_match_score >= 0.65:
                        speaker_map[spk] = spk_id
                    else:
                        speaker_map[spk] = spk.replace("SPEAKER_", "Person ")
                else:
                    speaker_map[spk] = spk.replace("SPEAKER_", "Person ")
                    
            # 5. Build final result
            final_segments = []
            full_text = []
            for u in utterances:
                spk_label = speaker_map.get(u["speaker"], u["speaker"])
                final_segments.append(TranscriptionSegment(
                    start=u["start"],
                    end=u["end"],
                    text=u["text"],
                    speaker_name=spk_label
                ))
                full_text.append(u["text"])
                
            return TranscriptionResult(
                text="\n".join(full_text),
                segments=final_segments,
                duration=duration,
                language=detected_lang,
                language_probability=1.0
            )

        finally:
            if os.path.exists(temp_wav):
                os.remove(temp_wav)

    def is_model_loaded(self) -> bool:
        return self._whisper_model is not None

    def get_model_info(self) -> dict:
        return {
            "model_size": self.model_size,
            "loaded": self.is_model_loaded(),
        }

def format_timestamp(seconds: float) -> str:
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    millis = int((seconds % 1) * 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"

def result_to_srt(result: TranscriptionResult) -> str:
    lines = []
    for i, seg in enumerate(result.segments, 1):
        lines.append(str(i))
        lines.append(f"{format_timestamp(seg.start)} --> {format_timestamp(seg.end)}")
        lines.append(f"{seg.speaker_name}: {seg.text}")
        lines.append("")
    return "\n".join(lines)

def result_to_txt(result: TranscriptionResult) -> str:
    lines = []
    for seg in result.segments:
        start = format_timestamp(seg.start)[:8]
        lines.append(f"[{start}] {seg.speaker_name}: {seg.text}")
    return "\n".join(lines)
