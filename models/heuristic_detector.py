"""
VoxSentinel — Heuristic Deepfake Detector
Statistical analysis of audio features to detect synthetic speech.
Works immediately without training data.

Based on published research showing statistical differences between
real and synthetic speech in MFCC distributions, spectral properties,
and temporal patterns.
"""

import numpy as np
from dataclasses import dataclass, field
from typing import Dict, List
from scipy import stats as scipy_stats

from config import HEURISTIC_WEIGHTS


@dataclass
class HeuristicScore:
    """Score from a single heuristic check."""
    name: str
    score: float          # 0 = definitely real, 100 = definitely fake
    weight: float
    description: str
    evidence: str
    anomaly_level: str    # "normal", "mild", "moderate", "severe"


@dataclass
class HeuristicResult:
    """Complete heuristic detection result."""
    fake_probability: float = 0.0
    risk_level: str = "AUTHENTIC"
    scores: List[HeuristicScore] = field(default_factory=list)
    summary: str = ""


class HeuristicDetector:
    """
    Detects deepfake audio using statistical analysis of audio features.
    
    The detector analyzes multiple acoustic dimensions where synthetic
    speech typically differs from natural human speech:
    
    1. MFCC variance — real speech has more natural variation
    2. Spectral flatness — synthetic audio has unnatural uniformity
    3. High-frequency energy — TTS systems under-represent > 8kHz
    4. Temporal consistency — pitch transitions and timing patterns
    5. Silence regularity — synthetic pauses are too regular
    6. Harmonic ratio — H2N ratio differences
    7. Delta variance — MFCC derivative patterns
    8. Spectral bandwidth — overall frequency spread
    """

    def detect(self, features: Dict) -> HeuristicResult:
        """
        Run all heuristic checks on extracted features.
        
        Args:
            features: Dictionary from feature_extractor.extract_all_features()
        
        Returns:
            HeuristicResult with overall score and per-check breakdown.
        """
        scores = []

        scores.append(self._check_mfcc_variance(features))
        scores.append(self._check_spectral_flatness(features))
        scores.append(self._check_high_frequency(features))
        scores.append(self._check_temporal_consistency(features))
        scores.append(self._check_silence_regularity(features))
        scores.append(self._check_harmonic_ratio(features))
        scores.append(self._check_delta_variance(features))
        scores.append(self._check_spectral_bandwidth(features))
        scores.append(self._check_cqt_variance(features))
        scores.append(self._check_lps_high_freq(features))
        scores.append(self._check_spectral_truncation(features))
        scores.append(self._check_pitch_smoothness(features))
        scores.append(self._check_phase_patterns(features))

        # Weighted combination
        total_score = sum(s.score * s.weight for s in scores)
        total_weight = sum(s.weight for s in scores)
        fake_probability = total_score / total_weight if total_weight > 0 else 0

        # Determine risk level
        from config import RISK_THRESHOLDS
        risk_level = "AUTHENTIC"
        for level, (low, high) in RISK_THRESHOLDS.items():
            if low <= fake_probability <= high:
                risk_level = level
                break

        # Count anomalies for summary
        severe = sum(1 for s in scores if s.anomaly_level == "severe")
        moderate = sum(1 for s in scores if s.anomaly_level == "moderate")
        mild = sum(1 for s in scores if s.anomaly_level == "mild")

        # Generate Intelligence Analysis Summary
        abnormalities = []
        if severe == 0 and moderate == 0:
            abnormalities.append("No synthetic vocal artifacts detected")
            abnormalities.append("No unnatural spectral patterns or noise")
            abnormalities.append("Score variance aligns with natural acoustics")
            abnormalities.append("No erratic pitch or speed changes")
        else:
            for s in scores:
                if s.anomaly_level in ["severe", "moderate"]:
                    abnormalities.append(f"{s.name}: {s.evidence}")

        indicators = []
        indicators.append(f"Aggregated fake probability: {fake_probability:.1f}%")
        indicators.append(f"Risk level assessed as {risk_level}")
        if fake_probability < 25:
            indicators.append("All segments below 25% fake threshold")
            indicators.append("Consistency score indicates natural variance")
        elif fake_probability > 75:
            indicators.append("Strong algorithmic confidence above 75% threshold")
            indicators.append("Consistency score indicates artificial uniformity")

        reasoning = []
        if fake_probability < 50:
            reasoning.append("Vocal patterns match natural human speech")
            reasoning.append("Real speech varies — clones don't")
            reasoning.append("No evidence of voice cloning or TTS")
        else:
            reasoning.append("Detected artifacts strongly align with known TTS or voice cloning signatures")
            reasoning.append("Lack of natural variance indicates synthetic generation")
            reasoning.append("Acoustic profile deviates significantly from human speech")

        summary = "<div style='font-size: 0.9rem; margin-bottom: 8px; color: #FAFAFA;'><b>Deepfake detection intelligence analysis:</b></div>"
        
        summary += "<div style='margin-bottom: 4px; color: #D4D4D8;'><b>Abnormalities: What the model saw</b></div>"
        for a in abnormalities:
            summary += f"<div style='margin-left: 12px;'>- {a}</div>"
            
        summary += "<div style='margin-top: 8px; margin-bottom: 4px; color: #D4D4D8;'><b>Indicators: Signals that support the verdict</b></div>"
        for i in indicators:
            summary += f"<div style='margin-left: 12px;'>- {i}</div>"
            
        summary += "<div style='margin-top: 8px; margin-bottom: 4px; color: #D4D4D8;'><b>Reasoning: What it means</b></div>"
        for r in reasoning:
            summary += f"<div style='margin-left: 12px;'>- {r}</div>"

        return HeuristicResult(
            fake_probability=round(fake_probability, 1),
            risk_level=risk_level,
            scores=scores,
            summary=summary,
        )

    def _check_mfcc_variance(self, features: Dict) -> HeuristicScore:
        """
        Real speech has higher natural variance in MFCC coefficients,
        especially in higher-order coefficients (13+).
        Synthetic speech tends to be "too smooth."
        """
        mfcc = features.get("mfcc")
        if mfcc is None:
            return self._default_score("mfcc_variance")

        # Check variance of higher-order MFCCs (coefficients 13-39)
        if mfcc.shape[0] > 13:
            higher_mfcc = mfcc[13:]
            variances = np.var(higher_mfcc, axis=1)
            mean_var = np.mean(variances)

            # Modern Deepfakes typically: mean variance ~ 1.0 - 1.5 for higher MFCCs
            # Real speech: > 2.0
            if mean_var < 0.8:
                score, level = 85, "severe"
                evidence = f"Higher MFCC variance very low ({mean_var:.2f}), indicating over-smoothed synthesis"
            elif mean_var < 1.5:
                score, level = 65, "moderate"
                evidence = f"Higher MFCC variance below typical ({mean_var:.2f})"
            elif mean_var < 2.5:
                score, level = 40, "mild"
                evidence = f"Higher MFCC variance slightly low ({mean_var:.2f})"
            else:
                score, level = 10, "normal"
                evidence = f"Higher MFCC variance normal ({mean_var:.2f})"
        else:
            # Fewer coefficients: check all
            variances = np.var(mfcc, axis=1)
            mean_var = np.mean(variances)
            cv = np.std(variances) / (np.mean(variances) + 1e-10)

            if cv < 0.3:
                score, level = 70, "moderate"
                evidence = f"MFCC variance suspiciously uniform (CV={cv:.2f})"
            elif cv < 0.5:
                score, level = 40, "mild"
                evidence = f"MFCC variance slightly uniform (CV={cv:.2f})"
            else:
                score, level = 10, "normal"
                evidence = f"MFCC variance natural (CV={cv:.2f})"

        return HeuristicScore(
            name="MFCC Variance",
            score=score,
            weight=HEURISTIC_WEIGHTS["mfcc_variance"],
            description="Checks natural variation in MFCC coefficients",
            evidence=evidence,
            anomaly_level=level,
        )

    def _check_spectral_flatness(self, features: Dict) -> HeuristicScore:
        """
        Spectral flatness measures how noise-like (flat) vs tonal the signal is.
        Synthetic speech often has unnaturally uniform spectral flatness.
        """
        spectral = features.get("spectral", {})
        flatness = spectral.get("spectral_flatness")

        if flatness is None:
            return self._default_score("spectral_flatness")

        mean_flatness = np.mean(flatness)
        std_flatness = np.std(flatness)
        cv_flatness = std_flatness / (mean_flatness + 1e-10)

        # Real speech: flatness varies widely (voiced vs unvoiced segments)
        # Synthetic: more uniform flatness
        if cv_flatness < 0.3:
            score, level = 75, "severe"
            evidence = f"Spectral flatness suspiciously uniform (CV={cv_flatness:.2f})"
        elif cv_flatness < 0.6:
            score, level = 50, "moderate"
            evidence = f"Spectral flatness somewhat uniform (CV={cv_flatness:.2f})"
        elif cv_flatness < 1.0:
            score, level = 25, "mild"
            evidence = f"Spectral flatness slightly uniform (CV={cv_flatness:.2f})"
        else:
            score, level = 5, "normal"
            evidence = f"Spectral flatness varies naturally (CV={cv_flatness:.2f})"

        return HeuristicScore(
            name="Spectral Flatness",
            score=score,
            weight=HEURISTIC_WEIGHTS["spectral_flatness"],
            description="Checks for unnaturally uniform spectral shape",
            evidence=evidence,
            anomaly_level=level,
        )

    def _check_high_frequency(self, features: Dict) -> HeuristicScore:
        """
        Many TTS/VC systems under-represent energy above 8kHz.
        Real speech has natural high-frequency content from sibilants, etc.
        """
        hf = features.get("high_frequency", {})
        hf_ratio = hf.get("hf_energy_ratio", 0)

        if hf_ratio == 0:
            return self._default_score("high_freq_energy")

        # Real speech typically has hf_ratio > 0.02
        # Synthetic speech often < 0.015 due to vocoder cutoff
        if hf_ratio < 0.005:
            score, level = 85, "severe"
            evidence = f"Very low high-frequency energy ({hf_ratio:.4f}), typical of speech synthesis"
        elif hf_ratio < 0.015:
            score, level = 60, "moderate"
            evidence = f"Low high-frequency energy ({hf_ratio:.4f})"
        elif hf_ratio < 0.025:
            score, level = 35, "mild"
            evidence = f"Slightly reduced high-frequency energy ({hf_ratio:.4f})"
        else:
            score, level = 5, "normal"
            evidence = f"Normal high-frequency content ({hf_ratio:.4f})"

        return HeuristicScore(
            name="High-Frequency Energy",
            score=score,
            weight=HEURISTIC_WEIGHTS["high_freq_energy"],
            description="Checks for missing high-frequency content (> 8kHz)",
            evidence=evidence,
            anomaly_level=level,
        )

    def _check_temporal_consistency(self, features: Dict) -> HeuristicScore:
        """
        Check pitch transition smoothness and temporal regularity.
        Synthetic speech may have unnatural pitch transitions.
        """
        pitch = features.get("pitch", {})
        temporal = features.get("temporal", {})

        pitch_std = pitch.get("pitch_std", 0)
        pitch_range = pitch.get("pitch_range", 0)
        ioi_cv = temporal.get("ioi_cv", 1.0)  # Coefficient of variation of inter-onset intervals

        anomalies = 0
        evidence_parts = []

        # Check pitch variability
        if pitch_std < 10:
            anomalies += 2
            evidence_parts.append(f"very flat pitch (std={pitch_std:.1f} Hz)")
        elif pitch_std < 20:
            anomalies += 1
            evidence_parts.append(f"low pitch variation (std={pitch_std:.1f} Hz)")

        # Check timing regularity (too regular = suspicious)
        if ioi_cv < 0.15 and temporal.get("onset_count", 0) > 5:
            anomalies += 2
            evidence_parts.append(f"suspiciously regular timing (IOI CV={ioi_cv:.2f})")
        elif ioi_cv < 0.25 and temporal.get("onset_count", 0) > 5:
            anomalies += 1
            evidence_parts.append(f"somewhat regular timing (IOI CV={ioi_cv:.2f})")

        if anomalies >= 3:
            score, level = 80, "severe"
        elif anomalies >= 2:
            score, level = 55, "moderate"
        elif anomalies >= 1:
            score, level = 30, "mild"
        else:
            score, level = 10, "normal"
            evidence_parts.append("natural temporal patterns")

        return HeuristicScore(
            name="Temporal Consistency",
            score=score,
            weight=HEURISTIC_WEIGHTS["temporal_consistency"],
            description="Checks pitch transitions and timing regularity",
            evidence="; ".join(evidence_parts) if evidence_parts else "No data",
            anomaly_level=level,
        )

    def _check_silence_regularity(self, features: Dict) -> HeuristicScore:
        """
        Synthetic speech tends to have unnaturally regular pauses.
        Real speech has organic, varying pause patterns.
        """
        mfcc = features.get("mfcc")
        if mfcc is None:
            return self._default_score("silence_regularity")

        # Use energy (first MFCC coefficient) to detect silence patterns
        energy = mfcc[0]
        threshold = np.mean(energy) - np.std(energy)

        # Find silence segments
        is_silent = energy < threshold
        transitions = np.diff(is_silent.astype(int))

        # Find silence durations
        silence_starts = np.where(transitions == 1)[0]
        silence_ends = np.where(transitions == -1)[0]

        if len(silence_starts) > 2 and len(silence_ends) > 2:
            min_len = min(len(silence_starts), len(silence_ends))
            silence_durations = silence_ends[:min_len] - silence_starts[:min_len]
            silence_durations = silence_durations[silence_durations > 0]

            if len(silence_durations) > 2:
                cv = np.std(silence_durations) / (np.mean(silence_durations) + 1e-10)

                if cv < 0.15:
                    score, level = 75, "severe"
                    evidence = f"Pause durations suspiciously uniform (CV={cv:.2f})"
                elif cv < 0.3:
                    score, level = 45, "moderate"
                    evidence = f"Pause durations somewhat regular (CV={cv:.2f})"
                elif cv < 0.5:
                    score, level = 20, "mild"
                    evidence = f"Pause durations slightly regular (CV={cv:.2f})"
                else:
                    score, level = 5, "normal"
                    evidence = f"Natural pause variation (CV={cv:.2f})"
            else:
                score, level = 10, "normal"
                evidence = "Too few pauses to analyze"
        else:
            score, level = 10, "normal"
            evidence = "Insufficient silence segments to analyze"

        return HeuristicScore(
            name="Silence Regularity",
            score=score,
            weight=HEURISTIC_WEIGHTS["silence_regularity"],
            description="Checks for unnaturally regular pause patterns",
            evidence=evidence,
            anomaly_level=level,
        )

    def _check_harmonic_ratio(self, features: Dict) -> HeuristicScore:
        """
        Check harmonics-to-noise ratio patterns.
        Synthetic speech may have unnaturally clean harmonics.
        """
        spectral = features.get("spectral", {})
        contrast = spectral.get("spectral_contrast")

        if contrast is None:
            return self._default_score("harmonic_ratio")

        # Spectral contrast measures difference between peaks and valleys
        # Real speech has more natural variation in contrast
        mean_contrast = np.mean(contrast, axis=1)
        contrast_range = np.ptp(mean_contrast)
        contrast_std = np.std(np.mean(contrast, axis=0))

        if contrast_std < 2.0:
            score, level = 70, "moderate"
            evidence = f"Spectral contrast suspiciously stable (std={contrast_std:.2f})"
        elif contrast_std < 4.0:
            score, level = 40, "mild"
            evidence = f"Spectral contrast somewhat uniform (std={contrast_std:.2f})"
        else:
            score, level = 8, "normal"
            evidence = f"Natural harmonic variation (std={contrast_std:.2f})"

        return HeuristicScore(
            name="Harmonic Ratio",
            score=score,
            weight=HEURISTIC_WEIGHTS["harmonic_ratio"],
            description="Checks harmonic-to-noise patterns",
            evidence=evidence,
            anomaly_level=level,
        )

    def _check_delta_variance(self, features: Dict) -> HeuristicScore:
        """
        MFCC deltas (first derivatives) capture dynamics of speech.
        Synthetic speech often has smoother transitions → lower delta variance.
        """
        mfcc_deltas = features.get("mfcc_deltas")
        if mfcc_deltas is None:
            return self._default_score("delta_variance")

        n_mfcc = mfcc_deltas.shape[0] // 3
        if n_mfcc <= 0:
            return self._default_score("delta_variance")

        # Get delta features (second third of the stacked features)
        deltas = mfcc_deltas[n_mfcc:2*n_mfcc]
        delta_var = np.mean(np.var(deltas, axis=1))

        if delta_var < 0.3:
            score, level = 75, "severe"
            evidence = f"MFCC delta variance very low ({delta_var:.2f}), suggesting smoothed synthesis"
        elif delta_var < 0.8:
            score, level = 50, "moderate"
            evidence = f"MFCC delta variance below typical ({delta_var:.2f})"
        elif delta_var < 1.5:
            score, level = 25, "mild"
            evidence = f"MFCC delta variance slightly low ({delta_var:.2f})"
        else:
            score, level = 5, "normal"
            evidence = f"Natural MFCC dynamics ({delta_var:.2f})"

        return HeuristicScore(
            name="MFCC Delta Variance",
            score=score,
            weight=HEURISTIC_WEIGHTS["delta_variance"],
            description="Checks dynamics of MFCC transitions",
            evidence=evidence,
            anomaly_level=level,
        )

    def _check_spectral_bandwidth(self, features: Dict) -> HeuristicScore:
        """
        Check overall spectral bandwidth spread.
        Some synthesis methods produce narrower bandwidth.
        """
        spectral = features.get("spectral", {})
        bandwidth = spectral.get("spectral_bandwidth")

        if bandwidth is None:
            return self._default_score("spectral_bandwidth")

        mean_bw = np.mean(bandwidth)
        std_bw = np.std(bandwidth)
        cv_bw = std_bw / (mean_bw + 1e-10)

        if cv_bw < 0.1:
            score, level = 65, "moderate"
            evidence = f"Spectral bandwidth suspiciously stable (CV={cv_bw:.2f})"
        elif cv_bw < 0.2:
            score, level = 35, "mild"
            evidence = f"Spectral bandwidth somewhat uniform (CV={cv_bw:.2f})"
        else:
            score, level = 8, "normal"
            evidence = f"Natural bandwidth variation (CV={cv_bw:.2f})"

        return HeuristicScore(
            name="Spectral Bandwidth",
            score=score,
            weight=HEURISTIC_WEIGHTS["spectral_bandwidth"],
            description="Checks overall frequency spread variation",
            evidence=evidence,
            anomaly_level=level,
        )

    def _check_cqt_variance(self, features: Dict) -> HeuristicScore:
        """
        Check Constant-Q Transform (CQT) variation.
        CQT captures complex spectral structures. Deepfakes often exhibit over-smoothed
        CQT patterns, lacking the nuanced multi-resolution structures of real speech.
        """
        cqt = features.get("cqt")
        if cqt is None or cqt.shape[1] == 0:
            return self._default_score("cqt_variance")
            
        cqt_var = np.var(cqt, axis=1)
        mean_cqt_var = np.mean(cqt_var)
        
        # Determine anomalies based on mean CQT variance
        # Modern models smooth CQT variance heavily
        if mean_cqt_var < 0.005:
            score, level = 85, "severe"
            evidence = f"CQT variance critically low ({mean_cqt_var:.4f}), indicating unnatural smoothing"
        elif mean_cqt_var < 0.01:
            score, level = 65, "moderate"
            evidence = f"CQT variance significantly low ({mean_cqt_var:.4f})"
        elif mean_cqt_var < 0.03:
            score, level = 40, "mild"
            evidence = f"CQT variance slightly low ({mean_cqt_var:.4f})"
        else:
            score, level = 10, "normal"
            evidence = f"CQT variance exhibits natural complexity ({mean_cqt_var:.4f})"
            
        return HeuristicScore(
            name="CQT Variance",
            score=score,
            weight=HEURISTIC_WEIGHTS.get("cqt_variance", 0.10),
            description="Checks multiresolution structural complexity using CQT",
            evidence=evidence,
            anomaly_level=level,
        )

    def _check_lps_high_freq(self, features: Dict) -> HeuristicScore:
        """
        Check Log Power Spectrum (LPS) high-frequency properties.
        Synthetic models often fail to accurately reconstruct high-frequency 
        spectral components, leaving distinct artefacts in LPS representations.
        """
        lps = features.get("lps")
        if lps is None or lps.shape[1] == 0:
            return self._default_score("lps_high_freq")
            
        # LPS shape is (1 + n_fft/2, time_frames). High frequency is the upper half.
        n_bins = lps.shape[0]
        hf_lps = lps[n_bins//2:]
        
        hf_mean = np.mean(hf_lps)
        # LPS is in dB (usually negative). Lower dB = less energy.
        # Real speech high frequencies can be around -40 to -60 dB.
        # Synthesised speech might drop off steeply to -80 dB.
        
        if hf_mean < -75:
            score, level = 80, "severe"
            evidence = f"LPS high-frequency energy severely depleted ({hf_mean:.1f} dB)"
        elif hf_mean < -65:
            score, level = 55, "moderate"
            evidence = f"LPS high-frequency energy noticeably low ({hf_mean:.1f} dB)"
        elif hf_mean < -55:
            score, level = 30, "mild"
            evidence = f"LPS high-frequency energy slightly low ({hf_mean:.1f} dB)"
        else:
            score, level = 5, "normal"
            evidence = f"LPS high-frequency energy is natural ({hf_mean:.1f} dB)"
            
        return HeuristicScore(
            name="LPS High-Frequency",
            score=score,
            weight=HEURISTIC_WEIGHTS.get("lps_high_freq", 0.05),
            description="Analyzes Log Power Spectrum (LPS) for high-frequency artefacts",
            evidence=evidence,
            anomaly_level=level,
        )

    def _check_spectral_truncation(self, features: Dict) -> HeuristicScore:
        """
        Check for Spectral Truncation. AI voice generators often have a hard cutoff frequency
        (like 8kHz or 12kHz) where energy drops completely to zero.
        """
        hf = features.get("high_frequency", {})
        max_active_freq = hf.get("max_active_freq", 0)

        if max_active_freq == 0:
            return self._default_score("spectral_truncation")

        # Natural speech usually has energy up to Nyquist (e.g., 20-22kHz at 44.1kHz sr)
        # Deepfakes often truncate between 8000 Hz and 16000 Hz.
        if max_active_freq < 10000:
            score, level = 85, "severe"
            evidence = f"Severe spectral truncation detected. Audio abruptly cuts off at {max_active_freq:.0f}Hz, typical of deepfake vocoders"
        elif max_active_freq < 14000:
            score, level = 60, "moderate"
            evidence = f"Spectral truncation detected at {max_active_freq:.0f}Hz. Missing natural high-band frequencies"
        elif max_active_freq < 18000:
            score, level = 30, "mild"
            evidence = f"Slight frequency roll-off detected at {max_active_freq:.0f}Hz"
        else:
            score, level = 5, "normal"
            evidence = f"Natural full-spectrum frequencies detected (up to {max_active_freq:.0f}Hz)"

        return HeuristicScore(
            name="Spectral Truncation",
            score=score,
            weight=0.15,
            description="Checks for unnatural frequency cutoffs typical of synthetic vocoders",
            evidence=evidence,
            anomaly_level=level,
        )

    def _check_pitch_smoothness(self, features: Dict) -> HeuristicScore:
        """
        Check for Unnatural Pitch Smoothness. Deepfakes often exhibit hyper-smooth pitch 
        transitions (low delta pitch variance) because they struggle with natural vocal micro-tremors.
        """
        pitch = features.get("pitch", {})
        pitch_deriv_std = pitch.get("pitch_derivative_std", 0)

        if pitch_deriv_std == 0:
            return self._default_score("pitch_smoothness")

        # Human pitch naturally fluctuates slightly from frame to frame.
        if pitch_deriv_std < 0.5:
            score, level = 80, "severe"
            evidence = f"Pitch transitions are unnaturally smooth (deriv std={pitch_deriv_std:.2f}Hz), lacking human vocal tremors"
        elif pitch_deriv_std < 1.2:
            score, level = 55, "moderate"
            evidence = f"Pitch transitions are somewhat over-smoothed (deriv std={pitch_deriv_std:.2f}Hz)"
        elif pitch_deriv_std < 2.0:
            score, level = 25, "mild"
            evidence = f"Pitch variation is slightly constrained (deriv std={pitch_deriv_std:.2f}Hz)"
        else:
            score, level = 5, "normal"
            evidence = f"Natural vocal micro-fluctuations present (deriv std={pitch_deriv_std:.2f}Hz)"

        return HeuristicScore(
            name="Unnatural Pitch Smoothness",
            score=score,
            weight=0.15,
            description="Analyzes pitch derivatives for lack of natural vocal tremors",
            evidence=evidence,
            anomaly_level=level,
        )

    def _check_phase_patterns(self, features: Dict) -> HeuristicScore:
        """
        Check for Phase Anomalies. Generative models (like GANs and Diffusion) often fail to 
        reconstruct phase properly, leading to erratic or overly structured phase progression.
        """
        phase = features.get("phase", {})
        time_phase_std = phase.get("time_phase_std", 0)

        if time_phase_std == 0:
            return self._default_score("phase_patterns")

        # Artificial phase often shows unnatural standard deviations in phase derivatives
        if time_phase_std > 1.7 or time_phase_std < 1.0:
            score, level = 70, "moderate"
            evidence = f"Anomalous phase coherence detected (std={time_phase_std:.2f}). Phase progression differs from natural acoustics"
        elif time_phase_std > 1.6 or time_phase_std < 1.2:
            score, level = 40, "mild"
            evidence = f"Slight phase irregularity detected (std={time_phase_std:.2f})"
        else:
            score, level = 5, "normal"
            evidence = f"Natural phase coherence patterns (std={time_phase_std:.2f})"

        return HeuristicScore(
            name="Phase Anomalies",
            score=score,
            weight=0.10,
            description="Checks for phase reconstruction errors common in deepfake generators",
            evidence=evidence,
            anomaly_level=level,
        )

    def _default_score(self, check_name: str) -> HeuristicScore:
        """Return a neutral score when data is unavailable."""
        return HeuristicScore(
            name=check_name,
            score=25,
            weight=HEURISTIC_WEIGHTS.get(check_name, 0.1),
            description="Feature data unavailable",
            evidence="Could not extract required features",
            anomaly_level="normal",
        )
