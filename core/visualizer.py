"""
VoxSentinel — Visualizer
Rich audio visualizations with consistent dark theme styling.
Uses Plotly for interactive charts and Matplotlib for spectrograms.
"""

import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import matplotlib.pyplot as plt
import matplotlib
import librosa
import librosa.display
import io

from config import COLORS, SAMPLE_RATE, HOP_LENGTH, N_MELS

# Use non-interactive backend for matplotlib
matplotlib.use("Agg")

# ──────────────────────────────────────────────
# Plotly theme defaults
# ──────────────────────────────────────────────
PLOT_LAYOUT = dict(
    paper_bgcolor="#000000",
    plot_bgcolor="#0A0A0A",
    font=dict(color=COLORS["text"], family="Inter, sans-serif"),
    margin=dict(l=50, r=30, t=40, b=40),
    xaxis=dict(
        gridcolor="rgba(255,255,255,0.08)",
        zerolinecolor="rgba(255,255,255,0.14)",
    ),
    yaxis=dict(
        gridcolor="rgba(255,255,255,0.08)",
        zerolinecolor="rgba(255,255,255,0.14)",
    ),
)


def plot_waveform(
    waveform: np.ndarray,
    sr: int = SAMPLE_RATE,
    title: str = "Waveform",
) -> go.Figure:
    """Interactive waveform visualization."""
    time_axis = np.linspace(0, len(waveform) / sr, len(waveform))

    # Downsample for performance if > 100k samples
    if len(waveform) > 100000:
        step = len(waveform) // 100000
        time_axis = time_axis[::step]
        waveform_plot = waveform[::step]
    else:
        waveform_plot = waveform

    fig = go.Figure()

    # Fill area
    fig.add_trace(go.Scatter(
        x=time_axis,
        y=waveform_plot,
        fill="tozeroy",
        fillcolor="rgba(255, 255, 255, 0.10)",
        line=dict(color=COLORS["primary"], width=0.8),
        name="Amplitude",
        hovertemplate="Time: %{x:.2f}s<br>Amplitude: %{y:.4f}<extra></extra>",
    ))

    fig.update_layout(
        **PLOT_LAYOUT,
        title=dict(text=title, font=dict(size=16)),
        xaxis_title="Time (seconds)",
        yaxis_title="Amplitude",
        height=250,
        showlegend=False,
    )

    return fig


def plot_spectrogram_plotly(
    waveform: np.ndarray,
    sr: int = SAMPLE_RATE,
    title: str = "Mel Spectrogram",
) -> go.Figure:
    """Interactive Mel spectrogram using Plotly."""
    mel_spec = librosa.feature.melspectrogram(
        y=waveform, sr=sr, n_mels=N_MELS, hop_length=HOP_LENGTH
    )
    mel_db = librosa.power_to_db(mel_spec, ref=np.max)

    time_axis = librosa.times_like(mel_db, sr=sr, hop_length=HOP_LENGTH)
    freq_axis = librosa.mel_frequencies(n_mels=N_MELS, fmax=sr / 2)

    fig = go.Figure(data=go.Heatmap(
        z=mel_db,
        x=time_axis,
        y=freq_axis,
        colorscale="Greys",
        colorbar=dict(title="dB", tickfont=dict(color=COLORS["text_muted"])),
        hovertemplate="Time: %{x:.2f}s<br>Freq: %{y:.0f} Hz<br>Power: %{z:.1f} dB<extra></extra>",
    ))

    fig.update_layout(
        **PLOT_LAYOUT,
        title=dict(text=title, font=dict(size=16)),
        xaxis_title="Time (seconds)",
        yaxis_title="Frequency (Hz)",
        height=300,
    )

    return fig


def plot_mfcc_heatmap(
    mfcc: np.ndarray,
    sr: int = SAMPLE_RATE,
    title: str = "MFCC Coefficients",
) -> go.Figure:
    """Interactive MFCC heatmap."""
    time_axis = librosa.times_like(mfcc, sr=sr, hop_length=HOP_LENGTH)

    fig = go.Figure(data=go.Heatmap(
        z=mfcc,
        x=time_axis,
        y=list(range(mfcc.shape[0])),
        colorscale="RdBu_r",
        colorbar=dict(title="Value", tickfont=dict(color=COLORS["text_muted"])),
        hovertemplate="Time: %{x:.2f}s<br>MFCC #%{y}<br>Value: %{z:.2f}<extra></extra>",
    ))

    fig.update_layout(
        **PLOT_LAYOUT,
        title=dict(text=title, font=dict(size=16)),
        xaxis_title="Time (seconds)",
        yaxis_title="MFCC Coefficient",
        height=350,
    )

    return fig


def plot_detection_gauge(
    fake_probability: float,
    risk_level: str = "AUTHENTIC",
    risk_color: str = "#10B981",
) -> go.Figure:
    """
    Radial gauge showing deepfake probability.
    """
    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=fake_probability,
        number=dict(
            suffix="%",
            font=dict(size=48, color=risk_color),
        ),
        title=dict(
            text=f"<b>Deepfake Probability</b><br><span style='font-size:14px;color:{risk_color}'>{risk_level.replace('_', ' ')}</span>",
            font=dict(size=18, color=COLORS["text"]),
        ),
        gauge=dict(
            axis=dict(
                range=[0, 100],
                tickwidth=2,
                tickcolor=COLORS["text_muted"],
                tickfont=dict(color=COLORS["text_muted"]),
            ),
            bar=dict(color=risk_color, thickness=0.3),
            bgcolor="#0A0A0A",
            borderwidth=2,
            bordercolor="rgba(255,255,255,0.15)",
            steps=[
                dict(range=[0, 25], color="rgba(16,185,129,0.15)"),    # Green zone
                dict(range=[25, 50], color="rgba(245,158,11,0.15)"),   # Yellow zone
                dict(range=[50, 75], color="rgba(249,115,22,0.15)"),   # Orange zone
                dict(range=[75, 100], color="rgba(239,68,68,0.15)"),   # Red zone
            ],
            threshold=dict(
                line=dict(color=risk_color, width=4),
                thickness=0.8,
                value=fake_probability,
            ),
        ),
    ))

    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=COLORS["text"]),
        height=300,
        margin=dict(l=30, r=30, t=60, b=30),
    )

    return fig


def plot_feature_radar(
    feature_scores: list,
) -> go.Figure:
    """
    Radar chart showing anomaly scores for each detection feature.
    """
    if not feature_scores:
        return go.Figure()

    names = [s.name for s in feature_scores]
    scores = [s.score for s in feature_scores]

    # Close the polygon
    names_closed = names + [names[0]]
    scores_closed = scores + [scores[0]]

    fig = go.Figure()

    fig.add_trace(go.Scatterpolar(
        r=scores_closed,
        theta=names_closed,
        fill="toself",
        fillcolor="rgba(255, 255, 255, 0.12)",
        line=dict(color=COLORS["primary"], width=2),
        marker=dict(size=8, color=COLORS["primary"]),
        name="Anomaly Score",
        hovertemplate="%{theta}<br>Score: %{r:.0f}/100<extra></extra>",
    ))

    # Reference line at 50 (suspicious threshold)
    ref_scores = [50] * len(names_closed)
    fig.add_trace(go.Scatterpolar(
        r=ref_scores,
        theta=names_closed,
        line=dict(color=COLORS["warning"], width=1, dash="dash"),
        name="Suspicious Threshold",
        showlegend=True,
    ))

    fig.update_layout(
        polar=dict(
            bgcolor="#0A0A0A",
            radialaxis=dict(
                visible=True,
                range=[0, 100],
                gridcolor="rgba(255,255,255,0.08)",
                tickfont=dict(color=COLORS["text_muted"], size=10),
            ),
            angularaxis=dict(
                gridcolor="rgba(255,255,255,0.12)",
                tickfont=dict(color=COLORS["text"], size=11),
            ),
        ),
        paper_bgcolor="#000000",
        font=dict(color=COLORS["text"]),
        showlegend=True,
        legend=dict(
            font=dict(color=COLORS["text_muted"]),
            bgcolor="rgba(0,0,0,0)",
        ),
        height=400,
        margin=dict(l=60, r=60, t=40, b=40),
    )

    return fig


def plot_speaker_scores(
    scores: dict,
    threshold: float = 0.75,
) -> go.Figure:
    """
    Bar chart of speaker similarity scores.
    """
    if not scores:
        return go.Figure()

    names = list(scores.keys())
    values = list(scores.values())

    # Color bars based on threshold
    colors = [
        COLORS["success"] if v >= threshold else COLORS["text_muted"]
        for v in values
    ]

    fig = go.Figure(go.Bar(
        x=names,
        y=values,
        marker=dict(
            color=colors,
            line=dict(color="rgba(255,255,255,0.1)", width=1),
        ),
        text=[f"{v:.3f}" for v in values],
        textposition="outside",
        textfont=dict(color=COLORS["text"], size=12),
        hovertemplate="Speaker: %{x}<br>Similarity: %{y:.4f}<extra></extra>",
    ))

    # Add threshold line
    fig.add_hline(
        y=threshold,
        line=dict(color=COLORS["warning"], width=2, dash="dash"),
        annotation_text=f"Match Threshold ({threshold})",
        annotation_font=dict(color=COLORS["warning"]),
    )

    fig.update_layout(
        **PLOT_LAYOUT,
        title=dict(text="Speaker Similarity Scores", font=dict(size=16)),
        xaxis_title="Speaker Profile",
        yaxis_title="Cosine Similarity",
        height=350,
    )
    fig.update_yaxes(
        range=[0, 1.05],
        gridcolor="rgba(148,163,184,0.1)"
    )

    return fig


def plot_feature_breakdown(
    feature_scores: list,
) -> go.Figure:
    """
    Horizontal bar chart showing per-feature anomaly scores with color coding.
    """
    if not feature_scores:
        return go.Figure()

    names = [s.name for s in feature_scores]
    scores = [s.score for s in feature_scores]

    # Color by anomaly level
    color_map = {
        "normal": COLORS["success"],
        "mild": COLORS["warning"],
        "moderate": COLORS["accent"],
        "severe": COLORS["danger"],
    }
    colors = [color_map.get(s.anomaly_level, COLORS["text_muted"]) for s in feature_scores]

    fig = go.Figure(go.Bar(
        y=names,
        x=scores,
        orientation="h",
        marker=dict(
            color=colors,
            line=dict(color="rgba(255,255,255,0.1)", width=1),
        ),
        text=[f"{s:.0f}" for s in scores],
        textposition="outside",
        textfont=dict(color=COLORS["text"], size=11),
        hovertemplate="%{y}<br>Anomaly Score: %{x:.0f}/100<extra></extra>",
    ))

    fig.update_layout(
        **PLOT_LAYOUT,
        title=dict(text="Feature Anomaly Breakdown", font=dict(size=16)),
        height=max(250, len(names) * 40 + 80),
    )
    fig.update_xaxes(
        title="Anomaly Score",
        range=[0, 110],
        gridcolor="rgba(148,163,184,0.1)",
    )
    fig.update_yaxes(autorange="reversed")

    return fig


def plot_pitch_contour(
    f0: np.ndarray,
    sr: int = SAMPLE_RATE,
    hop_length: int = HOP_LENGTH,
    title: str = "Pitch Contour (F0)",
) -> go.Figure:
    """Plot fundamental frequency contour."""
    times = librosa.times_like(f0, sr=sr, hop_length=hop_length)

    # Separate voiced and unvoiced
    voiced_mask = ~np.isnan(f0)
    f0_voiced = np.where(voiced_mask, f0, np.nan)

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=times,
        y=f0_voiced,
        mode="lines",
        line=dict(color=COLORS["secondary"], width=2),
        name="Pitch (Hz)",
        connectgaps=False,
        hovertemplate="Time: %{x:.2f}s<br>F0: %{y:.0f} Hz<extra></extra>",
    ))

    fig.update_layout(
        **PLOT_LAYOUT,
        title=dict(text=title, font=dict(size=16)),
        xaxis_title="Time (seconds)",
        yaxis_title="Frequency (Hz)",
        height=250,
        showlegend=False,
    )

    return fig
