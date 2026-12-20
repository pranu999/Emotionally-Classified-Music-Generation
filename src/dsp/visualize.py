"""Diagnostic visualizations for audio DSP transformations and VA distributions."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import librosa
import librosa.display
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.dsp.features import (
    compute_log_mel_spectrogram,
    compute_mel_spectrogram,
    compute_stft_magnitude,
)


def plot_audio_representations(
    waveform: np.ndarray,
    sample_rate: int,
    output_path: str | Path,
    title: str = "Audio DSP Representations",
    n_fft: int = 2048,
    hop_length: int = 512,
    n_mels: int = 128,
) -> Path:
    """Save a 2x2 diagnostic figure comparing Waveform, STFT, Mel, and Log-Mel."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    stft_mag = compute_stft_magnitude(waveform, n_fft=n_fft, hop_length=hop_length)
    stft_db = librosa.amplitude_to_db(stft_mag, ref=np.max)
    mel_power = compute_mel_spectrogram(
        waveform,
        sample_rate=sample_rate,
        n_fft=n_fft,
        hop_length=hop_length,
        n_mels=n_mels,
    )
    log_mel = compute_log_mel_spectrogram(
        waveform,
        sample_rate=sample_rate,
        n_fft=n_fft,
        hop_length=hop_length,
        n_mels=n_mels,
    )

    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    fig.suptitle(title, fontsize=14, fontweight="bold")

    librosa.display.waveshow(waveform, sr=sample_rate, ax=axes[0, 0], color="#1f6f8b")
    axes[0, 0].set_title("1. Standardized Waveform (Mono, Peak-Normalized)")
    axes[0, 0].set_xlabel("Time (s)")
    axes[0, 0].set_ylabel("Amplitude")

    img1 = librosa.display.specshow(
        stft_db,
        sr=sample_rate,
        hop_length=hop_length,
        x_axis="time",
        y_axis="hz",
        ax=axes[0, 1],
        cmap="magma",
    )
    axes[0, 1].set_title("2. STFT Magnitude (dB, Linear Frequency)")
    fig.colorbar(img1, ax=axes[0, 1], format="%+2.0f dB")

    img2 = librosa.display.specshow(
        mel_power,
        sr=sample_rate,
        hop_length=hop_length,
        x_axis="time",
        y_axis="mel",
        ax=axes[1, 0],
        cmap="viridis",
    )
    axes[1, 0].set_title("3. Mel Power Spectrogram (Linear Energy)")
    fig.colorbar(img2, ax=axes[1, 0])

    img3 = librosa.display.specshow(
        log_mel,
        sr=sample_rate,
        hop_length=hop_length,
        x_axis="time",
        y_axis="mel",
        ax=axes[1, 1],
        cmap="magma",
    )
    axes[1, 1].set_title("4. Log-Mel Spectrogram (dB, Model Input)")
    fig.colorbar(img3, ax=axes[1, 1], format="%+2.0f dB")

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_va_distribution(
    df: pd.DataFrame,
    output_path: str | Path,
    color_col: Optional[str] = "split",
    title: str = "Valence-Arousal Circumplex Distribution",
) -> Path:
    """Save a scatter plot of continuous (Valence, Arousal) in [-1, 1]^2."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(7.5, 7))
    if color_col and color_col in df.columns:
        palette = {"train": "#2b6cb0", "val": "#dd6b20", "test": "#2f855a"}
        for key, group in df.groupby(color_col):
            ax.scatter(
                group["valence_norm"],
                group["arousal_norm"],
                alpha=0.55,
                s=24,
                label=f"{key} (n={len(group)})",
                color=palette.get(str(key), None),
            )
        ax.legend(loc="upper left")
    else:
        ax.scatter(df["valence_norm"], df["arousal_norm"], alpha=0.55, s=24, color="#2b6cb0")

    ax.axhline(0.0, color="#4a5568", linestyle="--", linewidth=1.0)
    ax.axvline(0.0, color="#4a5568", linestyle="--", linewidth=1.0)
    ax.set_xlim(-1.05, 1.05)
    ax.set_ylim(-1.05, 1.05)
    ax.set_xlabel("Valence (Negative ← 0 → Positive)")
    ax.set_ylabel("Arousal (Calm ← 0 → Energetic)")
    ax.set_title(title, fontsize=13, fontweight="bold")

    # Quadrant reference labels
    ax.text(0.55, 0.90, "Q1: Happy / Excited", fontsize=9, color="#2d3748", ha="center")
    ax.text(-0.55, 0.90, "Q2: Tense / Angry", fontsize=9, color="#2d3748", ha="center")
    ax.text(-0.55, -0.95, "Q3: Sad / Low", fontsize=9, color="#2d3748", ha="center")
    ax.text(0.55, -0.95, "Q4: Calm / Peaceful", fontsize=9, color="#2d3748", ha="center")
    ax.grid(True, linestyle=":", alpha=0.45)

    plt.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out
