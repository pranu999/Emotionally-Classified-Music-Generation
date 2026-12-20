"""STFT, Mel spectrogram, Log-Mel spectrogram, and tabular acoustic feature extractors."""

from __future__ import annotations

from typing import Dict

import librosa
import numpy as np


def compute_stft_magnitude(
    waveform: np.ndarray,
    n_fft: int = 2048,
    hop_length: int = 512,
    win_length: int = 2048,
    window: str = "hann",
) -> np.ndarray:
    """Compute magnitude STFT matrix |X(f, t)| of shape (1 + n_fft // 2, T)."""
    stft_complex = librosa.stft(
        y=np.asarray(waveform, dtype=np.float32),
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=win_length,
        window=window,
        center=True,
    )
    return np.abs(stft_complex).astype(np.float32)


def compute_mel_spectrogram(
    waveform: np.ndarray,
    sample_rate: int = 22050,
    n_fft: int = 2048,
    hop_length: int = 512,
    win_length: int = 2048,
    window: str = "hann",
    n_mels: int = 128,
    fmin: float = 20.0,
    fmax: float = 11025.0,
    power: float = 2.0,
) -> np.ndarray:
    """Compute Mel power (or magnitude) spectrogram of shape (n_mels, T)."""
    mel = librosa.feature.melspectrogram(
        y=np.asarray(waveform, dtype=np.float32),
        sr=sample_rate,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=win_length,
        window=window,
        n_mels=n_mels,
        fmin=fmin,
        fmax=min(fmax, sample_rate / 2.0),
        power=power,
    )
    return mel.astype(np.float32)


def compute_log_mel_spectrogram(
    waveform: np.ndarray,
    sample_rate: int = 22050,
    n_fft: int = 2048,
    hop_length: int = 512,
    win_length: int = 2048,
    window: str = "hann",
    n_mels: int = 128,
    fmin: float = 20.0,
    fmax: float = 11025.0,
    power: float = 2.0,
    top_db: float = 80.0,
) -> np.ndarray:
    """Compute Log-Mel spectrogram in decibels (dB), shape (n_mels, T)."""
    mel = compute_mel_spectrogram(
        waveform=waveform,
        sample_rate=sample_rate,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=win_length,
        window=window,
        n_mels=n_mels,
        fmin=fmin,
        fmax=fmax,
        power=power,
    )
    log_mel = librosa.power_to_db(mel, ref=np.max, top_db=top_db)
    return log_mel.astype(np.float32)


def extract_tabular_features(
    waveform: np.ndarray,
    sample_rate: int = 22050,
    n_fft: int = 2048,
    hop_length: int = 512,
    n_mfcc: int = 20,
) -> Dict[str, float]:
    """Extract compact summary statistics for Week 2 classical ML MER baselines.

    Includes energy (RMS), temporal noise proxy (ZCR), spectral shape
    (centroid, bandwidth, rolloff, flatness), harmony proxy (chroma),
    timbre (MFCCs), and estimated tempo.
    """
    y = np.asarray(waveform, dtype=np.float32)
    feats: Dict[str, float] = {}

    def _add_stats(prefix: str, arr: np.ndarray) -> None:
        arr = np.asarray(arr, dtype=np.float32)
        if arr.ndim == 1:
            feats[f"{prefix}_mean"] = float(np.mean(arr))
            feats[f"{prefix}_std"] = float(np.std(arr))
        else:
            for i in range(arr.shape[0]):
                feats[f"{prefix}_{i:02d}_mean"] = float(np.mean(arr[i]))
                feats[f"{prefix}_{i:02d}_std"] = float(np.std(arr[i]))

    rms = librosa.feature.rms(y=y, frame_length=n_fft, hop_length=hop_length)
    zcr = librosa.feature.zero_crossing_rate(y=y, frame_length=n_fft, hop_length=hop_length)
    centroid = librosa.feature.spectral_centroid(
        y=y, sr=sample_rate, n_fft=n_fft, hop_length=hop_length
    )
    bandwidth = librosa.feature.spectral_bandwidth(
        y=y, sr=sample_rate, n_fft=n_fft, hop_length=hop_length
    )
    rolloff = librosa.feature.spectral_rolloff(
        y=y, sr=sample_rate, n_fft=n_fft, hop_length=hop_length
    )
    flatness = librosa.feature.spectral_flatness(y=y, n_fft=n_fft, hop_length=hop_length)
    mfcc = librosa.feature.mfcc(
        y=y, sr=sample_rate, n_mfcc=n_mfcc, n_fft=n_fft, hop_length=hop_length
    )
    chroma = librosa.feature.chroma_stft(
        y=y, sr=sample_rate, n_fft=n_fft, hop_length=hop_length
    )

    _add_stats("rms", rms[0])
    _add_stats("zcr", zcr[0])
    _add_stats("spec_centroid", centroid[0])
    _add_stats("spec_bandwidth", bandwidth[0])
    _add_stats("spec_rolloff", rolloff[0])
    _add_stats("spec_flatness", flatness[0])
    _add_stats("mfcc", mfcc)
    _add_stats("chroma", chroma)

    # Guard tempo estimation on flat/silent segments
    try:
        tempo_arr = librosa.feature.tempo(y=y, sr=sample_rate, hop_length=hop_length)
        tempo_val = float(np.asarray(tempo_arr).reshape(-1)[0])
        if not np.isfinite(tempo_val):
            tempo_val = 0.0
    except Exception:
        tempo_val = 0.0
    feats["tempo_bpm"] = tempo_val

    return feats
