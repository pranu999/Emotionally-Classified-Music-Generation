"""Audio loading, standardization, normalization, and segmentation utilities."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import librosa
import numpy as np


@dataclass(frozen=True)
class AudioSegment:
    """One fixed-length standardized mono audio segment with timing metadata."""

    segment_index: int
    start_sec: float
    end_sec: float
    samples: np.ndarray


def to_mono(waveform: np.ndarray) -> np.ndarray:
    """Convert mono or multi-channel waveform to 1D float32 mono signal."""
    arr = np.asarray(waveform, dtype=np.float32)
    if arr.ndim == 1:
        return arr
    if arr.ndim == 2:
        # librosa returns (channels, samples); soundfile returns (samples, channels)
        if arr.shape[0] <= 8 and arr.shape[0] < arr.shape[1]:
            return arr.mean(axis=0, dtype=np.float32)
        return arr.mean(axis=1, dtype=np.float32)
    raise ValueError(f"Unsupported waveform shape: {arr.shape}")


def peak_normalize(
    waveform: np.ndarray,
    peak_target: float = 0.95,
    silence_rms_threshold: float = 1.0e-5,
) -> Tuple[np.ndarray, bool]:
    """Scale waveform so max|x| = peak_target. Returns (normalized, is_silent)."""
    arr = np.asarray(waveform, dtype=np.float32)
    if arr.size == 0:
        return arr, True
    if not np.all(np.isfinite(arr)):
        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)

    rms = float(np.sqrt(np.mean(arr * arr)))
    peak = float(np.max(np.abs(arr)))
    if rms < silence_rms_threshold or peak <= 0.0:
        return np.zeros_like(arr, dtype=np.float32), True

    scale = peak_target / peak
    return (arr * scale).astype(np.float32), False


def load_audio_standardized(
    file_path: str | Path,
    sample_rate: int = 22050,
    mono: bool = True,
    normalize: bool = True,
    peak_target: float = 0.95,
    silence_rms_threshold: float = 1.0e-5,
) -> Tuple[np.ndarray, int, float, bool]:
    """Safely load, resample, mono-mix, and optionally peak-normalize an audio file.

    Returns (waveform, sample_rate, duration_sec, is_silent).
    """
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"Audio file not found: {path}")

    waveform, sr = librosa.load(str(path), sr=sample_rate, mono=mono)
    if mono:
        waveform = to_mono(waveform)
    else:
        waveform = np.asarray(waveform, dtype=np.float32)

    if waveform.size == 0:
        raise ValueError(f"Decoded empty audio stream from {path}")

    if not np.all(np.isfinite(waveform)):
        raise ValueError(f"Audio stream contains NaN/Inf values: {path}")

    is_silent = False
    if normalize:
        waveform, is_silent = peak_normalize(
            waveform,
            peak_target=peak_target,
            silence_rms_threshold=silence_rms_threshold,
        )
    else:
        rms = float(np.sqrt(np.mean(waveform * waveform)))
        is_silent = rms < silence_rms_threshold

    duration_sec = float(waveform.shape[-1] / sr)
    return waveform, int(sr), duration_sec, is_silent


def segment_waveform(
    waveform: np.ndarray,
    sample_rate: int,
    segment_duration_sec: float = 10.0,
    segment_hop_sec: float = 5.0,
    start_sec: Optional[float] = None,
    end_sec: Optional[float] = None,
    pad_short_clip: bool = False,
) -> List[AudioSegment]:
    """Slice a mono 1D waveform into fixed-length overlapping segments.

    If start_sec/end_sec are provided (e.g., DEAM's [15s, 45s] dynamic region),
    segmentation is restricted to that interval. Clips shorter than the window
    are skipped unless pad_short_clip=True.
    """
    arr = to_mono(waveform)
    total_len = arr.shape[0]
    seg_len = int(round(segment_duration_sec * sample_rate))
    hop_len = int(round(segment_hop_sec * sample_rate))
    if seg_len <= 0 or hop_len <= 0:
        raise ValueError("segment_duration_sec and segment_hop_sec must be positive.")

    s_idx = 0 if start_sec is None else max(0, int(round(start_sec * sample_rate)))
    e_idx = total_len if end_sec is None else min(total_len, int(round(end_sec * sample_rate)))

    if e_idx <= s_idx:
        # Fallback if a short/full clip is shorter than requested start_sec
        if start_sec is not None and total_len >= seg_len:
            s_idx = 0
            e_idx = total_len
        elif pad_short_clip and total_len > 0:
            s_idx = 0
            e_idx = total_len
        else:
            return []

    region = arr[s_idx:e_idx]
    segments: List[AudioSegment] = []

    if region.shape[0] < seg_len:
        if pad_short_clip:
            padded = np.pad(region, (0, seg_len - region.shape[0]), mode="constant")
            actual_start = s_idx / sample_rate
            actual_end = actual_start + segment_duration_sec
            segments.append(
                AudioSegment(
                    segment_index=0,
                    start_sec=float(actual_start),
                    end_sec=float(actual_end),
                    samples=padded.astype(np.float32),
                )
            )
        return segments

    idx = 0
    pos = 0
    while pos + seg_len <= region.shape[0]:
        chunk = region[pos : pos + seg_len]
        t_start = (s_idx + pos) / sample_rate
        t_end = (s_idx + pos + seg_len) / sample_rate
        segments.append(
            AudioSegment(
                segment_index=idx,
                start_sec=float(t_start),
                end_sec=float(t_end),
                samples=chunk.astype(np.float32),
            )
        )
        idx += 1
        pos += hop_len

    return segments
