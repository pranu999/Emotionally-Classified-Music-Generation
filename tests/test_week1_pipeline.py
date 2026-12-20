"""Unit tests verifying Week 1 data cleaning, split integrity, DSP, caching, and plots."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import soundfile as sf

from src.data.deam import (
    load_deam_dynamic_annotations,
    load_deam_static_metadata,
    normalize_va_to_unit_range,
)
from src.data.emopia import inspect_emopia_directory
from src.data.splits import assert_no_song_leakage, create_song_level_splits
from src.dsp.audio import load_audio_standardized, peak_normalize, segment_waveform, to_mono
from src.dsp.features import (
    compute_log_mel_spectrogram,
    compute_mel_spectrogram,
    compute_stft_magnitude,
    extract_tabular_features,
)
from src.dsp.pipeline import process_and_cache_deam
from src.dsp.visualize import plot_audio_representations, plot_va_distribution


def _make_sine_chord(sr: int, duration_sec: float, freqs=(261.63, 329.63, 392.00)) -> np.ndarray:
    t = np.linspace(0.0, duration_sec, int(sr * duration_sec), endpoint=False, dtype=np.float32)
    sig = sum(np.sin(2.0 * np.pi * f * t) for f in freqs) / float(len(freqs))
    return (0.4 * sig).astype(np.float32)


def _build_synthetic_deam(root: Path, n_songs: int = 12, sr: int = 16000) -> Path:
    audio_dir = root / "MEMD_audio"
    ann_static_dir = root / "annotations" / "annotations averaged per song" / "song_level"
    ann_dyn_dir = root / "annotations" / "annotations averaged per song" / "dynamic (per second annotations)"
    audio_dir.mkdir(parents=True, exist_ok=True)
    ann_static_dir.mkdir(parents=True, exist_ok=True)
    ann_dyn_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    dyn_v_rows = []
    dyn_a_rows = []
    rng = np.random.default_rng(42)

    for i in range(1, n_songs + 1):
        # Create stereo 45 s audio at 16 kHz (so pipeline must mono-mix & resample to 22,050 Hz)
        if i == n_songs:
            # One corrupted file to verify graceful skipping
            (audio_dir / f"{i}.mp3").write_bytes(b"NOT_A_REAL_AUDIO_FILE")
        elif i == n_songs - 1:
            # One silent file to verify silence detection & skipping
            sf.write(audio_dir / f"{i}.wav", np.zeros((sr * 45, 2), dtype=np.float32), sr)
        else:
            mono = _make_sine_chord(sr, 45.0, freqs=(220.0 + 15 * i, 330.0 + 10 * i))
            stereo = np.stack([mono, 0.8 * mono], axis=1)
            sf.write(audio_dir / f"{i}.wav", stereo, sr)

        v = float(rng.uniform(1.5, 8.5))
        a = float(rng.uniform(1.5, 8.5))
        rows.append(
            {
                "song_id": i,
                " valence_mean": round(v, 3),  # Intentional leading space like official DEAM
                " valence_std": 0.5,
                " arousal_mean": round(a, 3),
                " arousal_std": 0.5,
            }
        )

        # Dynamic 2 Hz columns from 15000 ms to 44500 ms
        v_rec = {"song_id": i}
        a_rec = {"song_id": i}
        for ms in range(15000, 45000, 500):
            v_rec[f"sample_{ms}ms"] = round((v - 5.0) / 4.0 + float(rng.normal(0, 0.05)), 4)
            a_rec[f"sample_{ms}ms"] = round((a - 5.0) / 4.0 + float(rng.normal(0, 0.05)), 4)
        dyn_v_rows.append(v_rec)
        dyn_a_rows.append(a_rec)

    # Duplicate one row to verify deduplication
    rows.append(rows[0].copy())
    pd.DataFrame(rows).to_csv(
        ann_static_dir / "static_annotations_averaged_songs_1_2000.csv", index=False
    )
    pd.DataFrame(dyn_v_rows).to_csv(ann_dyn_dir / "valence.csv", index=False)
    pd.DataFrame(dyn_a_rows).to_csv(ann_dyn_dir / "arousal.csv", index=False)
    return root


def test_normalize_va_bounds() -> None:
    mapped = normalize_va_to_unit_range(np.array([1.0, 5.0, 9.0]), 1.0, 9.0)
    assert np.allclose(mapped, [-1.0, 0.0, 1.0])


def test_deam_loader_cleans_whitespace_and_deduplicates(tmp_path: Path) -> None:
    raw = _build_synthetic_deam(tmp_path / "deam", n_songs=12)
    df, report = load_deam_static_metadata(raw, require_audio=True)
    assert report["duplicate_song_ids_dropped"] == 1
    assert report["detected_valence_scale"] == (1.0, 9.0)
    assert len(df) == 12
    assert df["valence_norm"].between(-1.0, 1.0).all()
    assert df["arousal_norm"].between(-1.0, 1.0).all()


def test_splits_are_disjoint_and_reproducible(tmp_path: Path) -> None:
    raw = _build_synthetic_deam(tmp_path / "deam", n_songs=20)
    df, _ = load_deam_static_metadata(raw, require_audio=True)
    s1 = create_song_level_splits(df, 0.70, 0.15, 0.15, seed=42)
    s2 = create_song_level_splits(df, 0.70, 0.15, 0.15, seed=42)
    assert_no_song_leakage(s1)
    assert s1[["song_id", "split"]].equals(s2[["song_id", "split"]])
    assert set(s1["split"].unique()) == {"train", "val", "test"}

    # Verify leakage checker catches deliberate corruption
    bad = s1.copy()
    dup = bad.iloc[0].copy()
    dup["split"] = "test" if dup["split"] != "test" else "train"
    bad = pd.concat([bad, pd.DataFrame([dup])], ignore_index=True)
    with pytest.raises(AssertionError, match="Data leakage detected"):
        assert_no_song_leakage(bad)


def test_dsp_audio_and_features_shapes() -> None:
    sr = 22050
    stereo = np.stack([_make_sine_chord(sr, 12.0), _make_sine_chord(sr, 12.0)], axis=0)
    mono = to_mono(stereo)
    assert mono.ndim == 1 and mono.shape[0] == sr * 12

    normed, is_silent = peak_normalize(mono, peak_target=0.95)
    assert not is_silent
    assert np.isclose(np.max(np.abs(normed)), 0.95, atol=1e-4)

    silent, is_silent_flag = peak_normalize(np.zeros(sr, dtype=np.float32))
    assert is_silent_flag and np.all(silent == 0.0)

    segs = segment_waveform(normed, sr, segment_duration_sec=5.0, segment_hop_sec=2.5)
    assert len(segs) == 3
    assert all(s.samples.shape == (sr * 5,) for s in segs)

    stft = compute_stft_magnitude(segs[0].samples, n_fft=2048, hop_length=512)
    mel = compute_mel_spectrogram(segs[0].samples, sample_rate=sr, n_mels=128)
    log_mel = compute_log_mel_spectrogram(segs[0].samples, sample_rate=sr, n_mels=128, top_db=80.0)

    assert stft.shape[0] == 1025
    assert mel.shape[0] == 128
    assert log_mel.shape == mel.shape
    assert np.all(np.isfinite(log_mel))
    assert float(log_mel.max()) <= 1e-4
    assert float(log_mel.min()) >= -80.1

    tab = extract_tabular_features(segs[0].samples, sample_rate=sr, n_mfcc=20)
    assert "tempo_bpm" in tab
    assert "mfcc_00_mean" in tab
    assert all(np.isfinite(v) for v in tab.values())


def test_end_to_end_caching_pipeline_and_plots(tmp_path: Path) -> None:
    raw = _build_synthetic_deam(tmp_path / "deam", n_songs=12, sr=16000)
    processed = tmp_path / "processed"
    figs = tmp_path / "figs"

    cfg = {
        "paths": {"processed_dir": str(processed), "figures_dir": str(figs)},
        "audio": {
            "sample_rate": 22050,
            "mono": True,
            "normalize": True,
            "peak_target": 0.95,
            "silence_rms_threshold": 1.0e-5,
            "segment_duration_sec": 10.0,
            "segment_hop_sec": 5.0,
            "deam_annotated_start_sec": 15.0,
            "deam_annotated_end_sec": 45.0,
        },
        "features": {
            "n_fft": 2048,
            "hop_length": 512,
            "win_length": 2048,
            "window": "hann",
            "n_mels": 128,
            "fmin": 20.0,
            "fmax": 11025.0,
            "n_mfcc": 20,
            "power": 2.0,
            "top_db": 80.0,
        },
    }

    meta_df, _ = load_deam_static_metadata(raw, require_audio=True)
    splits_df = create_song_level_splits(meta_df, seed=42)
    dyn_v, dyn_a = load_deam_dynamic_annotations(raw)

    # First run: processes 10 valid songs x 5 segments (15-25, 20-30, 25-35, 30-40, 35-45) = 50
    man1, tab1, skip1 = process_and_cache_deam(splits_df, cfg, dyn_v, dyn_a, force=False)
    assert len(man1) == 50
    assert len(tab1) == 50
    assert len(skip1) == 2  # 1 silent + 1 corrupt
    assert (man1["label_source"] == "dynamic_mean").all()
    assert_no_song_leakage(man1)
    assert_no_song_leakage(tab1)

    sample_spec = np.load(man1.iloc[0]["spectrogram_path"])
    assert sample_spec.shape[0] == 128
    assert np.all(np.isfinite(sample_spec))

    # Second run: idempotent cache hit preserves exact outputs and mtimes
    first_spec_path = Path(man1.iloc[0]["spectrogram_path"])
    mtime_before = first_spec_path.stat().st_mtime_ns
    man2, tab2, skip2 = process_and_cache_deam(splits_df, cfg, dyn_v, dyn_a, force=False)
    mtime_after = first_spec_path.stat().st_mtime_ns
    assert mtime_before == mtime_after
    assert len(man2) == len(man1)
    assert len(tab2) == len(tab1)
    assert len(skip2) == 2  # Still skips silent & corrupt

    # Verify plots render cleanly
    wav, sr, _, _ = load_audio_standardized(splits_df.iloc[0]["audio_path"], sample_rate=22050)
    dsp_fig = plot_audio_representations(wav[: sr * 10], sr, figs / "dsp.png")
    va_fig = plot_va_distribution(splits_df, figs / "va.png")
    assert dsp_fig.is_file() and dsp_fig.stat().st_size > 10_000
    assert va_fig.is_file() and va_fig.stat().st_size > 10_000


def test_emopia_inspector_filename_fallback(tmp_path: Path) -> None:
    emopia = tmp_path / "emopia" / "midis"
    emopia.mkdir(parents=True)
    (emopia / "Q1_001.mid").write_bytes(b"")
    (emopia / "Q2_002.mid").write_bytes(b"")
    (emopia / "Q3_003.mid").write_bytes(b"")
    (emopia / "Q4_004.mid").write_bytes(b"")
    info = inspect_emopia_directory(tmp_path / "emopia")
    assert info["midi_count"] == 4
    assert info["quadrant_counts"]["Q1_HVHA_Happy"] == 1
