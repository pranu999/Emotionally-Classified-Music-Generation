"""Idempotent disk-caching preprocessing pipeline for audio emotion datasets."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.data.deam import segment_dynamic_va
from src.data.splits import assert_no_song_leakage
from src.dsp.audio import load_audio_standardized, segment_waveform
from src.dsp.features import compute_log_mel_spectrogram, extract_tabular_features


def process_and_cache_deam(
    splits_df: pd.DataFrame,
    cfg: Dict[str, Any],
    dyn_valence: Optional[pd.DataFrame] = None,
    dyn_arousal: Optional[pd.DataFrame] = None,
    max_songs: Optional[int] = None,
    force: bool = False,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Preprocess DEAM songs, cache per-segment Log-Mel arrays & tabular features.

    Already-cached spectrogram files are skipped unless force=True so repeated
    runs stay fast and reproducible.

    Returns (manifest_df, tabular_df, skipped_df).
    """
    assert_no_song_leakage(splits_df)

    audio_cfg = cfg["audio"]
    feat_cfg = cfg["features"]
    processed_dir = Path(cfg["paths"]["processed_dir"])
    spec_dir = processed_dir / "log_mel"
    spec_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = processed_dir / "segments_manifest.csv"
    tabular_path = processed_dir / "tabular_features.csv"
    skipped_path = processed_dir / "skipped_files.csv"

    # Reload cached tabular features to reuse when skipping existing spectrograms
    cached_tabular: Dict[str, Dict[str, Any]] = {}
    if not force and tabular_path.is_file():
        old_tab = pd.read_csv(tabular_path)
        if "segment_id" in old_tab.columns:
            for rec in old_tab.to_dict(orient="records"):
                cached_tabular[str(rec["segment_id"])] = rec

    cached_manifest: Dict[str, Dict[str, Any]] = {}
    if not force and manifest_path.is_file():
        old_man = pd.read_csv(manifest_path)
        if "segment_id" in old_man.columns:
            for rec in old_man.to_dict(orient="records"):
                cached_manifest[str(rec["segment_id"])] = rec

    work_df = splits_df.head(max_songs) if max_songs is not None else splits_df

    manifest_rows: List[Dict[str, Any]] = []
    tabular_rows: List[Dict[str, Any]] = []
    skipped_rows: List[Dict[str, Any]] = []

    sr = int(audio_cfg["sample_rate"])
    seg_dur = float(audio_cfg["segment_duration_sec"])
    seg_hop = float(audio_cfg["segment_hop_sec"])
    ann_start = float(audio_cfg["deam_annotated_start_sec"])
    ann_end = float(audio_cfg["deam_annotated_end_sec"])

    for row in work_df.itertuples(index=False):
        song_id = int(row.song_id)
        audio_path = str(row.audio_path)
        split = str(row.split)
        v_static = float(row.valence_norm)
        a_static = float(row.arousal_norm)

        # Quick skip check if cached manifest already contains all segments for this song
        song_cached_ids = [
            seg_id
            for seg_id, meta in cached_manifest.items()
            if int(meta["song_id"]) == song_id
            and Path(str(meta["spectrogram_path"])).is_file()
            and seg_id in cached_tabular
        ]
        if not force and song_cached_ids:
            for seg_id in sorted(song_cached_ids):
                manifest_rows.append(cached_manifest[seg_id])
                tabular_rows.append(cached_tabular[seg_id])
            continue

        try:
            waveform, out_sr, duration_sec, is_silent = load_audio_standardized(
                audio_path,
                sample_rate=sr,
                mono=bool(audio_cfg["mono"]),
                normalize=bool(audio_cfg["normalize"]),
                peak_target=float(audio_cfg["peak_target"]),
                silence_rms_threshold=float(audio_cfg["silence_rms_threshold"]),
            )
        except Exception as exc:
            skipped_rows.append(
                {
                    "song_id": song_id,
                    "audio_path": audio_path,
                    "reason": f"{type(exc).__name__}: {exc}",
                }
            )
            continue

        if is_silent:
            skipped_rows.append(
                {
                    "song_id": song_id,
                    "audio_path": audio_path,
                    "reason": "silent_audio",
                }
            )
            continue

        segments = segment_waveform(
            waveform=waveform,
            sample_rate=out_sr,
            segment_duration_sec=seg_dur,
            segment_hop_sec=seg_hop,
            start_sec=ann_start,
            end_sec=ann_end,
            pad_short_clip=False,
        )
        if not segments:
            skipped_rows.append(
                {
                    "song_id": song_id,
                    "audio_path": audio_path,
                    "reason": f"too_short_duration_{duration_sec:.2f}s",
                }
            )
            continue

        for seg in segments:
            seg_id = f"song_{song_id:04d}_seg_{seg.segment_index:02d}"
            spec_path = spec_dir / f"{seg_id}.npy"

            seg_v, seg_a, label_source = segment_dynamic_va(
                song_id=song_id,
                start_sec=seg.start_sec,
                end_sec=seg.end_sec,
                dyn_valence=dyn_valence,
                dyn_arousal=dyn_arousal,
                fallback_valence_norm=v_static,
                fallback_arousal_norm=a_static,
            )

            if force or not spec_path.is_file():
                log_mel = compute_log_mel_spectrogram(
                    waveform=seg.samples,
                    sample_rate=out_sr,
                    n_fft=int(feat_cfg["n_fft"]),
                    hop_length=int(feat_cfg["hop_length"]),
                    win_length=int(feat_cfg["win_length"]),
                    window=str(feat_cfg["window"]),
                    n_mels=int(feat_cfg["n_mels"]),
                    fmin=float(feat_cfg["fmin"]),
                    fmax=float(feat_cfg["fmax"]),
                    power=float(feat_cfg["power"]),
                    top_db=float(feat_cfg["top_db"]),
                )
                np.save(spec_path, log_mel)
                spec_shape = log_mel.shape
            else:
                arr = np.load(spec_path, mmap_mode="r")
                spec_shape = arr.shape

            manifest_rows.append(
                {
                    "segment_id": seg_id,
                    "song_id": song_id,
                    "split": split,
                    "segment_index": seg.segment_index,
                    "start_sec": round(seg.start_sec, 3),
                    "end_sec": round(seg.end_sec, 3),
                    "valence_norm": round(seg_v, 6),
                    "arousal_norm": round(seg_a, 6),
                    "valence_static_norm": round(v_static, 6),
                    "arousal_static_norm": round(a_static, 6),
                    "label_source": label_source,
                    "spectrogram_path": str(spec_path),
                    "n_mels": int(spec_shape[0]),
                    "n_frames": int(spec_shape[1]),
                    "sample_rate": out_sr,
                }
            )

            if not force and seg_id in cached_tabular:
                tabular_rows.append(cached_tabular[seg_id])
            else:
                tab = extract_tabular_features(
                    waveform=seg.samples,
                    sample_rate=out_sr,
                    n_fft=int(feat_cfg["n_fft"]),
                    hop_length=int(feat_cfg["hop_length"]),
                    n_mfcc=int(feat_cfg["n_mfcc"]),
                )
                tabular_rows.append(
                    {
                        "segment_id": seg_id,
                        "song_id": song_id,
                        "split": split,
                        "valence_norm": round(seg_v, 6),
                        "arousal_norm": round(seg_a, 6),
                        **tab,
                    }
                )

    manifest_df = pd.DataFrame(manifest_rows)
    tabular_df = pd.DataFrame(tabular_rows)
    skipped_df = pd.DataFrame(skipped_rows, columns=["song_id", "audio_path", "reason"])

    if not manifest_df.empty:
        assert_no_song_leakage(manifest_df)
    if not tabular_df.empty:
        assert_no_song_leakage(tabular_df)

    manifest_df.to_csv(manifest_path, index=False)
    tabular_df.to_csv(tabular_path, index=False)
    skipped_df.to_csv(skipped_path, index=False)

    return manifest_df, tabular_df, skipped_df
