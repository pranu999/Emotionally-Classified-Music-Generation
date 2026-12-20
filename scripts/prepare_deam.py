#!/usr/bin/env python3
"""Week 1 CLI: clean DEAM metadata, create song-level splits, cache DSP features, plot EDA."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.deam import load_deam_dynamic_annotations, load_deam_static_metadata
from src.data.splits import assert_no_song_leakage, create_song_level_splits, save_splits
from src.dsp.audio import load_audio_standardized
from src.dsp.pipeline import process_and_cache_deam
from src.dsp.visualize import plot_audio_representations, plot_va_distribution
from src.utils.config import load_config, set_global_seed


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Week 1 DEAM preprocessing pipeline.")
    parser.add_argument("--config", default="configs/default.yaml", help="Path to YAML config.")
    parser.add_argument("--max-songs", type=int, default=None, help="Limit songs for quick smoke test.")
    parser.add_argument("--force", action="store_true", help="Recompute cached spectrograms/features.")
    parser.add_argument("--skip-plots", action="store_true", help="Skip generating diagnostic figures.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_global_seed(int(cfg["project"]["seed"]))

    deam_dir = Path(cfg["paths"]["deam_raw_dir"])
    figures_dir = Path(cfg["paths"]["figures_dir"])
    split_cfg = cfg["splits"]

    print("[1/5] Loading and validating DEAM static metadata...")
    meta_df, report = load_deam_static_metadata(deam_dir, require_audio=True)
    print(json.dumps(report, indent=2))
    if meta_df.empty:
        raise RuntimeError("No matched DEAM songs with both annotations and audio were found.")

    print("[2/5] Creating leakage-free song-level train/val/test splits...")
    splits_df = create_song_level_splits(
        meta_df,
        train_ratio=float(split_cfg["train_ratio"]),
        val_ratio=float(split_cfg["val_ratio"]),
        test_ratio=float(split_cfg["test_ratio"]),
        seed=int(cfg["project"]["seed"]),
        stratify_by=str(split_cfg["stratify_by"]),
    )
    assert_no_song_leakage(splits_df)
    split_path = save_splits(splits_df, split_cfg["save_path"])
    print(f"Saved splits to {split_path}")
    print(splits_df["split"].value_counts().to_string())

    print("[3/5] Checking for dynamic 2 Hz annotations...")
    dyn = load_deam_dynamic_annotations(deam_dir)
    dyn_v, dyn_a = dyn if dyn is not None else (None, None)
    if dyn is not None:
        print(f"Loaded dynamic annotations: valence={len(dyn_v)} songs, arousal={len(dyn_a)} songs")
    else:
        print("Dynamic CSVs not found; falling back to normalized static VA labels.")

    print("[4/5] Running idempotent DSP preprocessing & disk caching...")
    manifest_df, tabular_df, skipped_df = process_and_cache_deam(
        splits_df=splits_df,
        cfg=cfg,
        dyn_valence=dyn_v,
        dyn_arousal=dyn_a,
        max_songs=args.max_songs,
        force=args.force,
    )
    print(
        f"Processed segments: {len(manifest_df)} | "
        f"Tabular rows: {len(tabular_df)} | "
        f"Skipped songs: {len(skipped_df)}"
    )

    if not args.skip_plots and not manifest_df.empty:
        print("[5/5] Generating diagnostic EDA & spectrogram figures...")
        va_fig = plot_va_distribution(
            splits_df,
            output_path=figures_dir / "deam_va_distribution.png",
            color_col="split",
            title="DEAM Song-Level Static Valence-Arousal Distribution",
        )
        sample_row = splits_df.iloc[0]
        wav, sr, _, _ = load_audio_standardized(
            sample_row["audio_path"],
            sample_rate=int(cfg["audio"]["sample_rate"]),
            mono=bool(cfg["audio"]["mono"]),
            normalize=bool(cfg["audio"]["normalize"]),
            peak_target=float(cfg["audio"]["peak_target"]),
            silence_rms_threshold=float(cfg["audio"]["silence_rms_threshold"]),
        )
        spec_fig = plot_audio_representations(
            waveform=wav[: int(cfg["audio"]["segment_duration_sec"] * sr)],
            sample_rate=sr,
            output_path=figures_dir / "sample_dsp_representations.png",
            title=f"DEAM song_id={sample_row['song_id']} (first 10 s)",
            n_fft=int(cfg["features"]["n_fft"]),
            hop_length=int(cfg["features"]["hop_length"]),
            n_mels=int(cfg["features"]["n_mels"]),
        )
        print(f"Saved figures:\n  - {va_fig}\n  - {spec_fig}")
    else:
        print("[5/5] Skipping plots.")

    print("Week 1 preprocessing complete.")


if __name__ == "__main__":
    main()
