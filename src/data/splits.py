"""Leakage-free song-level train/val/test splitting with stratification."""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

QUADRANT_NAMES = {
    0: "Q3_LVLA_Sad",
    1: "Q4_HVLA_Calm",
    2: "Q2_LVHA_Tense",
    3: "Q1_HVHA_Happy",
}


def assign_quadrant(
    valence: pd.Series | np.ndarray,
    arousal: pd.Series | np.ndarray,
    v_thresh: float = 0.0,
    a_thresh: float = 0.0,
) -> np.ndarray:
    """Map continuous (V, A) coordinates into four Russell circumplex quadrants.

    Encoding:
      3: HVHA (Happy / Excited)   -> V >= v_thresh, A >= a_thresh
      2: LVHA (Tense / Angry)     -> V <  v_thresh, A >= a_thresh
      1: HVLA (Calm / Peaceful)   -> V >= v_thresh, A <  a_thresh
      0: LVLA (Sad / Depressed)   -> V <  v_thresh, A <  a_thresh
    """
    v = np.asarray(valence, dtype=np.float32)
    a = np.asarray(arousal, dtype=np.float32)
    return (v >= v_thresh).astype(int) + 2 * (a >= a_thresh).astype(int)


def create_song_level_splits(
    df: pd.DataFrame,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
    stratify_by: str = "quadrant",
) -> pd.DataFrame:
    """Create reproducible, disjoint song_id-level train/val/test splits.

    Each unique song_id appears in strictly one split so that subsequent
    segmentation can never leak slices of the same song across splits.
    """
    total = train_ratio + val_ratio + test_ratio
    if not np.isclose(total, 1.0, atol=1e-6):
        raise ValueError(f"Split ratios must sum to 1.0, got {total:.6f}")

    if "song_id" not in df.columns:
        raise ValueError("Input DataFrame must contain 'song_id'.")

    songs = df.drop_duplicates(subset=["song_id"]).copy().reset_index(drop=True)
    if len(songs) < 3:
        raise ValueError(f"Need at least 3 unique songs to split, got {len(songs)}")

    v_med = float(songs["valence_norm"].median())
    a_med = float(songs["arousal_norm"].median())
    songs["quadrant_id"] = assign_quadrant(
        songs["valence_norm"], songs["arousal_norm"], v_thresh=v_med, a_thresh=a_med
    )
    songs["quadrant_label"] = songs["quadrant_id"].map(QUADRANT_NAMES)

    strat = None
    if stratify_by == "quadrant":
        counts = songs["quadrant_id"].value_counts()
        if len(counts) >= 2 and int(counts.min()) >= 3:
            strat = songs["quadrant_id"]

    holdout_ratio = val_ratio + test_ratio
    train_ids, holdout_ids = train_test_split(
        songs["song_id"].to_numpy(),
        test_size=holdout_ratio,
        random_state=seed,
        stratify=strat,
    )

    holdout_df = songs[songs["song_id"].isin(holdout_ids)].copy()
    val_frac_of_holdout = val_ratio / holdout_ratio

    holdout_strat = None
    if strat is not None:
        hc = holdout_df["quadrant_id"].value_counts()
        if len(hc) >= 2 and int(hc.min()) >= 2:
            holdout_strat = holdout_df["quadrant_id"]

    val_ids, test_ids = train_test_split(
        holdout_df["song_id"].to_numpy(),
        test_size=1.0 - val_frac_of_holdout,
        random_state=seed,
        stratify=holdout_strat,
    )

    split_map = {
        **{int(sid): "train" for sid in train_ids},
        **{int(sid): "val" for sid in val_ids},
        **{int(sid): "test" for sid in test_ids},
    }

    out = songs.copy()
    out["split"] = out["song_id"].map(split_map)
    assert_no_song_leakage(out)
    return out


def assert_no_song_leakage(df: pd.DataFrame) -> None:
    """Raise AssertionError if any song_id belongs to more than one split."""
    if "song_id" not in df.columns or "split" not in df.columns:
        raise ValueError("DataFrame must contain 'song_id' and 'split' columns.")
    if df["split"].isna().any():
        raise AssertionError("Found rows with missing split assignment.")

    split_sets = {
        name: set(group["song_id"].astype(int).tolist())
        for name, group in df.groupby("split")
    }
    names = sorted(split_sets.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            overlap = split_sets[names[i]] & split_sets[names[j]]
            if overlap:
                sample = sorted(overlap)[:10]
                raise AssertionError(
                    f"Data leakage detected: {len(overlap)} song_ids appear in both "
                    f"'{names[i]}' and '{names[j]}' (examples: {sample})"
                )


def save_splits(splits_df: pd.DataFrame, save_path: str | Path) -> Path:
    """Persist song-level split assignments safely after verifying no leakage."""
    assert_no_song_leakage(splits_df)
    path = Path(save_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    splits_df.to_csv(path, index=False)
    return path
