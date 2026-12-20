"""DEAM dataset discovery, annotation cleaning, and validation.

Supports both the official University of Geneva directory layout and common
Kaggle mirror layouts without hard-coding a single folder nesting.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

REQUIRED_STATIC_COLS = {"song_id", "valence_mean", "arousal_mean"}


def _clean_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Strip whitespace from column names (DEAM CSVs often have leading spaces)."""
    out = df.copy()
    out.columns = [str(col).strip() for col in out.columns]
    return out


def discover_deam_files(raw_dir: str | Path) -> Dict[str, object]:
    """Locate DEAM audio files and static/dynamic annotation CSVs under raw_dir."""
    root = Path(raw_dir)
    if not root.exists():
        return {
            "exists": False,
            "root": root,
            "audio_files": {},
            "static_csvs": [],
            "dynamic_valence_csv": None,
            "dynamic_arousal_csv": None,
        }

    audio_map: Dict[int, Path] = {}
    for ext in ("*.mp3", "*.wav", "*.flac"):
        for path in sorted(root.rglob(ext)):
            stem = path.stem.strip()
            if stem.isdigit():
                audio_map[int(stem)] = path

    static_csvs: List[Path] = []
    dyn_valence: Optional[Path] = None
    dyn_arousal: Optional[Path] = None

    for csv_path in sorted(root.rglob("*.csv")):
        name_lower = csv_path.name.lower()
        if "static_annotations_averaged" in name_lower:
            static_csvs.append(csv_path)
        elif name_lower == "valence.csv" and "dynamic" in str(csv_path).lower():
            dyn_valence = csv_path
        elif name_lower == "arousal.csv" and "dynamic" in str(csv_path).lower():
            dyn_arousal = csv_path

    # Fallback if dynamic folder name differs from official archive
    if dyn_valence is None:
        candidates = [p for p in root.rglob("valence.csv")]
        if len(candidates) == 1:
            dyn_valence = candidates[0]
    if dyn_arousal is None:
        candidates = [p for p in root.rglob("arousal.csv")]
        if len(candidates) == 1:
            dyn_arousal = candidates[0]

    return {
        "exists": True,
        "root": root,
        "audio_files": audio_map,
        "static_csvs": static_csvs,
        "dynamic_valence_csv": dyn_valence,
        "dynamic_arousal_csv": dyn_arousal,
    }


def normalize_va_to_unit_range(
    values: pd.Series | np.ndarray,
    source_min: float = 1.0,
    source_max: float = 9.0,
) -> np.ndarray:
    """Linearly map VA scores from [source_min, source_max] to [-1, 1].

    For DEAM static annotations on [1, 9]:
        y_norm = 2 * (y - 1) / (9 - 1) - 1 = (y - 5) / 4
    """
    arr = np.asarray(values, dtype=np.float32)
    span = float(source_max - source_min)
    if span <= 0:
        raise ValueError(f"Invalid source range: [{source_min}, {source_max}]")
    return 2.0 * (arr - source_min) / span - 1.0


def _detect_static_scale(series: pd.Series) -> Tuple[float, float]:
    """Infer whether static VA ratings use [1, 9] or are already in [-1, 1]."""
    s = pd.to_numeric(series, errors="coerce").dropna()
    if s.empty:
        return (1.0, 9.0)
    if s.min() >= -1.05 and s.max() <= 1.05:
        return (-1.0, 1.0)
    if s.min() >= 0.95 and s.max() <= 9.05:
        return (1.0, 9.0)
    raise ValueError(
        f"Unexpected VA value range [{s.min():.3f}, {s.max():.3f}]; "
        "expected either [1, 9] or [-1, 1]."
    )


def load_deam_static_metadata(
    raw_dir: str | Path,
    require_audio: bool = True,
) -> Tuple[pd.DataFrame, Dict[str, object]]:
    """Load, merge, clean, and validate DEAM static VA annotations with audio paths.

    Returns
    -------
    df : pd.DataFrame
        Columns include: song_id, audio_path, valence_raw, arousal_raw,
        valence_norm, arousal_norm, and (when present) valence_std, arousal_std.
    report : dict
        Summary counts of raw rows, duplicates, NaNs, missing audio files, and scale.
    """
    discovered = discover_deam_files(raw_dir)
    if not discovered["exists"]:
        raise FileNotFoundError(f"DEAM directory does not exist: {discovered['root']}")
    static_csvs: List[Path] = discovered["static_csvs"]  # type: ignore[assignment]
    if not static_csvs:
        raise FileNotFoundError(
            f"No static_annotations_averaged*.csv files found under {discovered['root']}"
        )

    frames = []
    for path in static_csvs:
        part = _clean_columns(pd.read_csv(path))
        missing = REQUIRED_STATIC_COLS - set(part.columns)
        if missing:
            raise ValueError(f"File {path} is missing required columns: {sorted(missing)}")
        frames.append(part)

    raw_df = pd.concat(frames, ignore_index=True)
    raw_rows = len(raw_df)

    raw_df["song_id"] = pd.to_numeric(raw_df["song_id"], errors="coerce")
    raw_df = raw_df.dropna(subset=["song_id"]).copy()
    raw_df["song_id"] = raw_df["song_id"].astype(int)

    for col in ("valence_mean", "arousal_mean", "valence_std", "arousal_std"):
        if col in raw_df.columns:
            raw_df[col] = pd.to_numeric(raw_df[col], errors="coerce")

    dup_count = int(raw_df.duplicated(subset=["song_id"]).sum())
    df = raw_df.drop_duplicates(subset=["song_id"], keep="first").copy()

    nan_rows = int(df[["valence_mean", "arousal_mean"]].isna().any(axis=1).sum())
    df = df.dropna(subset=["valence_mean", "arousal_mean"]).copy()

    v_min, v_max = _detect_static_scale(df["valence_mean"])
    a_min, a_max = _detect_static_scale(df["arousal_mean"])

    df["valence_raw"] = df["valence_mean"].astype(np.float32)
    df["arousal_raw"] = df["arousal_mean"].astype(np.float32)
    df["valence_norm"] = normalize_va_to_unit_range(df["valence_raw"], v_min, v_max)
    df["arousal_norm"] = normalize_va_to_unit_range(df["arousal_raw"], a_min, a_max)

    audio_map: Dict[int, Path] = discovered["audio_files"]  # type: ignore[assignment]
    df["audio_path"] = df["song_id"].map(lambda sid: str(audio_map[sid]) if sid in audio_map else "")
    missing_audio_count = int((df["audio_path"] == "").sum())
    orphan_audio_count = int(len(set(audio_map.keys()) - set(df["song_id"].tolist())))

    if require_audio:
        df = df[df["audio_path"] != ""].copy()

    keep_cols = [
        "song_id",
        "audio_path",
        "valence_raw",
        "arousal_raw",
        "valence_norm",
        "arousal_norm",
    ]
    for opt_col in ("valence_std", "arousal_std"):
        if opt_col in df.columns:
            keep_cols.append(opt_col)

    df = df[keep_cols].sort_values("song_id").reset_index(drop=True)

    report = {
        "raw_rows": raw_rows,
        "duplicate_song_ids_dropped": dup_count,
        "nan_label_rows_dropped": nan_rows,
        "audio_files_found": len(audio_map),
        "missing_audio_for_annotations": missing_audio_count,
        "orphan_audio_without_annotations": orphan_audio_count,
        "final_rows": len(df),
        "detected_valence_scale": (v_min, v_max),
        "detected_arousal_scale": (a_min, a_max),
        "static_csvs": [str(p) for p in static_csvs],
        "dynamic_valence_csv": (
            str(discovered["dynamic_valence_csv"]) if discovered["dynamic_valence_csv"] else None
        ),
        "dynamic_arousal_csv": (
            str(discovered["dynamic_arousal_csv"]) if discovered["dynamic_arousal_csv"] else None
        ),
    }
    return df, report


def _parse_dynamic_csv(csv_path: str | Path) -> pd.DataFrame:
    """Load a DEAM dynamic annotation CSV (2 Hz, columns like sample_15000ms)."""
    df = _clean_columns(pd.read_csv(csv_path))
    if "song_id" not in df.columns:
        raise ValueError(f"Dynamic annotation CSV {csv_path} missing 'song_id' column.")
    df["song_id"] = pd.to_numeric(df["song_id"], errors="coerce")
    df = df.dropna(subset=["song_id"]).copy()
    df["song_id"] = df["song_id"].astype(int)
    df = df.drop_duplicates(subset=["song_id"], keep="first").set_index("song_id")
    return df


def _sample_cols_in_window(columns: List[str], start_sec: float, end_sec: float) -> List[str]:
    """Select DEAM dynamic sample_*ms columns falling within [start_sec, end_sec)."""
    start_ms = start_sec * 1000.0
    end_ms = end_sec * 1000.0
    selected = []
    for col in columns:
        if col.startswith("sample_") and col.endswith("ms"):
            ms_str = col[len("sample_") : -len("ms")]
            try:
                t_ms = float(ms_str)
            except ValueError:
                continue
            if start_ms <= t_ms < end_ms:
                selected.append(col)
    return selected


def load_deam_dynamic_annotations(
    raw_dir: str | Path,
) -> Optional[Tuple[pd.DataFrame, pd.DataFrame]]:
    """Return (valence_dyn_df, arousal_dyn_df) indexed by song_id if available."""
    discovered = discover_deam_files(raw_dir)
    v_path = discovered.get("dynamic_valence_csv")
    a_path = discovered.get("dynamic_arousal_csv")
    if v_path is None or a_path is None:
        return None
    return _parse_dynamic_csv(v_path), _parse_dynamic_csv(a_path)  # type: ignore[arg-type]


def segment_dynamic_va(
    song_id: int,
    start_sec: float,
    end_sec: float,
    dyn_valence: Optional[pd.DataFrame],
    dyn_arousal: Optional[pd.DataFrame],
    fallback_valence_norm: float,
    fallback_arousal_norm: float,
) -> Tuple[float, float, str]:
    """Average dynamic 2 Hz VA ratings inside [start_sec, end_sec), else fall back to static.

    Returns (valence_norm, arousal_norm, label_source).
    """
    if dyn_valence is not None and dyn_arousal is not None:
        if song_id in dyn_valence.index and song_id in dyn_arousal.index:
            v_cols = _sample_cols_in_window(list(dyn_valence.columns), start_sec, end_sec)
            a_cols = _sample_cols_in_window(list(dyn_arousal.columns), start_sec, end_sec)
            if v_cols and a_cols:
                v_vals = pd.to_numeric(dyn_valence.loc[song_id, v_cols], errors="coerce").dropna()
                a_vals = pd.to_numeric(dyn_arousal.loc[song_id, a_cols], errors="coerce").dropna()
                if not v_vals.empty and not a_vals.empty:
                    return float(v_vals.mean()), float(a_vals.mean()), "dynamic_mean"
    return float(fallback_valence_norm), float(fallback_arousal_norm), "static_fallback"
