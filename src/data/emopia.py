"""Lightweight EMOPIA dataset inspector (preparation for Week 3 generation)."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Dict

import pandas as pd

EMOPIA_QUADRANTS = {
    1: "Q1_HVHA_Happy",
    2: "Q2_LVHA_Tense",
    3: "Q3_LVLA_Sad",
    4: "Q4_HVLA_Calm",
}


def inspect_emopia_directory(raw_dir: str | Path) -> Dict[str, object]:
    """Check local EMOPIA MIDI files and optional label.csv without loading MIDI tensors."""
    root = Path(raw_dir)
    if not root.exists():
        return {"exists": False, "root": str(root), "midi_count": 0, "quadrant_counts": {}}

    midi_files = sorted(list(root.rglob("*.mid")) + list(root.rglob("*.midi")))
    quadrant_counts: Dict[str, int] = {}

    label_csvs = list(root.rglob("label.csv"))
    if label_csvs:
        df = pd.read_csv(label_csvs[0])
        df.columns = [str(c).strip() for c in df.columns]
        if "4Q" in df.columns:
            counts = Counter(pd.to_numeric(df["4Q"], errors="coerce").dropna().astype(int))
            quadrant_counts = {
                EMOPIA_QUADRANTS.get(q, f"Q{q}"): int(c) for q, c in sorted(counts.items())
            }
    elif midi_files:
        # Official EMOPIA filenames follow Q{1-4}_<clip_id>.mid
        counts = Counter()
        for p in midi_files:
            prefix = p.stem.split("_")[0]
            if prefix in {"Q1", "Q2", "Q3", "Q4"}:
                counts[int(prefix[1])] += 1
        quadrant_counts = {
            EMOPIA_QUADRANTS[q]: int(c) for q, c in sorted(counts.items())
        }

    return {
        "exists": True,
        "root": str(root),
        "midi_count": len(midi_files),
        "label_csv": str(label_csvs[0]) if label_csvs else None,
        "quadrant_counts": quadrant_counts,
    }
