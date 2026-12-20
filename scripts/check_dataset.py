#!/usr/bin/env python3
"""Inspect local DEAM and EMOPIA dataset folders before running preprocessing."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.deam import discover_deam_files, load_deam_static_metadata
from src.data.emopia import inspect_emopia_directory
from src.utils.config import load_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect DEAM and EMOPIA dataset availability.")
    parser.add_argument("--config", default="configs/default.yaml", help="Path to YAML config.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    deam_dir = Path(cfg["paths"]["deam_raw_dir"])
    emopia_dir = Path(cfg["paths"]["emopia_raw_dir"])

    print("=== DEAM Inspection ===")
    deam_disc = discover_deam_files(deam_dir)
    if not deam_disc["exists"]:
        print(f"Directory not found: {deam_dir}")
        print("Download DEAM from https://cvml.unige.ch/databases/DEAM/ and extract into data/raw/deam/")
    else:
        print(f"Root: {deam_disc['root']}")
        print(f"Audio files found: {len(deam_disc['audio_files'])}")
        print(f"Static CSVs found: {len(deam_disc['static_csvs'])}")
        print(f"Dynamic valence CSV: {deam_disc['dynamic_valence_csv']}")
        print(f"Dynamic arousal CSV: {deam_disc['dynamic_arousal_csv']}")
        if deam_disc["static_csvs"]:
            _, report = load_deam_static_metadata(deam_dir, require_audio=False)
            print(json.dumps(report, indent=2))

    print("\n=== EMOPIA Inspection (Week 3 prep) ===")
    emopia_info = inspect_emopia_directory(emopia_dir)
    print(json.dumps(emopia_info, indent=2))


if __name__ == "__main__":
    main()
