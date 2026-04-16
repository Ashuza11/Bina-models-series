#!/usr/bin/env python3
"""
Split Binadataset/dataset.json into 3 genre-specific JSON files.

Run this once locally before uploading the dataset to Modal for genre LoRA training.

    python Binadataset/split_dataset_by_genre.py

Outputs (in the same directory as this script):
    dataset_afrobeats.json      20 songs — Afrobeats only
    dataset_amapiano.json       20 songs — Amapiano only
    dataset_rhumba.json         20 songs — Congolese Rhumba only

These are used by:
    binamodels_afrobeats_modal.py
    binamodels_amapiano_modal.py
    binamodels_rhumba_modal.py
"""

import json
from pathlib import Path

DATASET_DIR = Path(__file__).parent
SOURCE = DATASET_DIR / "dataset.json"

# Map: output filename key → genre field value in dataset.json
GENRES = {
    "afrobeats": "Afrobeats",
    "amapiano":  "Amapiano",
    "rhumba":    "Congolese Rhumba",
}

# Per-genre trigger tags (match the prefix already in each caption)
TAGS = {
    "afrobeats": "afrobeats_bina",
    "amapiano":  "amapiano_bina",
    "rhumba":    "rhumba_bina",
}


def main() -> None:
    print(f"Reading {SOURCE} ...")
    with open(SOURCE, encoding="utf-8") as f:
        data = json.load(f)

    all_samples = data["samples"]
    print(f"Total samples: {len(all_samples)}")

    for key, genre_name in GENRES.items():
        samples = [s for s in all_samples if s.get("genre") == genre_name]

        if not samples:
            print(f"[WARN] No samples found for genre={genre_name!r} — check field name")
            continue

        out = {
            "name":         f"BinaModels_{key.capitalize()}_v4",
            "custom_tag":   TAGS[key],
            "tag_position": data.get("tag_position", "end"),
            "genre_ratio":  0,
            "num_samples":  len(samples),
            "samples":      samples,
        }

        out_path = DATASET_DIR / f"dataset_{key}.json"
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2, ensure_ascii=False)

        durations = [s.get("duration", 0) for s in samples]
        total_min = sum(durations) / 60
        print(
            f"  {out_path.name}: {len(samples)} samples, "
            f"total {total_min:.1f} min, genre={genre_name!r}"
        )

    print("\nDone. Upload updated dataset to Modal:")
    print("  modal run binamodels_modal.py::upload_dataset")
    print("Then run genre-specific preprocessing + training:")
    print("  modal run binamodels_afrobeats_modal.py::preprocess")
    print("  modal run binamodels_afrobeats_modal.py::train")


if __name__ == "__main__":
    main()
