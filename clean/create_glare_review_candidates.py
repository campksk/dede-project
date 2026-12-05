"""Identify nighttime frames with a large, central overexposed glare region.

The output is for visual review only.  Headlights can resemble glare, so this
script deliberately does not remove images from cleaned_image_metadata.csv.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import label

if __package__:
    from .dataset_paths import PROJECT_DIR, metadata_image_path
else:
    from dataset_paths import PROJECT_DIR, metadata_image_path

OUTPUT_DIR = PROJECT_DIR / "cctv_quality_output"
SOURCE_PATH = OUTPUT_DIR / "cleaned_image_metadata.csv"
OUTPUT_PATH = OUTPUT_DIR / "glare_review_candidates.csv"
BRIGHTNESS_THRESHOLD = 245
MIN_COMPONENT_PIXELS = 2_000


def is_night(timestamp: str) -> bool:
    hour = int(timestamp[11:13])
    return hour < 6 or hour >= 18


def glare_component_pixels(image_path: Path) -> int:
    with Image.open(image_path) as source:
        gray = np.asarray(source.convert("L"))

    # Ignore the lower timestamp overlay, then find the largest bright blob.
    core = gray[: int(gray.shape[0] * 0.80)]
    labels, _ = label(core > BRIGHTNESS_THRESHOLD)
    sizes = np.bincount(labels.ravel())
    if len(sizes) <= 1:
        return 0

    component_label = int(np.argmax(sizes[1:]) + 1)
    size = int(sizes[component_label])
    y_coords, x_coords = np.where(labels == component_label)
    touches_border = (
        y_coords.min() <= 5 or y_coords.max() >= core.shape[0] - 6
        or x_coords.min() <= 5 or x_coords.max() >= core.shape[1] - 6
    )
    return 0 if touches_border else size


def main() -> None:
    with SOURCE_PATH.open(encoding="utf-8-sig", newline="") as source_file:
        reader = csv.DictReader(source_file)
        records = list(reader)
        fieldnames = list(reader.fieldnames or []) + ["glare_component_pixels"]

    candidates = []
    for record in records:
        if not is_night(record["timestamp"]):
            continue
        component_pixels = glare_component_pixels(metadata_image_path(record))
        if component_pixels >= MIN_COMPONENT_PIXELS:
            record["glare_component_pixels"] = component_pixels
            candidates.append(record)

    candidates.sort(key=lambda record: int(record["glare_component_pixels"]), reverse=True)
    with OUTPUT_PATH.open("w", encoding="utf-8-sig", newline="") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(candidates)

    print(f"Created {len(candidates):,} glare review candidates: {OUTPUT_PATH}")
    print("No images were removed from cleaned metadata.")


if __name__ == "__main__":
    main()
