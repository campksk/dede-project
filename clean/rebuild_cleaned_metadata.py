"""Rebuild cleaned metadata from the existing quality report without rescanning images."""

from __future__ import annotations

import csv

import numpy as np
from PIL import Image

if __package__:
    from .dataset_paths import PROJECT_DIR, metadata_image_path
else:
    from dataset_paths import PROJECT_DIR, metadata_image_path

OUTPUT_DIR = PROJECT_DIR / "cctv_quality_output"
QUALITY_REPORT = OUTPUT_DIR / "image_quality_report.csv"
CLEANED_METADATA = OUTPUT_DIR / "cleaned_image_metadata.csv"
EXCLUDED_REPORT = OUTPUT_DIR / "excluded_blank_or_test_pattern_images.csv"
TEST_PATTERN_REPORT = OUTPUT_DIR / "test_pattern_candidates.csv"
BLANK_REPORT = OUTPUT_DIR / "blank_or_unreadable_images.csv"
VISIBILITY_REPORT = OUTPUT_DIR / "visibility_unusable_images.csv"
BAD_STATUSES = {"Blank_White", "Blank_Black", "Blank_Uniform", "Unreadable"}
MIN_SHARPNESS_FOR_USABLE_VISIBILITY = 50


def is_test_pattern(record: dict[str, str]) -> bool:
    """Flag only the conservative SMPTE color-bar signature."""
    if record.get("quality_status") != "Not_assessed":
        return False

    vertical_std = float(record["vertical_std"])
    horizontal_variation = float(record["horizontal_variation"])
    saturation_ratio = float(record["saturation_ratio"])
    if not (vertical_std < 60 and horizontal_variation > 60
            and saturation_ratio > 0.40):
        return False

    with Image.open(metadata_image_path(record)) as source:
        image = np.asarray(source.convert("RGB"))
    height = image.shape[0]
    bar_roi = image[int(height * 0.12): max(int(height * 0.12) + 1,
                                            int(height * 0.55)), :, :]
    color_bar_vertical_std = float(np.std(bar_roi, axis=0).mean())
    return color_bar_vertical_std < 5


def is_excluded(record: dict[str, str]) -> bool:
    return (record.get("quality_status") in BAD_STATUSES
            or is_test_pattern(record)
            or is_visibility_unusable(record))


def is_visibility_unusable(record: dict[str, str]) -> bool:
    return (record.get("quality_status") == "Not_assessed"
            and float(record["sharpness"])
            < MIN_SHARPNESS_FOR_USABLE_VISIBILITY)


def main() -> None:
    with QUALITY_REPORT.open(encoding="utf-8-sig", newline="") as report_file:
        reader = csv.DictReader(report_file)
        records = list(reader)
        fieldnames = reader.fieldnames

    for record in records:
        record["file_path"] = metadata_image_path(record).relative_to(PROJECT_DIR).as_posix()
        record["test_pattern_candidate"] = str(is_test_pattern(record))

    cleaned = [record for record in records if not is_excluded(record)]
    excluded = [record for record in records if is_excluded(record)]
    test_patterns = [record for record in records if is_test_pattern(record)]
    visibility_unusable = [record for record in records
                            if is_visibility_unusable(record)]
    blank_images = [record for record in records
                    if record.get("quality_status") in BAD_STATUSES]

    for path, rows in ((QUALITY_REPORT, records), (CLEANED_METADATA, cleaned),
                       (EXCLUDED_REPORT, excluded),
                       (TEST_PATTERN_REPORT, test_patterns),
                       (BLANK_REPORT, blank_images),
                       (VISIBILITY_REPORT, visibility_unusable)):
        with path.open("w", encoding="utf-8-sig", newline="") as output_file:
            writer = csv.DictWriter(output_file, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

    print(f"Kept {len(cleaned):,} normal CCTV images: {CLEANED_METADATA}")
    print(f"Excluded {len(excluded):,} blank/unreadable/test-pattern images: {EXCLUDED_REPORT}")
    print("Original image files were not modified.")


if __name__ == "__main__":
    main()
