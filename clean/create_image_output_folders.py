"""Create categorized image folders as symbolic links without duplicating images."""

from __future__ import annotations

import csv
from pathlib import Path

if __package__:
    from .dataset_paths import PROJECT_DIR, metadata_image_path
else:
    from dataset_paths import PROJECT_DIR, metadata_image_path

OUTPUT_DIR = PROJECT_DIR / "cctv_quality_output"
IMAGE_FOLDERS = OUTPUT_DIR / "image_folders"
SOURCES = {
    "cleaned_images": OUTPUT_DIR / "cleaned_image_metadata.csv",
    "blank_images": OUTPUT_DIR / "blank_or_unreadable_images.csv",
    "test_pattern_images": OUTPUT_DIR / "test_pattern_candidates.csv",
    "visibility_unusable_images": OUTPUT_DIR / "visibility_unusable_images.csv",
    "glare_review_images": OUTPUT_DIR / "glare_review_candidates.csv",
}


def create_links(folder_name: str, metadata_path: Path) -> tuple[int, int]:
    created = skipped = 0
    with metadata_path.open(encoding="utf-8-sig", newline="") as source_file:
        records = list(csv.DictReader(source_file))

    expected_links = {
        IMAGE_FOLDERS / folder_name / record["camera_id"] / metadata_image_path(record).name
        for record in records
    }
    category_folder = IMAGE_FOLDERS / folder_name
    if category_folder.exists():
        for existing_link in category_folder.rglob("*"):
            if existing_link.is_symlink() and existing_link.suffix.lower() != ".csv" \
                    and existing_link not in expected_links:
                existing_link.unlink()

    for record in records:
        image_path = metadata_image_path(record)
        link_path = IMAGE_FOLDERS / folder_name / record["camera_id"] / image_path.name
        link_path.parent.mkdir(parents=True, exist_ok=True)

        if link_path.is_symlink() and link_path.resolve() != image_path.resolve():
            link_path.unlink()

        if link_path.exists() or link_path.is_symlink():
            skipped += 1
            continue

        link_path.symlink_to(image_path)
        created += 1
    return created, skipped


def create_metadata_link(folder_name: str, metadata_path: Path) -> None:
    """Add the matching CSV to its category folder without duplicating it."""
    link_path = IMAGE_FOLDERS / folder_name / metadata_path.name
    if not link_path.exists() and not link_path.is_symlink():
        link_path.symlink_to(metadata_path)


def main() -> None:
    IMAGE_FOLDERS.mkdir(parents=True, exist_ok=True)
    for folder_name, metadata_path in SOURCES.items():
        created, skipped = create_links(folder_name, metadata_path)
        create_metadata_link(folder_name, metadata_path)
        print(f"{folder_name}: {created:,} links created, {skipped:,} already present")

    print(f"Categorized image folders: {IMAGE_FOLDERS}")
    print("These are symbolic links; original images were not copied, moved, or deleted.")


if __name__ == "__main__":
    main()
