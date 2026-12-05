"""Create a visual sample from cctv_quality_output/cleaned_image_metadata.csv."""

from __future__ import annotations

import csv
from pathlib import Path

from PIL import Image, ImageDraw

if __package__:
    from .dataset_paths import PROJECT_DIR, metadata_image_path
else:
    from dataset_paths import PROJECT_DIR, metadata_image_path

METADATA_PATH = PROJECT_DIR / "cctv_quality_output" / "cleaned_image_metadata.csv"
OUTPUT_PATH = PROJECT_DIR / "cctv_quality_output" / "cleaned_images_sample_contact_sheet.jpg"
MAX_IMAGES = 100
COLUMNS = 5
THUMBNAIL_SIZE = (240, 180)
LABEL_HEIGHT = 42


def create_contact_sheet(metadata_path: Path, output_path: Path) -> None:
    with metadata_path.open(encoding="utf-8-sig", newline="") as csv_file:
        records = list(csv.DictReader(csv_file))

    if not records:
        raise RuntimeError(f"{metadata_path.name} contains no images.")

    sample_count = min(MAX_IMAGES, len(records))
    sample_indices = [round(i * (len(records) - 1) / (sample_count - 1))
                      if sample_count > 1 else 0 for i in range(sample_count)]
    samples = [records[index] for index in sample_indices]

    rows = (sample_count + COLUMNS - 1) // COLUMNS
    thumb_w, thumb_h = THUMBNAIL_SIZE
    sheet = Image.new("RGB", (COLUMNS * thumb_w, rows * (thumb_h + LABEL_HEIGHT)), "white")
    draw = ImageDraw.Draw(sheet)

    for index, record in enumerate(samples):
        x = (index % COLUMNS) * thumb_w
        y = (index // COLUMNS) * (thumb_h + LABEL_HEIGHT)
        image_path = metadata_image_path(record)

        try:
            with Image.open(image_path) as source:
                image = source.convert("RGB")
                image.thumbnail((thumb_w - 8, thumb_h - 8))
                sheet.paste(image, (x + (thumb_w - image.width) // 2,
                                    y + (thumb_h - image.height) // 2))
        except (FileNotFoundError, OSError):
            draw.text((x + 5, y + 5), "Image unavailable", fill="red")

        label = (f"{record.get('quality_status', '')} | "
                 f"Camera {record.get('camera_id', 'Unknown')}")
        draw.text((x + 5, y + thumb_h), label[:38], fill="black")

    sheet.save(output_path, quality=90)
    print(f"Saved {sample_count} evenly spaced images to: {output_path}")


def main() -> None:
    create_contact_sheet(METADATA_PATH, OUTPUT_PATH)


if __name__ == "__main__":
    main()
