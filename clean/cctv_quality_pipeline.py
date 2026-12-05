"""
Bangkok CCTV - Local Data Preparation & Image Quality Check
Run from VS Code:
    python clean/cctv_quality_pipeline.py

Expected project structure:
    project_folder/
    ├── clean/
    │   └── cctv_quality_pipeline.py
    └── data/
        ├── cctv_info.csv
        └── images/
            ├── 11/
            └── ...

The script does not modify or delete original images.
It excludes confirmed blank/constant images from the cleaned metadata.
Test-pattern detections are candidates for manual review by default.
"""

from pathlib import Path
import re
import sys

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

if __package__:
    from .dataset_paths import CAMERA_CSV, IMAGE_DIR, PROJECT_DIR
else:
    from dataset_paths import CAMERA_CSV, IMAGE_DIR, PROJECT_DIR

# --------------------------- CONFIGURATION ---------------------------

OUTPUT_DIR = PROJECT_DIR / "cctv_quality_output"

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}
TEST_PATTERN_CANDIDATE_LIMIT = 200
MIN_SHARPNESS_FOR_USABLE_VISIBILITY = 50
GLARE_BRIGHTNESS_THRESHOLD = 245
GLARE_MIN_COMPONENT_PIXELS = 2_000

# Color-bar/test-pattern frames have been confirmed as unusable CCTV images.
# Keep them in test_pattern_candidates.csv for audit, but exclude them from
# cleaned_image_metadata.csv.
EXCLUDE_TEST_PATTERN_CANDIDATES = True

# --------------------------------------------------------------------


def extract_camera_id(image_path: Path) -> str:
    """Use the immediate parent folder as camera_id; fall back to filename prefix."""
    parent_name = image_path.parent.name
    if image_path.parent != IMAGE_DIR:
        return str(parent_name)

    match = re.match(r"(\d+)", image_path.stem)
    return match.group(1) if match else "Unknown"


def extract_timestamp(filename: str):
    """
    Extract timestamp from common filename formats:
    _YYYYMMDD_HHMMSS.jpg or YYYYMMDD_HHMMSS.
    Returns NaT if the filename does not contain a timestamp.
    """
    patterns = [
        r"_(\d{8})_(\d{6})(?=\.[^.]+$)",
        r"(?<!\d)(\d{8})_(\d{6})(?!\d)",
    ]
    for pattern in patterns:
        match = re.search(pattern, filename)
        if match:
            return pd.to_datetime(
                match.group(1) + match.group(2),
                format="%Y%m%d%H%M%S",
                errors="coerce",
            )
    return pd.NaT


def load_camera_info(csv_path: Path) -> pd.DataFrame | None:
    """Load camera information and normalize camera_id if that column exists."""
    if not csv_path.exists():
        print(f"[WARNING] Camera CSV not found: {csv_path}")
        print("The image dataset will still be processed without camera metadata.")
        return None

    info = pd.read_csv(csv_path, encoding="utf-8-sig")
    info.columns = [str(c).strip() for c in info.columns]

    if "camera_id" not in info.columns:
        print("[WARNING] CSV has no 'camera_id' column.")
        print("CSV columns:", list(info.columns))
        print("Skipping metadata merge; image quality checks will continue.")
        return None

    info["camera_id"] = info["camera_id"].astype(str).str.strip()
    info = info.drop_duplicates(subset=["camera_id"], keep="first")
    return info


def assess_image(image_path: Path) -> dict:
    """Calculate basic image-quality metrics and a test-pattern candidate flag."""
    result = {
        "file_path": image_path.relative_to(PROJECT_DIR).as_posix(),
        "file_exists": image_path.exists(),
        "image_readable": False,
        "width": np.nan,
        "height": np.nan,
        "mean_pixel": np.nan,
        "std_pixel": np.nan,
        "min_pixel": np.nan,
        "max_pixel": np.nan,
        "sharpness": np.nan,
        "vertical_std": np.nan,
        "horizontal_variation": np.nan,
        "saturation_ratio": np.nan,
        "color_bar_vertical_std": np.nan,
        "quality_status": "Unreadable",
        "test_pattern_candidate": False,
        "visibility_unusable_candidate": False,
        "glare_component_pixels": 0,
        "glare_unusable_candidate": False,
    }

    img = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if img is None:
        return result

    height, width = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    mean_pixel = float(gray.mean())
    std_pixel = float(gray.std())
    min_pixel = int(gray.min())
    max_pixel = int(gray.max())
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())

    if std_pixel == 0:
        if mean_pixel == 255:
            status = "Blank_White"
        elif mean_pixel == 0:
            status = "Blank_Black"
        else:
            status = "Blank_Uniform"
    else:
        status = "Not_assessed"

    # Heuristic for color-bar/test-pattern images. This only flags candidates;
    # it is not a definitive classifier and requires visual confirmation.
    roi = img[: max(1, int(height * 0.7)), :, :]
    vertical_std = float(np.std(roi, axis=0).mean())
    column_means = roi.mean(axis=0)
    horizontal_variation = float(np.std(column_means, axis=0).mean())

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    saturation_ratio = float(np.mean(hsv[:, :, 1] > 100))

    # The upper middle of a real color-bar frame is made of nearly uniform
    # vertical stripes.  Traffic scenes have much more variation in this area.
    bar_roi = img[int(height * 0.12): max(int(height * 0.12) + 1,
                                           int(height * 0.55)), :, :]
    color_bar_vertical_std = float(np.std(bar_roi, axis=0).mean())

    glare_roi = gray[: int(height * 0.80), :]
    bright_mask = (glare_roi > GLARE_BRIGHTNESS_THRESHOLD).astype(np.uint8)
    component_count, _, component_stats, _ = cv2.connectedComponentsWithStats(
        bright_mask, connectivity=8
    )
    glare_component_pixels = 0
    for label in range(1, component_count):
        left, top, component_width, component_height, area = component_stats[label]
        touches_border = (
            left <= 5 or top <= 5
            or left + component_width >= glare_roi.shape[1] - 5
            or top + component_height >= glare_roi.shape[0] - 5
        )
        if not touches_border:
            glare_component_pixels = max(glare_component_pixels, int(area))

    # SMPTE color bars have very high saturation and large vertical color
    # blocks.  Less strict thresholds incorrectly flag nighttime CCTV scenes
    # with headlights, so keep this signature deliberately conservative.
    is_smpte_color_bar = (
        status == "Not_assessed"
        and vertical_std < 60
        and horizontal_variation > 60
        and saturation_ratio > 0.40
        and color_bar_vertical_std < 5
    )
    is_test_pattern = is_smpte_color_bar

    result.update({
        "image_readable": True,
        "width": width,
        "height": height,
        "mean_pixel": mean_pixel,
        "std_pixel": std_pixel,
        "min_pixel": min_pixel,
        "max_pixel": max_pixel,
        "sharpness": sharpness,
        "vertical_std": vertical_std,
        "horizontal_variation": horizontal_variation,
        "saturation_ratio": saturation_ratio,
        "color_bar_vertical_std": color_bar_vertical_std,
        "quality_status": status,
        "test_pattern_candidate": bool(is_test_pattern),
        "visibility_unusable_candidate": bool(
            status == "Not_assessed"
            and sharpness < MIN_SHARPNESS_FOR_USABLE_VISIBILITY
        ),
        "glare_component_pixels": glare_component_pixels,
    })
    return result


def create_contact_sheet(candidate_df: pd.DataFrame, output_path: Path,
                         max_images: int = 200, columns: int = 5):
    """Create a contact sheet so candidates can be visually reviewed."""
    if candidate_df.empty:
        print("No test-pattern candidates found; contact sheet not created.")
        return

    from PIL import Image, ImageDraw

    rows = min(len(candidate_df), max_images)
    candidates = candidate_df.head(rows)
    thumb_w, thumb_h = 240, 180
    label_h = 42
    sheet = Image.new(
        "RGB",
        (columns * thumb_w, int(np.ceil(rows / columns)) * (thumb_h + label_h)),
        "white",
    )
    draw = ImageDraw.Draw(sheet)

    for idx, (_, row) in enumerate(candidates.iterrows()):
        image = cv2.imread(str(PROJECT_DIR / row["file_path"]))
        if image is None:
            continue

        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(image)
        pil_image.thumbnail((thumb_w - 8, thumb_h - 8))

        x = (idx % columns) * thumb_w
        y = (idx // columns) * (thumb_h + label_h)
        paste_x = x + (thumb_w - pil_image.width) // 2
        paste_y = y + (thumb_h - pil_image.height) // 2
        sheet.paste(pil_image, (paste_x, paste_y))

        label = f"Camera {row['camera_id']} | {Path(row['file_path']).name}"
        draw.text((x + 5, y + thumb_h), label[:38], fill="black")

    sheet.save(output_path)
    print(f"Test-pattern contact sheet saved: {output_path}")


def create_cleaned_sample_sheet(cleaned_df: pd.DataFrame, output_path: Path,
                                max_images: int = 100, columns: int = 5):
    """Create an evenly spaced visual sample of the cleaned image dataset."""
    if cleaned_df.empty:
        print("Cleaned dataset is empty; sample contact sheet not created.")
        return

    sample_count = min(len(cleaned_df), max_images)
    sample_indices = np.linspace(0, len(cleaned_df) - 1, sample_count, dtype=int)
    sample_df = cleaned_df.iloc[sample_indices]
    create_contact_sheet(sample_df, output_path, max_images=sample_count,
                         columns=columns)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if not IMAGE_DIR.exists():
        raise FileNotFoundError(
            f"Image folder not found: {IMAGE_DIR}\n"
            "Run cctv_dataset_download.py to download the CCTV images."
        )

    image_paths = sorted(
        p for p in IMAGE_DIR.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )

    if not image_paths:
        raise RuntimeError(f"No image files found under: {IMAGE_DIR}. Run cctv_dataset_download.py first.")

    print(f"Found images: {len(image_paths):,}")
    print("Scanning images. This may take several minutes...")

    records = []
    for image_path in tqdm(image_paths, desc="Image quality check"):
        metrics = assess_image(image_path)
        metrics["camera_id"] = extract_camera_id(image_path)
        metrics["timestamp"] = extract_timestamp(image_path.name)
        metrics["filename"] = image_path.name
        records.append(metrics)

    quality_df = pd.DataFrame(records)

    # Merge camera-level metadata from the provided CSV, when possible.
    camera_info = load_camera_info(CAMERA_CSV)
    if camera_info is not None:
        quality_df["camera_id"] = quality_df["camera_id"].astype(str)
        quality_df = quality_df.merge(
            camera_info,
            on="camera_id",
            how="left",
            validate="many_to_one",
            suffixes=("", "_camera"),
        )

    quality_report_path = OUTPUT_DIR / "image_quality_report.csv"
    quality_df.to_csv(quality_report_path, index=False, encoding="utf-8-sig")

    blank_mask = quality_df["quality_status"].isin(
        ["Blank_White", "Blank_Black", "Blank_Uniform", "Unreadable"]
    )
    test_mask = quality_df["test_pattern_candidate"].fillna(False)
    visibility_mask = quality_df["visibility_unusable_candidate"].fillna(False)
    hours = quality_df["timestamp"].dt.hour
    night_mask = ((hours < 6) | (hours >= 18)).fillna(False)
    glare_mask = (
        (quality_df["glare_component_pixels"] >= GLARE_MIN_COMPONENT_PIXELS)
        & night_mask
    )
    quality_df["glare_unusable_candidate"] = glare_mask

    blank_df = quality_df[blank_mask].copy()
    test_candidates = quality_df[test_mask].copy()
    visibility_candidates = quality_df[visibility_mask].copy()
    glare_candidates = quality_df[glare_mask].copy()

    blank_report_path = OUTPUT_DIR / "blank_or_unreadable_images.csv"
    test_report_path = OUTPUT_DIR / "test_pattern_candidates.csv"
    visibility_report_path = OUTPUT_DIR / "visibility_unusable_images.csv"
    glare_report_path = OUTPUT_DIR / "glare_unusable_images.csv"
    blank_df.to_csv(blank_report_path, index=False, encoding="utf-8-sig")
    test_candidates.to_csv(test_report_path, index=False, encoding="utf-8-sig")
    visibility_candidates.to_csv(visibility_report_path, index=False, encoding="utf-8-sig")
    glare_candidates.to_csv(glare_report_path, index=False, encoding="utf-8-sig")

    contact_sheet_path = OUTPUT_DIR / "test_pattern_contact_sheet.jpg"
    create_contact_sheet(test_candidates, contact_sheet_path,
                         max_images=TEST_PATTERN_CANDIDATE_LIMIT)

    # Exclude confirmed blank/uniform and unreadable files.
    # Test-pattern candidates are excluded only when the config flag is True.
    remove_mask = (blank_mask | visibility_mask | glare_mask
                   | (test_mask if EXCLUDE_TEST_PATTERN_CANDIDATES else False))
    cleaned_df = quality_df.loc[~remove_mask].copy()

    cleaned_path = OUTPUT_DIR / "cleaned_image_metadata.csv"
    cleaned_df.to_csv(cleaned_path, index=False, encoding="utf-8-sig")

    cleaned_sample_sheet_path = OUTPUT_DIR / "cleaned_images_sample_contact_sheet.jpg"
    create_cleaned_sample_sheet(cleaned_df, cleaned_sample_sheet_path)

    print("\n================ QUALITY CHECK SUMMARY ================")
    print("Total images:", f"{len(quality_df):,}")
    print("\nQuality status:")
    print(quality_df["quality_status"].value_counts(dropna=False).to_string())
    print("\nTest-pattern candidates:", f"{len(test_candidates):,}")
    print("Visibility-unusable candidates:", f"{len(visibility_candidates):,}")
    print("Glare-unusable candidates:", f"{len(glare_candidates):,}")
    print("Cameras with test-pattern candidates:",
          test_candidates["camera_id"].nunique())
    print("Images excluded:", f"{int(remove_mask.sum()):,}")
    print("Images remaining:", f"{len(cleaned_df):,}")

    if quality_df["timestamp"].isna().all():
        print(
            "\n[NOTE] No timestamps were parsed from image filenames. "
            "This can happen if images were renamed to camera_00001.jpg. "
            "Do not invent timestamps; retain the original filename/metadata "
            "or provide a mapping file if temporal analysis is needed."
        )

    print("\nOutput files:")
    print("-", quality_report_path)
    print("-", blank_report_path)
    print("-", test_report_path)
    print("-", visibility_report_path)
    print("-", glare_report_path)
    print("-", cleaned_path)
    print("-", cleaned_sample_sheet_path)
    if not test_candidates.empty:
        print("-", contact_sheet_path)

    print(
        "\nOriginal images were not deleted or modified. "
        "Review the contact sheet before setting "
        "EXCLUDE_TEST_PATTERN_CANDIDATES = True."
    )


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"\n[ERROR] {exc}")
        sys.exit(1)
