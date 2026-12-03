"""Run the original Bangkok YOLO26s V4 checkpoint on local images."""

from __future__ import annotations

import argparse
import csv
import os
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

WEIGHTS = Path(__file__).resolve().with_name("v4_best.pt")
CLASSES = ("car", "pickup", "motorcycle", "bus", "truck")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
CSV_FIELDS = ("image", "annotated_image", *CLASSES, "total")
BATCH_SIZE = 1024


def find_images(source: Path) -> tuple[Path, list[Path]]:
    if source.is_file():
        if source.suffix.lower() not in IMAGE_EXTENSIONS:
            raise ValueError(f"Unsupported image format: {source}")
        return source.parent, [source]
    if not source.is_dir():
        raise FileNotFoundError(f"Image or folder not found: {source}")

    images = sorted(
        (path for path in source.rglob("*")
         if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS),
        key=lambda path: path.relative_to(source).as_posix(),
    )
    if not images:
        raise ValueError(f"No JPG, JPEG, PNG or WebP images found in {source}")
    return source, images


def find_cleaned_images(source: Path, metadata: Path) -> tuple[Path, list[Path]]:
    """Select listed files under a CCTV root or a single camera folder."""
    if not source.is_dir():
        raise NotADirectoryError(f"Select the CCTV image folder or one camera folder: {source}")

    by_camera: dict[str, set[str]] = defaultdict(set)
    with metadata.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not {"camera_id", "filename"} <= set(reader.fieldnames or ()):
            raise ValueError(f"Cleaned metadata needs camera_id and filename columns: {metadata}")
        for row in reader:
            camera, filename = row["camera_id"], row["filename"]
            if (not camera or not camera.isascii() or not camera.isdecimal()
                    or not filename or "/" in filename or "\\" in filename
                    or Path(filename).suffix.lower() not in IMAGE_EXTENSIONS):
                raise ValueError(f"Invalid camera_id or filename in {metadata}, row {reader.line_num}")
            by_camera[camera].add(filename)

    # Rebuild local paths so the CSV's file_path does not point to a teammate's machine.
    if source.name in by_camera:
        candidates = [source / filename for filename in by_camera[source.name]]
    else:
        candidates = [source / camera / filename
                      for camera, filenames in by_camera.items() for filename in filenames]
    images = sorted(path for path in candidates if path.is_file())
    if not images:
        raise ValueError(f"No images listed in {metadata.name} were found in {source}")
    print(f"Cleaned metadata: {len(images):,}/{len(candidates):,} listed images found", flush=True)
    missing = len(candidates) - len(images)
    if missing:
        print(f"Warning: {missing:,} listed image(s) are missing from the selected folder.", flush=True)
    return source, images


def predict_images(
    source: Path, output: Path, device: str, *, cleaned_metadata: Path | None = None,
) -> None:
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Output already exists. Choose a new --output path: {output}")
    if cleaned_metadata is None:
        root, images = find_images(source)
    else:
        root, images = find_cleaned_images(source, cleaned_metadata)
    if not WEIGHTS.is_file():
        raise FileNotFoundError(f"Keep v4_best.pt beside predict.py: {WEIGHTS}")

    os.environ.setdefault("YOLO_OFFLINE", "true")
    if device == "mps":
        os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    from PIL import Image
    from ultralytics import YOLO

    detector = YOLO(str(WEIGHTS))
    if detector.names != dict(enumerate(CLASSES)):
        raise ValueError(f"Unexpected class order in {WEIGHTS.name}: {detector.names}")

    output.parent.mkdir(parents=True, exist_ok=True)
    print(f"V4: {len(images)} image(s), device={device}, confidence=0.25", flush=True)
    with TemporaryDirectory(prefix=".v4-predict-", dir=output.parent) as temporary:
        stage = Path(temporary) / "results"
        stage.mkdir()
        with (stage / "counts.csv").open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
            writer.writeheader()
            for start in range(0, len(images), BATCH_SIZE):
                batch = images[start:start + BATCH_SIZE]
                predictions = detector.predict(
                    source=[str(path) for path in batch],
                    imgsz=640,
                    conf=0.25,
                    iou=0.70,
                    max_det=300,
                    batch=BATCH_SIZE,
                    device=device,
                    stream=True,
                    save=False,
                    verbose=False,
                )
                for path, result in zip(batch, predictions, strict=True):
                    if Path(result.path) != path or result.boxes is None:
                        raise RuntimeError(f"Prediction did not match the input image: {path}")

                    relative = path.relative_to(root)
                    annotated = Path("annotated") / relative
                    target = stage / annotated
                    target.parent.mkdir(parents=True, exist_ok=True)
                    rendered_bgr = result.plot(line_width=1, font_size=0.35, conf=True)
                    Image.fromarray(rendered_bgr[..., ::-1]).save(target)

                    counts = Counter(result.boxes.cls.int().cpu().tolist())
                    writer.writerow({
                        "image": relative.as_posix(),
                        "annotated_image": annotated.as_posix(),
                        **{name: counts[index] for index, name in enumerate(CLASSES)},
                        "total": counts.total(),
                    })

                done = start + len(batch)
                if done == len(images) or done % 80 == 0:
                    print(f"Processed {done}/{len(images)}", flush=True)

        if output.exists() or output.is_symlink():
            raise FileExistsError(f"Output already exists. Choose a new --output path: {output}")
        stage.rename(output)

    print(f"Annotated images: {output / 'annotated'}")
    print(f"Vehicle counts:   {output / 'counts.csv'}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Bangkok YOLO26s V4 and save annotated images and per-image vehicle counts."
    )
    parser.add_argument("source", type=Path, help="Image file or folder of images (searched recursively)")
    parser.add_argument("--output", type=Path, default=Path("predict_output"), help="New output folder")
    parser.add_argument("--device", default="cpu", help="cpu (default), mps, or a CUDA GPU index like 0")
    parser.add_argument("--cleaned-metadata", type=Path, help="Only use images listed in this CSV")
    args = parser.parse_args()
    try:
        metadata = args.cleaned_metadata.expanduser().absolute() if args.cleaned_metadata else None
        predict_images(
            args.source.expanduser().absolute(),
            args.output.expanduser().absolute(),
            args.device,
            cleaned_metadata=metadata,
        )
    except ModuleNotFoundError as error:
        parser.exit(1, f"{error}. Run: python -m pip install -r requirements.txt\n")
    except (OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f"Prediction failed: {error}\n")


if __name__ == "__main__":
    main()
