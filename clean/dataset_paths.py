"""Paths for the CCTV dataset downloaded from the project root."""

from pathlib import Path, PureWindowsPath

PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_DIR / "data"
IMAGE_DIR = DATA_DIR / "images"
CAMERA_CSV = DATA_DIR / "cctv_info.csv"


def metadata_image_path(record: dict[str, str]) -> Path:
    """Resolve current and legacy metadata rows against the downloaded images."""
    stored_path = PureWindowsPath(record["file_path"])
    relative_path = PureWindowsPath("data/images")
    if stored_path.is_relative_to(relative_path):
        return IMAGE_DIR.joinpath(*stored_path.relative_to(relative_path).parts)
    return IMAGE_DIR / record["camera_id"] / (record.get("filename") or stored_path.name)
