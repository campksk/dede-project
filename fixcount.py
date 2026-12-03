from pathlib import Path
import pandas as pd

latest_csv = sorted(Path("predict_output").glob("run_*/counts.csv"))[-1]
meta_df = pd.read_csv(
    "cctv_quality_output/cleaned_image_metadata.csv",
    usecols=["filename", "camera_id", "timestamp"],
)

df = pd.read_csv(latest_csv)
df = df.drop(columns=["camera_id", "timestamp"], errors="ignore")
df["_filename"] = df["image"].map(lambda p: Path(p).name)
df = df.merge(meta_df, left_on="_filename", right_on="filename", how="left").drop(
    columns=["_filename", "filename"]
)

cols = ["image", "annotated_image", "camera_id", "timestamp", "car", "pickup", "motorcycle", "bus", "truck", "total"]
df[cols].to_csv(latest_csv, index=False, encoding="utf-8-sig")
print("อัปเดตสำเร็จ:", latest_csv)
print(df[cols].head().to_string(index=False))