import os
import glob
import zipfile
import gdown

FOLDER_URL = "https://drive.google.com/drive/folders/1k2-KxXe4wbDmFGcGXI-pK7TdSXjBHTni"
DATA_DIR = "data"
IMAGE_DIR = os.path.join(DATA_DIR, "images")

os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(IMAGE_DIR, exist_ok=True)

# 1. โหลดไฟล์ทั้งหมดในโฟลเดอร์ Google Drive ลงมาที่ data/
gdown.download_folder(url=FOLDER_URL, output=DATA_DIR, quiet=False, use_cookies=False)

# 2. แตกไฟล์ .zip ทุกไฟล์ที่โหลดมาอัตโนมัติ
for zip_path in glob.glob(os.path.join(DATA_DIR, "*.zip")):
    print(f"[กำลังแตกไฟล์] {zip_path} ...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(IMAGE_DIR)
    print(f"[เสร็จสิ้น] {os.path.basename(zip_path)}")