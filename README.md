# Bangkok Clean CCTV · YOLO26s V4

ชุดนี้รวมภาพ CCTV ที่ clean แล้ว **60,740 ภาพจาก 100 กล้อง** กับ **V4 เดิม** สำหรับ predict บนเครื่อง

- ภาพอยู่ใน data/images/<รหัสกล้อง>/ โดยใช้ชื่อไฟล์ต้นทาง
- [cleaned_image_metadata.csv](cctv_quality_output/cleaned_image_metadata.csv) ระบุรหัสกล้อง เวลาถ่าย และชื่อไฟล์ คอลัมน์ file_path อ้างจากโฟลเดอร์หลักที่แตก ZIP แล้ว
- [v4_best.pt](v4_best.pt) เป็น weights V4 เดิม Notebook ใช้ confidence 0.25, ขนาดภาพ 640 และ IoU 0.70 ตามการตั้งค่าของโปรเจกต์

## รันใน VS Code

1. แตก ZIP แล้วเปิดโฟลเดอร์ Bangkok_Clean_Data_V4_Predict ใน VS Code ติดตั้งส่วนขยาย Python และ Jupyter
2. ใช้ Python 3.12 สร้าง .venv และติดตั้ง requirements.txt ตามคำสั่งด้านล่าง
3. เปิด [predict_v4_local.ipynb](predict_v4_local.ipynb) แล้วเลือก **Select Kernel → Python Environments → .venv**
4. กด **Run All** เพื่อทำนายภาพจากกล้อง 11 ที่อยู่ใน ZIP หรือแก้ IMAGE_FOLDER ในเซลล์แรกให้ชี้ไปยังกล้องอื่นหรือโฟลเดอร์ภาพของคุณ

Notebook เลือกเฉพาะคู่รหัสกล้องและชื่อไฟล์ที่อยู่ใน cleaned_image_metadata.csv ถ้าใช้ภาพต้นฉบับที่มีภาพก่อน clean ปนอยู่ ให้ตั้ง IMAGE_FOLDER เป็นโฟลเดอร์หลักที่มีโฟลเดอร์รหัสกล้อง หรือเจาะจงโฟลเดอร์กล้อง เช่น data/images/11 โครงสร้างชื่อกล้องและไฟล์ต้องตรงกับ CSV ถ้ารูปในรายการหายบางไฟล์ Notebook จะแจ้งจำนวนที่หาไม่เจอแล้วประมวลผลเฉพาะไฟล์ที่พบ

macOS / Linux

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

Windows PowerShell

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## ผลจาก Notebook

Notebook ใช้ CPU และแสดงตัวอย่างภาพพร้อมกรอบสูงสุด 6 ภาพ ผลของแต่ละรอบอยู่ในโฟลเดอร์แยกใต้ predict_output/

- annotated/ มีภาพพร้อมกรอบ ชื่อคลาส และ confidence ของแต่ละกรอบ
- counts.csv มีหนึ่งแถวต่อภาพ พร้อมจำนวน car, pickup, motorcycle, bus, truck และยอดรวม

หากรันผ่าน Terminal และต้องการใช้รายการภาพ clean ให้เพิ่ม --cleaned-metadata ตามตัวอย่าง บน Windows ให้ใช้ Python ของ .venv ตามคำสั่งด้านบน

```bash
.venv/bin/python predict.py "data/images/11" --cleaned-metadata "cctv_quality_output/cleaned_image_metadata.csv"
```

## Insight Analysis
แยกต่างหากใน Folder `Insight` ใน Folder จะ Python Script เพื่อใช้วิเคราะห์ , IPYNB Notebook สำหรับควบคุมลำดับการทำงาน และ CSV ของไฟล์ที่ทำการวิเคราห์มาแล้ว อ่านต่อใน MD ภายใน Folder