import cv2
import numpy as np
from ultralytics import YOLO
import os
from dotenv import load_dotenv
from supabase import create_client

load_dotenv()
supabase = create_client(os.getenv("SUPABASE_URL"), os.getenv("SUPABASE_SECRET_KEY"))

model = YOLO("yolov8n.pt")

# ---------- ตั้งค่าโซนจอด ----------
# name     = ชื่อโซน
# capacity = จอดได้สูงสุดกี่คัน
# points   = มุมของโซน (ได้จาก pick_points.py) เรียงวนรอบรูป
# ค่าด้านล่างเป็นตัวอย่าง ให้แทนด้วยพิกัดจริงที่คลิกได้
ZONES = [
    {"name": "A", "db_id": 1, "capacity": 50, "points": [(3, 83),
(547, 19),
(1270, 144),
(487, 715),
(0, 89)]},
]
    

original = cv2.imread("t4.jpg")

# รูปสำหรับวาดผล: ย่อให้กว้าง 1280 px (ต้องเป็นค่าเดียวกับใน pick_points.py)
# พิกัดโซนจะได้ตรงกัน ไม่ว่ารูปต้นฉบับจะใหญ่แค่ไหน
WIDTH = 1280
scale = WIDTH / original.shape[1]
img = cv2.resize(original, (WIDTH, int(original.shape[0] * scale)))

# ตรวจจับบน "รูปต้นฉบับ" ที่ความละเอียดสูง จะเห็นรถคันเล็กที่อยู่ไกลได้ดีขึ้น
# conf = ความมั่นใจขั้นต่ำ
# iou  = ยิ่งต่ำยิ่งรวมกรอบที่ซ้อนกัน (ต่ำไปจะรวมรถที่จอดชิดกันจนหาย)
# imgsz = ความละเอียดที่ให้โมเดลดู (สูง = เห็นของเล็กดีขึ้น แต่ช้าลง)
result = model(original, classes=[3], conf=0.15, iou=0.6, imgsz=1920, verbose=False)[0]

# เตรียมตัวนับของแต่ละโซน เริ่มที่ 0 เช่น {"A": 0, "B": 0}
counts = {zone["name"]: 0 for zone in ZONES}

for box in result.boxes:
    # พิกัดที่ได้เป็นของรูปต้นฉบับ ต้องคูณ scale ให้ตรงกับรูปที่ย่อแล้ว
    x1, y1, x2, y2 = [v * scale for v in box.xyxy[0].tolist()]

    # จุดกึ่งกลางของกรอบ = ตำแหน่งของรถคันนี้
    cx = (x1 + x2) / 2
    cy = (y1 + y2) / 2

    # เช็กว่าจุดกึ่งกลางอยู่ในโซนไหน
    for zone in ZONES:
        polygon = np.array(zone["points"], dtype=np.int32)
        # pointPolygonTest: ได้ค่า >= 0 แปลว่าอยู่ในโซนหรืออยู่บนขอบ
        if cv2.pointPolygonTest(polygon, (cx, cy), False) >= 0:
            counts[zone["name"]] += 1
            break  # รถ 1 คันนับแค่ 1 โซน

    # วาดจุดแดงตรงกลางรถ และกรอบสีเขียว
    cv2.circle(img, (int(cx), int(cy)), 4, (0, 0, 255), -1)
    cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 1)

# สรุปผลแต่ละโซน และวาดโซนลงรูป
for zone in ZONES:
    occupied = counts[zone["name"]]
    free = max(zone["capacity"] - occupied, 0)  # กันค่าติดลบ กรณีนับเกินความจุ
    print(f"โซน {zone['name']}: จอดอยู่ {occupied} คัน ว่าง {free} ที่ (จุได้ {zone['capacity']})")
        # ส่งผลขึ้น Supabase
    supabase.table("parking_zones").update({
        "occupied": occupied,
        "capacity": zone["capacity"],
        "updated_at": "now()",
    }).eq("id", zone["db_id"]).execute()
    print(f"  -> อัปเดต Supabase แล้ว (id={zone['db_id']})")

    polygon = np.array(zone["points"], dtype=np.int32)
    cv2.polylines(img, [polygon], isClosed=True, color=(255, 0, 0), thickness=2)
    x, y = zone["points"][0]
    cv2.putText(img, f"{zone['name']}: free {free}/{zone['capacity']}", (x + 5, y + 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)

cv2.imwrite("result_zones.jpg", img)
print("บันทึกรูปที่ result_zones.jpg แล้ว")