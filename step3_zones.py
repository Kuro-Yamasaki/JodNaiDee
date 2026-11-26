import cv2
import numpy as np
from ultralytics import YOLO

model = YOLO("yolov8n.pt")

# ---------- ตั้งค่าโซนจอด ----------
# name     = ชื่อโซน
# capacity = จอดได้สูงสุดกี่คัน
# points   = มุมของโซน (ได้จาก pick_points.py) เรียงวนรอบรูป
# ค่าด้านล่างเป็นตัวอย่าง ให้แทนด้วยพิกัดจริงที่คลิกได้
ZONES = [
    {"name": "A", "capacity": 24, "points": [(34, 51),
(979, 62),
(980, 356),
(23, 341),
(32, 50),
]}
]

img = cv2.imread("3.png")

# ตรวจจับมอเตอร์ไซค์ (ใช้ค่า conf / imgsz ที่ลองแล้วได้ผลดีที่สุด)
result = model(img, classes=[3], conf=0.15,imgsz=1280, verbose=False)[0]
print("โมเดลเจอรถทั้งหมด", len(result.boxes), "คัน")

# เตรียมตัวนับของแต่ละโซน เริ่มที่ 0 เช่น {"A": 0, "B": 0}
counts = {zone["name"]: 0 for zone in ZONES}

for box in result.boxes:
    x1, y1, x2, y2 = box.xyxy[0].tolist()

    # จุดกึ่งกลางของกรอบ = ตำแหน่งของรถคันนี้
    cx = (x1 + x2) / 2
    cy = (y1 + y2) / 2
    print(f"  รถอยู่ที่ ({cx:.0f}, {cy:.0f})")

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

    polygon = np.array(zone["points"], dtype=np.int32)
    cv2.polylines(img, [polygon], isClosed=True, color=(255, 0, 0), thickness=2)
    x, y = zone["points"][0]
    cv2.putText(img, f"{zone['name']}: free {free}/{zone['capacity']}", (x + 5, y + 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)

cv2.imwrite("result_zones.jpg", img)
print("บันทึกรูปที่ result_zones.jpg แล้ว")
