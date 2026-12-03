import os
import time
from datetime import datetime, timezone

import cv2
import numpy as np
from dotenv import load_dotenv
from supabase import create_client
from ultralytics import YOLO

# ---------- ตั้งค่า ----------
SOURCE = "t4.jpg"     # คลิปวิดีโอ / รูป (.jpg .png) / 0 = webcam / "rtsp://..." = กล้อง Tapo
UPDATE_EVERY = 10          # ส่งข้อมูลขึ้น Supabase ทุกกี่วินาที
WIDTH = 1280               # ต้องตรงกับ pick_points.py

# id ต้องตรงกับคอลัมน์ id (ตัวเลข) ของแถวในตาราง parking_zones
ZONES = [
    {"id": 1, "capacity": 50, "points": [(4, 75),
(545, 18),
(954, 44),
(1266, 102),
(1255, 680),
(9, 702),
(3, 76)]},
]

# ---------- เชื่อมต่อ ----------
load_dotenv()  
supabase = create_client(os.environ["SUPABASE_URL"], os.environ["SUPABASE_SECRET_KEY"])
model = YOLO("yolov8n.pt")


def count_zones(frame):
    """นับรถในแต่ละโซนจาก 1 ภาพ คืนค่า (dict จำนวนรถ, ภาพที่วาดผลแล้ว)"""
    scale = WIDTH / frame.shape[1]
    img = cv2.resize(frame, (WIDTH, int(frame.shape[0] * scale)))

    result = model(frame, classes=[3], conf=0.15, iou=0.6, imgsz=1920, verbose=False)[0]
    counts = {zone["id"]: 0 for zone in ZONES}

    for box in result.boxes:
        x1, y1, x2, y2 = [v * scale for v in box.xyxy[0].tolist()]
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        for zone in ZONES:
            polygon = np.array(zone["points"], dtype=np.int32)
            if cv2.pointPolygonTest(polygon, (cx, cy), False) >= 0:
                counts[zone["id"]] += 1
                break
        cv2.circle(img, (int(cx), int(cy)), 4, (0, 0, 255), -1)

    for zone in ZONES:
        polygon = np.array(zone["points"], dtype=np.int32)
        cv2.polylines(img, [polygon], isClosed=True, color=(255, 0, 0), thickness=2)

    return counts, img


def send_to_supabase(counts):
    """อัปเดตแถวของแต่ละโซนในตาราง parking_zones"""
    now = datetime.now(timezone.utc).isoformat()
    for zone in ZONES:
        occupied = counts[zone["id"]]
        free = max(zone["capacity"] - occupied, 0)
        try:
            response = (
                supabase.table("parking_zones")
                # ตารางไม่มีคอลัมน์ free: แอปคำนวณเองจาก capacity - occupied
                .update({"occupied": occupied, "updated_at": now})
                .eq("id", zone["id"])
                .execute()
            )
            if not response.data:
                # update สำเร็จแต่ไม่มีแถวไหนเปลี่ยน = หา id นี้ในตารางไม่เจอ
                print(f"ไม่พบโซน id '{zone['id']}' ในตาราง ตรวจดูว่าสะกดตรงกันไหม")
            else:
                print(f"[{time.strftime('%H:%M:%S')}] {zone['id']}: จอด {occupied} ว่าง {free}")
        except Exception as e:
            # เน็ตหลุด / key ผิด: แจ้งแล้วทำงานต่อ ไม่ให้โปรแกรมพัง
            print("ส่งข้อมูลไม่สำเร็จ:", e)


# ---------- กรณีเป็นรูปนิ่ง: ทำครั้งเดียวแล้วจบ ----------
if isinstance(SOURCE, str) and SOURCE.lower().endswith((".jpg", ".jpeg", ".png")):
    counts, img = count_zones(cv2.imread(SOURCE))
    send_to_supabase(counts)
    cv2.imwrite("result_step4.jpg", img)
    raise SystemExit

# ---------- กรณีวิดีโอ / กล้อง: วนทำงานไปเรื่อย ๆ ----------
is_file = isinstance(SOURCE, str) and not SOURCE.startswith("rtsp")
cap = cv2.VideoCapture(SOURCE)
fps = cap.get(cv2.CAP_PROP_FPS) or 15
delay = int(1000 / fps) if is_file else 1   # คลิป: เล่นด้วยความเร็วจริง
last_update = 0

while True:
    ok, frame = cap.read()
    if not ok:
        if is_file:
            print("คลิปจบแล้ว")
            break
        # กล้องหลุด: รอ 3 วินาทีแล้วต่อใหม่
        print("กล้องหลุด กำลังเชื่อมต่อใหม่...")
        cap.release()
        time.sleep(3)
        cap = cv2.VideoCapture(SOURCE)
        continue

    # ตรวจจับ + ส่งข้อมูล แค่ทุก UPDATE_EVERY วินาที (ไม่ใช่ทุกเฟรม ประหยัดเครื่อง)
    if time.time() - last_update >= UPDATE_EVERY:
        counts, img = count_zones(frame)
        send_to_supabase(counts)
        cv2.imshow("JodNaiDee", img)
        last_update = time.time()

    # กด q เพื่อออก
    if cv2.waitKey(delay) == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()