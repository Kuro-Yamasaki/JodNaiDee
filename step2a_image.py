import cv2
from ultralytics import YOLO

# 1) โหลดโมเดล YOLO สำเร็จรูป (ครั้งแรกจะดาวน์โหลดไฟล์ให้อัตโนมัติ ~6 MB)
model = YOLO("yolov8x.pt")

# 2) ให้โมเดลตรวจรูป
#    classes=[3] = เอาเฉพาะมอเตอร์ไซค์ (คลาสที่ 3 ในชุด COCO)
#    conf=0.3    = มั่นใจอย่างน้อย 30% ถึงจะนับ
result = model(original, classes=[3], conf=0.15, iou=0.6, imgsz=1920, verbose=False)[0]

# 3) model() คืนค่าเป็นลิสต์ (1 รูป = 1 ผลลัพธ์) เลยหยิบตัวแรก
result = results[0]

# 4) result.boxes = กรอบที่เจอทั้งหมด จำนวนกรอบ = จำนวนรถ
count = len(result.boxes)
print("เจอมอเตอร์ไซค์", count, "คัน")

# 5) ดูรายละเอียดแต่ละคัน: พิกัดกรอบ และความมั่นใจ
for box in result.boxes:
    x1, y1, x2, y2 = box.xyxy[0].tolist()
    confidence = float(box.conf[0])
    print(f"  กรอบ ({x1:.0f}, {y1:.0f}) ถึง ({x2:.0f}, {y2:.0f})  มั่นใจ {confidence:.0%}")

# 6) วาดกรอบลงรูป แล้วบันทึกเป็นไฟล์ใหม่
annotated = result.plot()
cv2.imwrite("result.jpg", annotated)
print("บันทึกรูปผลลัพธ์ที่ result.jpg แล้ว")
