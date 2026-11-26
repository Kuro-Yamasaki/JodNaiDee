import cv2
from ultralytics import YOLO

model = YOLO("yolo11n.pt")

# เปลี่ยนเป็น 0 ถ้าจะใช้ webcam หรือใส่ rtsp://... เมื่อมีกล้อง Tapo แล้ว
cap = cv2.VideoCapture("parking.mp4")

while True:
    # อ่านภาพทีละเฟรม ถ้าอ่านไม่ได้ (คลิปจบ) ให้หยุด
    ok, frame = cap.read()
    if not ok:
        break

    # ตรวจเฟรมนี้ เหมือนตอนตรวจรูปนิ่ง (verbose=False = ไม่ต้อง print ทุกเฟรม)
    result = model(frame, classes=[3], conf=0.3, verbose=False)[0]
    count = len(result.boxes)

    # วาดกรอบ + เขียนจำนวนรถมุมซ้ายบน
    # (cv2.putText เขียนภาษาไทยไม่ได้ เลยใช้ภาษาอังกฤษ)
    annotated = result.plot()
    cv2.putText(annotated, f"Motorcycles: {count}", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)

    cv2.imshow("JodNaiDee", annotated)

    # กด q เพื่อออก
    if cv2.waitKey(1) == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
