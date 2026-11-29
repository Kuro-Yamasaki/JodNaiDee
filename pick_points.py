import cv2

# เครื่องมือช่วยหาพิกัดโซน: คลิกมุมของโซนบนรูปทีละจุด
# โปรแกรมจะ print พิกัดออกมาให้ก๊อปไปใส่ใน step3_zones.py
# กดปุ่มใดก็ได้เพื่อปิด

img = cv2.imread("t4.jpg")

# ย่อรูปให้กว้าง 1280 px (ต้องเป็นค่าเดียวกับใน step3_zones.py)
WIDTH = 1280
img = cv2.resize(img, (WIDTH, int(img.shape[0] * WIDTH / img.shape[1])))

points = []


def on_click(event, x, y, flags, param):
    # ทำงานเมื่อคลิกซ้าย
    if event == cv2.EVENT_LBUTTONDOWN:
        points.append((x, y))
        print(f"({x}, {y}),")

        # วาดจุด และลากเส้นต่อจากจุดก่อนหน้า จะได้เห็นรูปโซน
        cv2.circle(img, (x, y), 5, (0, 0, 255), -1)
        if len(points) > 1:
            cv2.line(img, points[-2], points[-1], (0, 0, 255), 2)
        cv2.imshow("pick points", img)


cv2.imshow("pick points", img)
cv2.setMouseCallback("pick points", on_click)
cv2.waitKey(0)
cv2.destroyAllWindows()