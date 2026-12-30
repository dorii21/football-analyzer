import os
import sys

import cv2
from ultralytics import YOLO

video = sys.argv[1] if len(sys.argv) > 1 else "data/videos/match.mp4"
cap = cv2.VideoCapture(video)
cap.set(cv2.CAP_PROP_POS_FRAMES, 50)
ok, frame = cap.read()
cap.release()
if not ok:
    sys.exit(f"Failed to read frame: {video}")

model = YOLO("yolo11l.pt")
result = model(frame, classes=[0, 32], imgsz=1408, conf=0.15)[0]

names = result.names
for box in result.boxes:
    print(
        f"{names[int(box.cls)]:12s} conf={float(box.conf):.2f} bbox={box.xyxy[0].tolist()}"
    )

annotated = result.plot()
os.makedirs("output", exist_ok=True)
cv2.imwrite("output/first_detection.jpg", annotated)
print("Saved: output/first_detection.jpg")
