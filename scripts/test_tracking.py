import sys

import cv2

sys.path.insert(0, ".")
from src.tracker import PlayerBallTracker

video = sys.argv[1] if len(sys.argv) > 1 else "data/videos/match.mp4"
tracker = PlayerBallTracker("yolo11l.pt", conf=0.1, imgsz=1600)
cap = cv2.VideoCapture(video)
while True:
    ok, frame = cap.read()
    if not ok:
        break
    players, ball = tracker.update(frame)
    for p in players:
        x1, y1, x2, y2 = map(int, p["bbox"])
        cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 200, 0), 2)
        cv2.putText(
            frame,
            str(p["track_id"]),
            (x1, y1 - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 200, 0),
            2,
        )
    if ball:
        x1, y1, x2, y2 = map(int, ball["bbox"])
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
    cv2.imshow("Tracking", cv2.resize(frame, None, fx=0.6, fy=0.6))
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break
cap.release()
cv2.destroyAllWindows()
