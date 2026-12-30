import numpy as np
from ultralytics import YOLO

from .config import BALL_CLASS, PERSON_CLASS


class PlayerBallTracker:
    def __init__(
        self, model_path: str, conf: float = 0.15, imgsz: int = 1280, device=None
    ):
        self.model = YOLO(model_path)
        self.conf = conf
        self.imgsz = imgsz
        self.device = device
        self.ball_model = YOLO(model_path)

    def _track(self, frame):
        """Processing a single frame.

        Return: (players, ball)
          players: [{"track_id": int, "bbox": [x1, y1, x2, y2], "conf": float}, ...]
          ball:    {"bbox": [...], "conf": float} or None
        """
        results = self.model.track(
            frame,
            persist=True,
            tracker="bytetrack.yaml",
            classes=[PERSON_CLASS, BALL_CLASS],
            conf=self.conf,
            imgsz=self.imgsz,
            device=self.device,
            verbose=False,
        )
        r = results[0]
        players, ball = [], None
        if r.boxes is None or len(r.boxes) == 0:
            return players, ball

        xyxy = r.boxes.xyxy.cpu().numpy()
        classes = r.boxes.cls.cpu().numpy().astype(int)
        confs = r.boxes.conf.cpu().numpy()
        if r.boxes.id is not None:
            ids = r.boxes.id.cpu().numpy().astype(int)
        else:
            ids = np.full(len(classes), -1)

        best_ball_conf = 0.0
        for box, cls, conf, tid in zip(xyxy, classes, confs, ids):
            if cls == PERSON_CLASS and tid >= 0:
                players.append(
                    {"track_id": int(tid), "bbox": box.tolist(), "conf": float(conf)}
                )
            elif cls == BALL_CLASS and conf > best_ball_conf:
                best_ball_conf = float(conf)
                ball = {"bbox": box.tolist(), "conf": float(conf)}
        return players, ball

    def update(self, frame):
        players, _ = self._track(frame)
        r = self.ball_model.predict(
            frame, classes=[BALL_CLASS], conf=0.05,
            imgsz=self.imgsz, device=self.device, verbose=False,
        )[0]
        ball = None
        if len(r.boxes) > 0:
            best = int(r.boxes.conf.argmax())
            ball = {"bbox": r.boxes.xyxy[best].tolist(), "conf": float(r.boxes.conf[best])}
        return players, ball