import os

import cv2


def get_video_info(path: str) -> dict:
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise IOError(f"Cannot open video: {path}")
    info = {
        "fps": cap.get(cv2.CAP_PROP_FPS) or 25.0,
        "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        "frame_count": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
    }
    cap.release()
    return info


def read_frames(path: str, stride: int = 1, max_index: int | None = None):
    """Generator: Returns (frame_index, image) pairs for every stride-th frame."""
    cap = cv2.VideoCapture(path)
    idx = 0
    try:
        while True:
            if max_index is not None and idx >= max_index:
                break
            ok, frame = cap.read()
            if not ok:
                break
            if idx % stride == 0:
                yield idx, frame
            idx += 1
    finally:
        cap.release()


def create_writer(path: str, fps: float, width: int, height: int):
    """MP4 writer. Tries H.264 (avc1) first, which is also playable in browsers."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    for codec in ("avc1", "mp4v"):
        writer = cv2.VideoWriter(
            path, cv2.VideoWriter_fourcc(*codec), fps, (width, height)
        )
        if writer.isOpened():
            return writer, codec
        writer.release()
    raise IOError("Failed to create a video writer.")
