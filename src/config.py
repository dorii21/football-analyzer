from dataclasses import dataclass

PITCH_LENGTH = 105.0
PITCH_WIDTH = 68.0

PERSON_CLASS = 0
BALL_CLASS = 32


@dataclass
class AnalysisConfig:
    model_path: str = "yolo11m.pt"  
    conf: float = 0.15  
    imgsz: int = 1280  
    device: str | None = None  
    frame_stride: int = 2  
    max_seconds: float | None = 30.0 
    min_box_height: int = 15  
    possession_distance_m: float = 2.5  
    min_possession_frames: int = 3  
    min_pass_length_m: float = 3.0  
    pitch_points_image: list | None = None  
    pitch_points_world: list | None = None  
    output_video: str | None = "output/annotated.mp4"
