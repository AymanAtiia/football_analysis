"""Central configuration: paths, model checkpoints, and domain constants."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

# ---------------------------------------------------------------------------
# Repository root — everything is relative to this so the package is portable.
# ---------------------------------------------------------------------------
REPO_ROOT: Path = Path(__file__).resolve().parent.parent

# ---------------------------------------------------------------------------
# Directory layout
# ---------------------------------------------------------------------------
DATA_DIR: Path = REPO_ROOT / "data"
RAW_DIR: Path = DATA_DIR / "raw"
PROCESSED_DIR: Path = DATA_DIR / "processed"
ANNOTATIONS_DIR: Path = DATA_DIR / "annotations"

MODELS_DIR: Path = REPO_ROOT / "models"
CHECKPOINTS_DIR: Path = MODELS_DIR / "checkpoints"
MODEL_CONFIGS_DIR: Path = MODELS_DIR / "configs"

NOTEBOOKS_DIR: Path = REPO_ROOT / "notebooks"

# ---------------------------------------------------------------------------
# Pitch / domain constants
# ---------------------------------------------------------------------------
PITCH_LENGTH_M: float = 105.0  # FIFA standard
PITCH_WIDTH_M: float = 68.0

# COCO 17-keypoint skeleton — used throughout pose + mesh3d modules.
COCO_KEYPOINT_NAMES: list[str] = [
    "nose",
    "left_eye",
    "right_eye",
    "left_ear",
    "right_ear",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
]

# Paired (left, right) keypoint indices for limb-swap detection.
LR_PAIRS: list[tuple[int, int]] = [
    (1, 2),   # eye
    (3, 4),   # ear
    (5, 6),   # shoulder
    (7, 8),   # elbow
    (9, 10),  # wrist
    (11, 12), # hip
    (13, 14), # knee
    (15, 16), # ankle
]

# Detection classes
DETECTION_CLASSES: dict[int, str] = {0: "player", 1: "ball", 2: "referee"}

# ---------------------------------------------------------------------------
# Model checkpoint paths (relative to CHECKPOINTS_DIR).
# These files are NOT tracked in git — see each module's README for download
# and fine-tuning instructions.
# ---------------------------------------------------------------------------

@dataclass
class DetectionConfig:
    weights: Path = CHECKPOINTS_DIR / "rtdetr_football.pt"
    # Confidence thresholds per class
    conf_player: float = 0.4
    conf_ball: float = 0.3
    conf_referee: float = 0.4
    img_size: int = 640


@dataclass
class TrackingConfig:
    # ByteTrack
    track_high_thresh: float = 0.5
    track_low_thresh: float = 0.1
    new_track_thresh: float = 0.6
    track_buffer: int = 30
    match_thresh: float = 0.8
    # CLIP re-ID
    clip_model: str = "ViT-B/32"
    reid_weights: Path = CHECKPOINTS_DIR / "clip_reid_football.pt"
    reid_cosine_thresh: float = 0.6


@dataclass
class PoseConfig:
    weights: Path = CHECKPOINTS_DIR / "rtmpose_football.pth"
    config_file: Path = MODEL_CONFIGS_DIR / "rtmpose_l_8xb32_football.py"
    input_size: tuple[int, int] = field(default_factory=lambda: (256, 192))
    keypoint_conf_thresh: float = 0.3
    # Temporal smoothing window (frames) for limb-swap correction
    smoothing_window: int = 5


@dataclass
class Mesh3DConfig:
    camerahmr_weights: Path = CHECKPOINTS_DIR / "camerahmr.pt"
    motionbert_weights: Path = CHECKPOINTS_DIR / "motionbert.bin"
    wham_weights: Path = CHECKPOINTS_DIR / "wham_release.pt"
    smpl_model_dir: Path = CHECKPOINTS_DIR / "smpl"


@dataclass
class EventConfig:
    weights: Path = CHECKPOINTS_DIR / "event_transformer.pt"
    sequence_len: int = 64   # frames fed into temporal transformer
    stride: int = 8
    event_classes: list[str] = field(
        default_factory=lambda: ["pass", "shot", "tackle", "foul", "offside"]
    )


@dataclass
class AnalyticsConfig:
    heatmap_resolution: tuple[int, int] = field(default_factory=lambda: (105, 68))
    kloppy_provider: str = "tracab"


@dataclass
class PipelineConfig:
    detection: DetectionConfig = field(default_factory=DetectionConfig)
    tracking: TrackingConfig = field(default_factory=TrackingConfig)
    pose: PoseConfig = field(default_factory=PoseConfig)
    mesh3d: Mesh3DConfig = field(default_factory=Mesh3DConfig)
    events: EventConfig = field(default_factory=EventConfig)
    analytics: AnalyticsConfig = field(default_factory=AnalyticsConfig)
    device: str = "cuda"
    video_fps: float = 25.0


# Convenience singleton — import and use directly in modules.
DEFAULT_CONFIG = PipelineConfig()
