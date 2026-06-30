# Football Analysis System

End-to-end football (soccer) video analysis: detection → tracking → 2D pose →
limb-swap correction → 3D mesh recovery → event detection → tactical analytics.

## Pipeline overview

```
video input
  → [1] pitch & camera calibration   (homography, intrinsics/extrinsics)
  → [2] detection                    (RT-DETR: player / ball / referee)
  → [3] tracking + re-ID             (ByteTrack + CLIP embeddings)
  → [4] 2D pose estimation           (RTMPose, fine-tuned on football)
  → [5] temporal pose refinement     (limb-swap-aware smoothing)
  → [6] 3D mesh recovery             (CameraHMR + MotionBERT, SMPL-X)
  → [7] multi-view fusion            (triangulation, optional)
  → [8] event detection              (temporal transformer)
  → [9] tactical analytics           (heatmaps, pass networks)
  → [10] outputs                     (annotated video, dashboard)
```

## Repository layout

```
football_analysis/
├── src/
│   ├── config.py          # central paths, constants, dataclass configs
│   ├── detection/         # RT-DETR fine-tuning and inference
│   ├── tracking/          # ByteTrack / DeepSORT + CLIP re-ID
│   ├── pose/              # RTMPose 2D + limb-swap correction
│   ├── mesh3d/            # CameraHMR / MotionBERT / WHAM
│   ├── events/            # temporal transformer event detection
│   ├── analytics/         # heatmaps, pass networks (kloppy-compatible)
│   └── dashboard/         # Gradio web UI
├── data/
│   ├── raw/               # untouched source footage and labels
│   ├── processed/         # pre-processed frames, crops
│   └── annotations/       # converted label files
├── models/
│   ├── checkpoints/       # model weights (git-ignored)
│   └── configs/           # MMPose / MMDet config files
├── notebooks/             # exploratory notebooks
├── tests/                 # per-module acceptance tests
├── pyproject.toml
└── README.md
```

## Setup

```bash
# Install uv if not already present
curl -Ls https://astral.sh/uv/install.sh | sh

# Create virtual environment and install all dependencies
uv venv .venv
source .venv/bin/activate
uv pip install -e ".[dev]"

# (Optional) notebook extras
uv pip install -e ".[notebook]"
```

> **Note:** model weights are not tracked in git. See each module's `README.md`
> for download and fine-tuning instructions.

## Running tests

```bash
pytest
```

## Build phases

| Phase | Module | Status |
|-------|--------|--------|
| 0 | Repo scaffolding | ✅ done |
| 1 | Detection & tracking | ⬜ pending |
| 2 | 2D pose estimation | ⬜ pending |
| 3 | Limb-swap correction | ⬜ pending |
| 4 | 3D mesh recovery | ⬜ pending |
| 5 | Event detection | ⬜ pending |
| 6 | Tactical analytics & dashboard | ⬜ pending |
| 7 | Deployment | ⬜ pending |

## Conventions

- Type-hint all public functions.
- Use dataclasses for structured intermediate representations (`Detection`,
  `Track`, `PoseFrame`, `MeshFrame`, `Event`).
- Every stage is runnable in isolation via a serializable intermediate format
  (per-frame JSON or Parquet).
- Write acceptance tests per phase before starting the next.
- Keep model checkpoints out of git; document download steps in each module's
  README.
