# Pose module

RTMPose 2D keypoint estimation (17 COCO keypoints) on tracked player crops,
plus temporal limb-swap correction.

## Sub-modules (planned)

| File | Purpose |
|------|---------|
| `estimator.py` | RTMPose inference wrapper |
| `swap_corrector.py` | temporal L/R-swap detection and correction (Phase 3) |
| `types.py` | `PoseFrame` dataclass |

## Checkpoint download

```bash
# RTMPose-L pretrained on COCO
# https://github.com/open-mmlab/mmpose/tree/main/projects/rtmpose
# Place at: models/checkpoints/rtmpose_football.pth
# Config at: models/configs/rtmpose_l_8xb32_football.py
```

## Fine-tuning (Phase 2)

- Base: COCO/MPII pretrained RTMPose-L.
- Additional data: SoccerNet frames + synthetic SMPL-X-rendered poses for
  tackles, dives, and headers.
- Custom loss: penalise left/right joint flips during training.

## Limb-swap correction (Phase 3)

Temporal smoothing with:
- Bone-length / symmetry consistency constraints.
- Single-frame L/R flip rejection (physically implausible at video frame rate).
- Confidence-weighted interpolation across low-confidence frames.

## Acceptance tests

- Phase 2: qualitative review of pose overlays on curated hard frames.
- Phase 3: measured swap-correction rate on a labeled validation clip.

Run: `pytest tests/pose/`
