# Mesh3D module

Camera-aware 3D human mesh recovery outputting SMPL-X parameters per player
per frame.

## Models

| Model | Role |
|-------|------|
| CameraHMR | Primary — camera-aware mesh recovery conditioned on calibration |
| MotionBERT | Temporal 2D-to-3D lifting and occlusion in-filling |
| WHAM | Fallback for footage with low calibration confidence |

## Checkpoint download

```bash
# CameraHMR: https://github.com/pixelite1201/agora_evaluation (see paper)
# Place at: models/checkpoints/camerahmr.pt

# MotionBERT: https://github.com/Walter0807/MotionBERT
# Place at: models/checkpoints/motionbert.bin

# WHAM: https://github.com/yohanshin/WHAM
# Place at: models/checkpoints/wham_release.pt

# SMPL-X body model: https://smpl-x.is.tue.mpg.de/
# Place at: models/checkpoints/smpl/
```

## Multi-view triangulation (optional)

When 2+ synced cameras are available, triangulation runs as a pre-step before
mesh recovery to reduce depth ambiguity and limb-swap errors.

## Acceptance test (Phase 4)

Visually plausible SMPL-X mesh overlays on broadcast footage; depth ordering
consistent with camera geometry.

Run: `pytest tests/mesh3d/`
