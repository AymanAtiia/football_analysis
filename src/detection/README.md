# Detection module

RT-DETR fine-tuned to detect **player**, **ball**, and **referee** in football footage.

## Classes

| ID | Label |
|----|-------|
| 0 | player |
| 1 | ball |
| 2 | referee |

## Checkpoint download

```bash
# SoccerNet pre-trained RT-DETR weights (to be fine-tuned)
# See: https://github.com/SoccerNet/sn-tracking
mkdir -p models/checkpoints
# Place fine-tuned weights at: models/checkpoints/rtdetr_football.pt
```

## Fine-tuning

1. Download SoccerNet tracking dataset (research license required).
2. Convert annotations to YOLO/ultralytics format via `scripts/convert_soccernet.py` (Phase 1).
3. Run fine-tuning with the detectability-aware loss (Phase 1).

## Acceptance test (Phase 1)

Stable track IDs across a 2-minute clip with at least one camera cut or
occlusion event, with re-ID recovering identity correctly.

Run: `pytest tests/detection/`
