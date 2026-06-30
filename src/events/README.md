# Events module

Temporal transformer consuming fused (pose sequence, ball trajectory, player
position) features to spot football actions.

## Event classes

`pass` · `shot` · `tackle` · `foul` · `offside`

## Architecture (Phase 5)

- Input: fixed-length windows of 64 frames (stride 8) from the fused feature stream.
- Encoder: temporal transformer with cross-attention over pose, ball, and
  position tokens.
- Output: per-frame action probability for each class (multi-label).

## Data

- Labels: SoccerNet action-spotting annotations (research license required).
- Extend taxonomy with additional classes as data permits.

## Checkpoint download

```bash
# Place trained weights at: models/checkpoints/event_transformer.pt
```

## Acceptance test (Phase 5)

Per-class precision/recall on a held-out match for each event class.

Run: `pytest tests/events/`
