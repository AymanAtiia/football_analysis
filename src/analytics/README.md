# Analytics module

Projects tracked pitch-coordinate positions into tactical summaries.
Output is compatible with `kloppy`'s data model.

## Outputs

| Feature | Description |
|---------|-------------|
| Heatmaps | Per-player / team position density over a match |
| Pass networks | Directed graph of pass exchanges weighted by frequency |
| Pressing maps | Pressure intensity grids at given match phases |

## Coordinate system

All positions are in pitch metres (origin: centre circle).
Conversion from pixel to pitch coordinates uses the homography estimated
in the calibration step.

## Acceptance test (Phase 6)

Visually correct heatmaps and pass networks on a known clip, verified
against manually annotated position data.

Run: `pytest tests/analytics/`
