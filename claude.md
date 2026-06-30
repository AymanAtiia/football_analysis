# Football Analysis System — Agent Development Guide

## Project Goal

Build an end-to-end football (soccer) video analysis system that goes beyond
existing open-source tools (YOLO+ByteTrack tracking pipelines, SoccerNet
baselines, Roboflow sports demos) by adding real pose estimation, biomechanics,
2D-to-3D human reconstruction, and learned event detection. Existing
open-source football tools stop at bounding-box tracking and heuristic
possession detection — this project's differentiation is closing that gap.

Primary target use case: demonstrate the system end-to-end (data → training →
inference → deployment) as a portfolio project showing full ownership of a
production CV pipeline, modeled on prior work fine-tuning RT-DETR with a
custom detectability-aware loss and DeepSORT + CLIP-embedding re-ID.

## Priorities (in order)

1. **Limb-swap correction** — the most common failure mode in generic 2D pose
   models on football footage (legs crossing, players facing away from
   camera, fast direction changes).
2. **Pose estimation accuracy** generally — robustness under occlusion, motion
   blur, and unusual football-specific poses (slide tackles, headers, dives).
3. **Automated event detection** — pass/shot/tackle/foul/offside spotting from
   pose + ball trajectory + position, not proximity heuristics.
4. **2D-to-3D reconstruction accuracy** — camera-aware mesh recovery, not
   naive monocular lifting.

Build in this order. Each stage should produce a working, testable artifact
before moving to the next — do not attempt the full pipeline in one pass.

## Pipeline Architecture

```
video input
  → [1] pitch & camera calibration (homography, intrinsics/extrinsics)
  → [2] detection (RT-DETR, fine-tuned: player/ball/referee)
  → [3] tracking + re-ID (ByteTrack/DeepSORT + CLIP embeddings, spherical-distance re-ID)
  → [4] 2D pose estimation (RTMPose, fine-tuned on football poses)
  → [5] temporal pose refinement (anatomical constraints, L/R-swap-aware smoothing)
  → [6] 3D human mesh recovery (CameraHMR + MotionBERT, SMPL-X output)
  → [7] multi-view fusion (triangulation, only when 2+ synced cameras available)
  → [8] event detection (temporal transformer over pose + ball + position streams)
  → [9] tactical analytics (heatmaps, pass networks — kloppy/socceraction-style)
  → [10] outputs (annotated video, 3D mesh overlay, event timeline, dashboard)
```

## Build Phases

### Phase 0 — Repo scaffolding
- Python package layout: `src/detection/`, `src/tracking/`, `src/pose/`,
  `src/mesh3d/`, `src/events/`, `src/analytics/`, `src/dashboard/`, `data/`,
  `models/`, `notebooks/`, `tests/`.
- `config.py` for paths, model checkpoints, constants (pitch dimensions:
  105m x 68m standard).
- Dependency management via `pyproject.toml` / `uv` or `poetry`. Pin CV/ML
  library versions explicitly (PyTorch, mmpose/mmcv if using RTMPose via
  MMPose, ultralytics if RT-DETR via that route).

### Phase 1 — Detection & tracking (reuse-heaviest phase)
- Fine-tune RT-DETR on player/ball/referee classes. Start from a public
  football detection dataset (SoccerNet) before any custom data collection.
- Port over the detectability-aware loss approach from prior PPE detection
  work — adapt the weighting term to ball-detection difficulty (small,
  fast-moving, frequently occluded) rather than PPE-occlusion difficulty.
- Implement DeepSORT + CLIP embeddings for re-ID; reuse spherical-distance
  matching from prior work directly — this transfers with minimal change.
- Acceptance test: stable track IDs across a 2-minute clip with at least one
  camera cut or occlusion event, with re-ID recovering identity correctly.

### Phase 2 — 2D Pose
- Integrate RTMPose (via MMPose) running on tracked player crops.
- Fine-tune on football-specific poses. Source data: COCO/MPII pretrained
  base, fine-tune on SoccerNet frames + synthetic SMPL-X-rendered poses for
  underrepresented actions (tackles, dives, headers).
- Add the custom loss term penalizing left/right joint flips during training
  — this is the single most important model-level change in this phase.
- Acceptance test: qualitative review of pose overlays on a curated set of
  "hard" frames (player facing away, legs crossed, partial occlusion).

### Phase 3 — Limb-swap correction (temporal layer)
- Implement per-track temporal smoothing with:
  - bone-length/symmetry consistency constraints,
  - a penalty/rejection rule for single-frame L/R joint flips (physically
    implausible at video frame rate),
  - confidence-weighted interpolation across low-confidence frames.
- This is a standalone, testable module — build and validate it independent
  of the 3D pipeline before moving on.
- Acceptance test: measure swap-correction rate on a labeled validation clip;
  track this metric over time as a drift signal later in production.

### Phase 4 — 3D mesh recovery
- Integrate CameraHMR (camera-aware) as primary mesh recovery, conditioned on
  calibration output from Phase 0's homography/camera-pose estimation.
- Integrate MotionBERT for temporal 2D-to-3D lifting and occlusion in-filling.
- Output unified SMPL-X parameters per player per frame.
- Add WHAM as a fallback path for footage with low calibration confidence
  (no clean pitch-line detection — e.g. handheld training-ground video).
- Implement multi-view triangulation as an optional pre-step when 2+ synced
  cameras are available — this is the strongest structural fix for both
  limb-swap and depth ambiguity.

### Phase 5 — Event detection
- Build a temporal transformer consuming fused (pose sequence, ball
  trajectory, player position) features.
- Bootstrap with SoccerNet action-spotting labels; extend taxonomy as needed.
- Acceptance test: precision/recall on a held-out match for each event class
  (pass, shot, tackle, foul, offside at minimum).

### Phase 6 — Tactical analytics & dashboard
- Project tracked positions through homography into pitch coordinates.
- Generate heatmaps, pass networks, pressing maps. Consider compatibility
  with `kloppy`'s data model so output can interoperate with existing
  analytics tooling rather than reinventing a data schema.
- Web dashboard: video playback + overlay toggles (skeleton, mesh, event
  timeline) + tactical view. Keep this as the last phase — don't build UI
  before the underlying data is reliable.

### Phase 7 — Deployment
- Split inference: lightweight edge path (RT-DETR + RTMPose, quantized) for
  near-real-time use; full pipeline (CameraHMR/MotionBERT) as cloud batch
  for deep post-match analysis.
- Add drift monitoring: track per-frame pose confidence distributions and the
  Phase 3 swap-correction rate over time; flag for retraining if either
  shifts significantly on new venues/camera setups.

## Data Sources

- SoccerNet (broadcast footage, action-spotting labels, tracking benchmarks)
  — primary source, research-license.
- Synthetic SMPL-X-rendered poses for underrepresented actions.
- Any club/training-ground footage supplied later — treat camera calibration
  as untrusted/needs-recalibration for any new source.

## Conventions

- Type-hint all public functions. Prefer dataclasses for structured
  intermediate representations (Detection, Track, PoseFrame, MeshFrame,
  Event) over raw dicts — this pipeline has many stages and untyped dict
  passing will get unmanageable fast.
- Every stage should be runnable and testable in isolation (don't couple
  detection directly to mesh recovery in code — pass through a serializable
  intermediate format, e.g. per-frame JSON or parquet).
- Write acceptance tests per phase as described above before moving to the
  next phase. Don't let the pipeline outrun validation.
- Keep model checkpoints out of git; document download/fine-tuning steps in
  each module's README instead.

## Out of scope (for now)

- Real-time live broadcast deployment (target post-match batch analysis
  first; revisit real-time only after the accuracy-focused phases are solid).
- Multi-sport generalization — this is football-specific by design for now.