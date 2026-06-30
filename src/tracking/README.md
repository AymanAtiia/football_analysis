# Tracking module

ByteTrack multi-object tracking combined with CLIP-embedding re-ID for
robust identity recovery across occlusions and camera cuts.

## Key design choices

- **ByteTrack** for low-latency, high-recall association.
- **CLIP ViT-B/32** embeddings for appearance re-ID (fine-tuned on player crops).
- **Spherical-distance matching** for CLIP cosine similarity (transferred from
  prior PPE re-ID work with minimal change).

## Checkpoint download

```bash
# Fine-tuned CLIP re-ID weights (Phase 1)
# Place at: models/checkpoints/clip_reid_football.pt
```

## Acceptance test (Phase 1)

- Track ID persistence across ≥1 occlusion event in a 2-minute clip.
- Re-ID correctly recovers identity after occlusion (measured by HOTA/IDF1).

Run: `pytest tests/tracking/`
