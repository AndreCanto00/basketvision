# Task 020B — Preparing the whole video (TASK 020 step B, D030)

## Authorization

Approved by the user on 2026-10-13 ("Approvo") after task 020A: basketball
detector as default ball detector, rim detections only as hoop proposals,
then step B.

## Done

1. **Default ball detector** — `configs/ball_tracking.yaml` uses
   `basketball_rfdetr_v13` (`ball_class: ball`); the COCO setup is
   `configs/ball_tracking_coco.yaml`. Tests updated; 242 pass.
2. **Segment widened** — `segment_01` is now 0.0–175.18 s in
   `data/annotations/segments.json` and `ground_truth.json` (pilot mode allows
   one segment; existing annotations event_0001/event_0002 kept); its review is
   reopened (`completed: false`). `data/segments/segment_01.mp4` re-extracted
   (precise mode). Backups of the previous files:
   `data/annotations/backup_20261013_before_whole_video/` (gitignored).
   Both Streamlit apps open on the widened segment without errors.
3. **Hoop keyframe draft for 0–4 s and 64–175 s** — 21 stable rim proposals
   from the basketball detector (confidence ≥ 0.3, ring 55–130 × 15–45 px,
   ≥ 6 consecutive frames within 12 px); ring box converted to the rim+net
   box with the relation measured on 344 matched frames of 4–64 s (width
   ×1.128, top −10 px, square, centre −5 px); side from camera-compensated x
   (left ≈ 900–1700, right ≈ 4500–4950; validated on the 18 approved visible
   keyframes). Checked by eye: 20 correct, 1 false positive (119.8 s, a
   player's shirt) dropped. Written as `hoop_0021`–`hoop_0040`, annotator
   `claude-draft`, ±0.15 s validity intervals.
4. **Hoop propagation over the whole video**
   (`artifacts/runs/task_020b_hoop_track_full/`, 5,910 frames):
   - hoop box 142.3 s (was 49.0 s manual), not visible 8.5 s, unknown 24.4 s;
   - leave-one-out: 35/38 keyframes recovered, centre error median 2.5 px,
     max 9.3 px;
   - in 64–175 s, 95% of propagated frames with a rim detection ≥ 0.3 agree
     with it (86% in 4–64 s);
   - visual check of 16 propagated frames across 66–170 s: all on the rim;
     the 7 unknown stretches (≈ 70.9–75.7, 80.9–83.3, 95.4–98.1, 114.3–118.2,
     129.5–132.0, 149.1–151.8, 171.3–175.2 s) show the camera at mid-court
     without a rim in view.
   - A first visual sheet wrongly suggested drift onto banners: the check
     script paired images and labels in different orders (frames are decoded
     in time order). Corrected; the propagation was right.

## Waiting for the user

- Review the draft keyframes `hoop_0021`–`hoop_0040` in
  `apps/hoop_roi_app.py` (optionally mark the mid-court stretches as not
  visible) and the check video
  `artifacts/runs/task_020b_hoop_track_full/hoop_track.mp4`.
- Annotate every shot of 0–4 s and 64–175 s in `apps/annotation_app.py`, then
  mark the segment review complete.
- Then TASK 021: whole-video run with both detectors and evaluation.
