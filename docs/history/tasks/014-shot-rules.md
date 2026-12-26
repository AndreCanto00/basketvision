# TASK 014 — Temporal classification rules v1

## Authorization and scope

Approved by the user on 2026-10-13 ("Sì procedi"), after reviewing the TASK
013 candidates (only cand_0001 and cand_0004 are real shots). Explicit
geometric and temporal rules classify each candidate as `made`, `missed`,
`uncertain` or `not_a_shot`, with reason codes, key times and a declared
heuristic score. No training. Indirect signals (player reactions, game
rhythm) are not implemented and not used.

## Rules (D020, `configs/shot_rules.yaml`)

Evidence is only **observed** ball positions relative to the rim point, in
rim widths (dx right, dy down); interpolated positions are never evidence.

1. Never observed above the rim (dy ≤ −0.3 within |dx| ≤ 3) → `not_a_shot`
   (`never_above_rim`).
2. Never observed in the rim zone (|dx| ≤ 1, |dy| ≤ 1) → `uncertain`
   (`no_rim_zone_entry`; e.g. an airball or a high pass).
3. Last downward crossing of the rim height (consecutive observations ≤ 0.3 s
   apart straddling dy = 0, |dx| ≤ 1 at the crossing):
   - |dx| ≤ 0.5 (through the rim) and the ball then seen ≥ 1 w below within
     0.7 s with every observation within 0.6 w of the centre → `made`
     (`crossed_through_rim`, `exit_through_net`);
   - through the rim but exit unseen or off the net → `uncertain`;
   - |dx| > 0.5 → `missed` (`crossed_outside_rim`).
4. No crossing: a rise ≥ 0.5 w at rim height (dy ≤ 1, |dx| ≤ 1.5) within
   0.8 s of the zone entry, then the ball seen leaving the zone → `missed`
   (`bounced_out`); otherwise `uncertain` (`lost_at_rim`).

Secondary codes (`bounced_up`, `exit_outside_net`, …) are attached when seen.
The rim-height crossing time (`rim_height_crossing_sec`) is interpolated
between the two straddling observations; it is a crossing *through the rim*
only when `crossing_dx_widths` is within the rim (for TASK 015).

**Score** (declared heuristic in [0, 1], not a probability; only for
made/missed): mean of (a) observed fraction of frames within ±0.5 s of the
key moment, (b) margin of the deciding measurement from its threshold
(made: 1 − |dx|/0.5; missed by crossing: (|dx| − 0.5)/0.5; bounce out:
(rise − 0.5)/0.5; clipped to [0, 1]), (c) agreement of secondary signals
(1, or 0.5 when one contradicts, e.g. a bounce before a made shot).

## Implementation

- `events/shot_rules.py` (pure `classify`), `events/shot_rules_run.py`,
  `basketvision shots classify --candidates … --hoop-track … --ball-tracks …
  --out DIR`: refuses tracks whose SHA-256 differs from those the candidates
  were computed from; writes `shots.json`, `report.md` and debug clips with
  decision, score and reasons in the header (clip renderer shared with TASK
  013).

## Verification — 2026-10-13

- `ruff check`: PASS. `pytest`: 181 passed (9 synthetic rule tests: swish,
  rim bounce then outside, bounce out without crossing, never above, lost at
  rim, exit unseen, interpolated-only evidence, floor bounce below the net,
  above but never near; 1 CLI test candidates → classify on a synthetic video
  including the SHA-256 refusal).
- Real `segment_01` (`artifacts/runs/task_014_shot_rules/`):

| Candidate | Decision | Score | Deciding measurements | User label |
|---|---|---:|---|---|
| cand_0001 | made | 0.88 | crossing abs(dx) 0.09 (≤ 0.5), exit max abs(dx) 0.28 (≤ 0.6), no bounce; crossing 19.52 s | made |
| cand_0002 | not_a_shot | – | highest ball dy +2.28 | not a shot |
| cand_0003 | not_a_shot | – | highest ball dy +1.95 | not a shot |
| cand_0004 | missed | 0.69 | bounce 1.16 w, crossing abs(dx) 0.73 (> 0.5), exit abs(dx) 1.07 | missed |
| cand_0005 | not_a_shot | – | highest ball dy +2.31 | not a shot |

- 5 of 5 agree, 0 uncertain. The thresholds were chosen looking at these
  same two shots, so this is a consistency check, not a validation.
- Margins: the missed shot's crossing is 0.23 w (~21 px at this zoom)
  outside the rim threshold; its bounce (1.16 w) and exit (1.07 w) agree, so
  the decision does not rest on one measurement. The made shot is clear on
  all three.
- During development a floor bounce under the net produced a 0.47 w "rim
  bounce" on the made shot; bounces are now measured only at rim height
  (unit test added).

## Known limitations

- 2D geometry: a ball passing in front of / behind the rim at rim height
  could look like a crossing.
- A made shot whose fall through the net is not observed is `uncertain`;
  with the detector's misses this will be common on other footage.
- Bank shots, rim-rolls and tip-ins are not modelled specifically.
- Two real shots on one pilot segment.

## Status

COMPLETED — approved by the user on 2026-10-13 ("cand 4 è effettivamente un
tiro sbagliato, procedi").

Addendum (TASK 015): `classify` also reports the closest **observed** approach
to the rim (`closest_observed_sec`, `closest_observed_distance_widths`), used
as the declared anchor when no rim crossing through the rim is observed. The
decisions are unchanged; `artifacts/runs/task_014_shot_rules/` was regenerated
with the extra fields.
