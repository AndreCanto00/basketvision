# Events — run 09_events

Generated 2026-12-26T18:03:56+00:00. Source `data/raw/game.mp4` (56c2401a02c71922). Times are seconds from the start of the source video. `shot_release_sec` is null because no stage observes the release yet; the shooter (team, number) is null when its attribution is ambiguous; points are null by design. `event_score` is a heuristic, not a probability.

| Event | Status | Anchor (s) | Anchor type | Rim crossing (s) | Score | Clip (s) | Candidate | Review reason | Shooter |
|---|---|---:|---|---:|---:|---|---|---|---|
| ev_0001 | made | 19.495 | observed_rim_crossing | 19.495 | 0.85 | 14.49–21.50 | segment_01/cand_0001 | – | team_a #0 (track 52) |
| ev_0002 | missed | 44.150 | closest_observed_rim_approach | – | 0.66 | 39.15–46.15 | segment_01/cand_0003 | – | team_b #? (track 150) |
| ev_0003 | uncertain | 68.544 | observed_rim_crossing | 68.544 | – | 63.54–70.54 | segment_01/cand_0004 | the ball crossed the rim height inside the rim but was then seen away from the net | team_b #? (track 213) |
| ev_0004 | uncertain | 77.750 | closest_observed_rim_approach | – | – | 72.75–79.75 | segment_01/cand_0005 | the ball reached the rim area and was not observed again | team_a #0 (track 192) |
| ev_0005 | made | 88.343 | observed_rim_crossing | 88.343 | 0.69 | 83.34–90.34 | segment_01/cand_0007 | – | – |
| ev_0006 | missed | 112.317 | closest_observed_rim_approach | – | 0.83 | 107.32–114.32 | segment_01/cand_0008 | – | team_a #2 (track 310) |
| ev_0007 | missed | 122.717 | closest_observed_rim_approach | – | 0.80 | 117.72–124.72 | segment_01/cand_0009 | – | team_b #22 (track 369) |
| ev_0008 | made | 144.374 | observed_rim_crossing | 144.374 | 0.80 | 139.37–146.37 | segment_01/cand_0010 | – | – |
| ev_0009 | made | 163.023 | observed_rim_crossing | 163.023 | 0.67 | 158.02–165.02 | segment_01/cand_0012 | – | team_b #? (track 595) |

Made baskets per shooter team (counts, not points; `unknown` when the shooter or its team is null): team_a 1, team_b 1, unknown 2.

Evidence frames per event (observed ball boxes): ev_0001 60, ev_0002 24, ev_0003 69, ev_0004 24, ev_0005 53, ev_0006 46, ev_0007 57, ev_0008 36, ev_0009 34.

## Discarded candidates

| Segment | Candidate | Reason | Rule reasons |
|---|---|---|---|
| segment_01 | cand_0002 | not_a_shot | never_above_rim |
| segment_01 | cand_0006 | not_a_shot | never_above_rim |
| segment_01 | cand_0011 | not_a_shot | never_above_rim |
