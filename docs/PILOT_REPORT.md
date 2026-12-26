# Pilot report

What BasketVision does on the only game it was tested on, where it fails and what
the numbers can and cannot say.

## Data

One amateur game: 175 s, 2204×1484, 5,910 frames, one panning camera.

| Labels, reviewed by a person | Count |
|---|---:|
| Shots | 9 (4 made, 5 missed) |
| Shooter team and number | 9 |
| Player crops with team and number | 300 |

**These results do not estimate accuracy on other games.** There is one video, and
the thresholds for players and shooters were chosen while looking at these labels.

## Shots

| Annotated | Made | Missed | Uncertain |
|---|---:|---:|---:|
| 4 made | 4 | 0 | 0 |
| 5 missed | 0 | 3 | 2 |

No false positives. The mean time error on made shots is 0.31 s, with annotations
at whole seconds.

![Ball path relative to the rim for the nine shots](images/shots.svg)

Each panel shows the observed ball around one shot, in rim widths. The open circle
is the first position. Breaks are moments when the ball was not detected.

## Players

Measured on the reviewed crops, before and after ReID was added (D045).

| | Correct | Wrong | Left empty |
|---|---:|---:|---:|
| Team, 257 crops, colour only | 229 | 10 | 18 |
| Team, 257 crops, colour + ReID | 228 | 9 | 20 |
| Number, 93 crops, colour only | 50 | 5 | 38 |
| Number, 93 crops, colour + ReID | 57 | 4 | 32 |

| Shooter of the 9 shots | Correct | Wrong | Left empty |
|---|---:|---:|---:|
| Team | 7 | 0 | 2 |
| Number | 4 | 0 | 5 |

ReID did not change the shooter result.

## Where it fails

- **Crowds under the basket.** For two shots, two players held the ball almost
  equally long, so the shooter is empty.
- **Unread numbers.** Numbers need about 24 pixels of height and a clear view. For
  two shots the number was never read near the shot.
- **Players missing from the list.** One shooter wears number 21, which is not in
  the confirmed list, so it cannot be assigned.
- **People who are not playing.** Some referees and people on the bench get a team.
- **Track changes.** Just before the first shot, the shooter's track is briefly on
  a teammate.

## Cost

A full run with colour only took about 50 minutes on an M4 Pro (24 GB). The check
of the rim position took 27 of them, detection 8 and the player stages 7. ReID
makes the feature stage slower. It was timed only while another job used the GPU:
15 minutes instead of 3.

The rim needed 40 manual keyframes, and a person confirms the player list.

## Next steps

1. Run a second game with the thresholds frozen. Without it, no other improvement
   can be told apart from noise.
2. Take the player list from the team roster instead of the first 30 seconds.
3. Filter out referees and people on the bench.
4. Make the rim check faster.

Details: [ReID and tracker comparison](history/tasks/032-trackers-reid.md),
[earlier decision report](history/tasks/031-pilot-decision-report.md).
