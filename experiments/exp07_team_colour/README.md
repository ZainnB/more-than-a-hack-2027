# exp07 — checking near-ball team labels against shirt colour (not shipped)

The kits are very different (Barcelona dark and saturated, Athletic white or light lilac), and the
homography maps every tracked player into the frame. `colour.py` crops the torso of every player
within 3 m of the ball, masks the grass, and describes the shirt by chroma only. A near-ball
player's team is compared with the other players' colours **in the same frame**, so nothing is
fitted to the video.

**Finding:** on clearly visible players the ATD's team label disagrees with the shirt colour only
about **1%** of the time. The near-ball difficulty sits in duels, where players overlap and a crop
cannot separate them (15.5% of checks). The correction changed 0.3% of frames and was dropped. It
also set the simulator's team-flip rate to 1.5% (exp08), down from the 7% first assumed.

`players.py` stays in the pipeline: exp08's dead-ball classifier reads every slot's position from
it.

```bash
python experiments/exp07_team_colour/colour.py      # needs opencv; one video pass, ~20 min
```
