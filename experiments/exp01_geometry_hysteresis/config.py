"""Base thresholds for the geometry and dead-ball layers, with the reason for each value.

Each value is a physical quantity (a player's reach, walking pace, the duration of a restart), a
rule from the laws of the game or CHALLENGE.md, or a measurement of the provided tracking itself.
Several are replaced at run time:
  - exp04_boundary_timing/config.py restores a priori values for MAX_DEAD_FRAMES and
    TEAM_VOTE_CODES;
  - exp06's IDSSE tuning sets SLOW_PITCH_SPEED, SLOW_PITCH_MIN_FRAMES, MAX_DEAD_FRAMES and
    BALL_LOST_DEAD_FRAMES (applied by exp08_deadball_clf/run.py), and in the shipped pipeline
    exp08's dead-ball classifier replaces these rules' output altogether.
"""

# -- pitch geometry ----------------------------------------------------------------------------

# The ATD gives normalised 0-1 coordinates, so "outside the pitch" is literally outside [0, 1].
# No tolerance band: a ball genuinely in play runs along the touchline constantly, and any band
# would call those frames dead.
OUT_OF_BOUNDS_MARGIN = 0.0

# Ball speed (m/s) above which the ball counts as *struck* rather than carried or placed. The ATD's
# ball speed field is empty, so speed is differenced from consecutive positions. Read off the
# tracking at a goal kick: the ball is carried back at 0.6-3.7 m/s, then struck at 7.1 m/s. A
# player walking the ball into position cannot reach 6 m/s; a throw-in or goal kick exceeds it.
BALL_RESTART_SPEED_MPS = 6.0

# A restart is a ball that was *settled and then struck*. Every restart in football -- throw-in,
# goal kick, corner, free kick, kickoff -- is taken from a stationary ball, so requiring the ball
# to have been below this speed for BALL_SETTLED_FRAMES rejects a ball merely thrown back to the
# taker.
BALL_SETTLED_SPEED_MPS = 2.0
BALL_SETTLED_FRAMES = 25

# -- dead-ball stretch bounds ------------------------------------------------------------------

# The shortest plausible stoppage. Even a quick throw-in takes several seconds, so 2 s sits below
# anything real and only suppresses single-frame tracking noise.
MIN_DEAD_FRAMES = 50

# How far past the ball leaving the pitch the restart may be searched for. A bound is needed: when
# a throw-in is taken without the ball visibly settling, the search can lock onto a later restart
# and mark live play dead. Replaced at run time (exp04, then exp06's IDSSE value of 250).
MAX_DEAD_FRAMES = 375

# How long the ball must be untracked, together with a slow pitch, before the ball-lost rule calls
# a dead ball. The tracker loses the ball constantly in open play, so loss alone is not evidence.
BALL_LOST_DEAD_FRAMES = 75

# After a restart, play is alive by definition for at least this long. Players stand still in
# formation waiting for a kickoff, so the slow-pitch rule would otherwise fire as play begins.
RESTART_ALIVE_FRAMES = 50

# Mean player speed (m/s) below which the pitch counts as walking: the foul detector, the one rule
# that catches a stoppage with the ball still on the pitch. 1.3 m/s is human walking pace; players
# slow down together during a stoppage and at no other time.
SLOW_PITCH_SPEED = 1.3

# Smoothing window for the mean player speed, so one tracking glitch cannot read as a stoppage.
SLOW_PITCH_WINDOW = 50

# How long the pitch must walk before it counts as a stoppage. 8 s is longer than any lull in open
# play, such as a team keeping the ball at the back.
SLOW_PITCH_MIN_FRAMES = 200

# -- team call ---------------------------------------------------------------------------------

# How much nearer (m) one team's nearest player must be for a frame to count as evidence. A
# player's reach is about a metre and a tackle happens inside two, so below 2 m "who is nearest"
# is not evidence of who is in control. Replaced at run time by exp06's IDSSE value.
MARGIN_M = 2.0

# Frames of sustained evidence before possession changes: 1 s, CHALLENGE.md's own proxy for
# control ("a player keeps the ball for a few seconds") at its conservative end.
K_FRAMES = 25

# With no ball, the held team goes stale after this long; 4 s, by which time the ball could be
# anywhere.
HOLD_WITHOUT_BALL_FRAMES = 100

# -- Smart Tagging -------------------------------------------------------------------------------

# Codes allowed to vote on the team in possession where the ball is untracked. Replaced at run time
# by exp04's a priori list: the codes whose Team tag names the team in possession by definition.
TEAM_VOTE_CODES = ("BUILD UP", "CREATING CHANCES", "SET PIECES", "LONG BALL")

# Codes never used for the team call: zone codes say where the ball is, not who has it, and the
# DEFENDING IN * codes name the team *without* the ball.
TEAM_VOTE_REJECTED = ("PROGRESSION", "BALL IN FINAL THIRD", "PLAYERS IN THE BOX",
                      "BALL IN THE BOX", "ATTACKING TRANSITION", "DEFENSIVE TRANSITION",
                      "DEFENDING IN ATTACKING THIRD", "DEFENDING IN MIDDLE THIRD",
                      "DEFENDING IN DEFENSIVE THIRD", "GOALS")

# Seed the possession after a restart from the set piece's Team tag. Off: Smart Tagging informs
# the team call only where the ball is untracked, and a restart usually has a tracked ball. Every
# throw-in is also tagged Team = N/A, so it could only ever seed corners, free kicks and goal kicks.
USE_TAG_TEAM_AT_RESTART = False

# Frames outside the two halves are never graded; write X there rather than guess.
ABSTAIN_OUTSIDE_HALVES = True
