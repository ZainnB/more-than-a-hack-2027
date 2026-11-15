"""Thresholds for the touch-gated possession state machine, each with the work it comes from.

Most are published values from two papers that solved this problem on multi-camera optical
tracking: Link & Hoernig (PLOS ONE 2017) and Vidal-Codina et al. (Sports Engineering 2022). Our
tracking is automatic tactical-camera output with the ball missing on about 41% of frames, so the
metric radii are enlarged to 1.5-2 m, the range recommended for broadcast-quality input.

MARGIN_M, K_FALLBACK_FRAMES and USE_TOUCH are replaced at run time: exp04 restores a priori
values, then exp06's IDSSE tuning sets the shipped ones (margin 1.0 m, fallback 75 frames, touch
path on), applied by exp08_deadball_clf/run.py.
"""

# -- possession and duel zones -------------------------------------------------------------------

# Vidal-Codina et al.: a possession zone around each player and a duel zone around the ball, and
# **duel prevails over possession**. Their radii were 0.5-1.0 m on optical tracking (99% of
# passes have the passer within 1 m of the ball); enlarged here for noisier input.
R_PZ_M = 1.5

# Two opponents inside the duel zone at a touch means a duel, and a duel does not transfer
# possession: CHALLENGE.md, "in phases where the ball is contested or loose, possession stays with
# the last team that had it."
R_DZ_M = 2.0

# -- touch detection -------------------------------------------------------------------------------

# Link & Hoernig: requiring a change of possession to coincide with a kick raises precision from
# 0.68 to 0.86 over naive proximity. Their kick is a local maximum of ball acceleration >= 4 m/s^2
# on 25 Hz smoothed data.
TOUCH_ACCEL_MPS2 = 4.0

# The second touch signature: the ball changes direction (Vidal-Codina, epsilon_theta = cos 10 deg).
TOUCH_HEADING_DEG = 10.0

# Minimum ball displacement over the detection window (Vidal-Codina's epsilon_s): the heading of a
# ball that is not moving is undefined, so jitter would fake turns of any size.
TOUCH_MIN_DISP_M = 0.10

# A bend in the trajectory away from every player is a bounce or noise, not a touch.
TOUCH_MAX_PLAYER_DIST_M = R_DZ_M

# Frames either side used to measure the heading change: 0.12 s, long enough for a real deflection
# to turn measurably, short enough not to merge two touches.
TOUCH_HEADING_SPAN = 3

# Minimum gap between two touches: 0.4 s, below the fastest real one-two, so one kick does not
# produce a burst of touches.
TOUCH_REFRACTORY_FRAMES = 10

# -- Savitzky-Golay --------------------------------------------------------------------------------

# 2nd order over 7 frames, the standard recommendation for 25 Hz tracking: raw second differences
# are noise-dominated.
SG_WINDOW = 7
SG_ORDER = 2

# -- the state machine -----------------------------------------------------------------------------

# A touch by the other team hands it the ball only if that team is then nearest for most of the
# next second (CHALLENGE.md's control proxy at its conservative end). The change is then backdated
# to the touch: confirmation decides *whether* possession changed, not *when*.
TOUCH_CONFIRM = True
K_CONFIRM = 25

# Possessions shorter than this are merged into their neighbour unless a confirmed touch bounds
# them: a noise filter, well below the shortest real possession (an interception lost at once).
MIN_POSSESSION_S = 0.3

# How much nearer (m) a team must be for a frame to count as evidence it has the ball. Replaced at
# run time; see the module docstring.
MARGIN_M = 1.5

# What "the new team retained the ball" means when confirming a touch: at least this fraction of
# the judgeable frames in the next K_CONFIRM favour it, and at least CONFIRM_MIN_SEEN such frames
# exist, so a touch followed by the ball vanishing cannot confirm on one lucky frame.
CONFIRM_FRACTION = 0.6
CONFIRM_MIN_SEEN = 5

# The fallback for a change of possession no detected touch explains: the other team nearer by
# MARGIN_M for this many frames of visible ball. Needed because the ball is untracked on ~41% of
# frames, so many real changes have no detected touch. Replaced at run time; see the docstring.
K_FALLBACK_FRAMES = 25

# Whether the touch path runs. Replaced at run time; see the docstring.
USE_TOUCH = False

# Label a fallback change from where its evidence began rather than where it became conclusive,
# so demanding more evidence costs no latency.
BACKDATE_FALLBACK = True

# Unseen frames pause a fallback streak rather than resetting it; with the ball missing this
# often, a streak of consecutive sightings would rarely complete.
FALLBACK_PAUSE_ON_UNSEEN = True

# A ball this fast with no touch is in flight and nobody possesses it. This stands in for the
# missing height: a lofted pass passes "over" players who never touch it.
IN_FLIGHT_SPEED_MPS = 8.0
