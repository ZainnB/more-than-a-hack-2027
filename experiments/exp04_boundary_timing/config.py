"""exp04's overrides: a priori values for the settings exp01 and exp02 left open.

Everything not listed here is inherited from exp01's and exp02's configs; run.py applies these at
import so every entry point sees the same configuration. The possession values below are in turn
replaced by exp06's IDSSE tuning in the shipped pipeline (exp08_deadball_clf/run.py).
"""

# -- exp02 overrides -------------------------------------------------------------------------------

# Possession evidence margin from physics alone: a player's reach is about a metre and a tackle
# happens inside two, so below 2 m "who is nearest" is not evidence of control.
MARGIN_M = 2.0

# 1 s of sustained evidence: CHALLENGE.md's own proxy for control at its conservative end.
K_FALLBACK_FRAMES = 25

# The touch path, as designed: Link & Hoernig report that requiring a change of possession to
# coincide with a detected kick raises precision from 0.68 to 0.86, and every threshold in it is
# published.
USE_TOUCH = True

# -- exp01 overrides -------------------------------------------------------------------------------

# How far past the ball leaving the pitch to search for the restart: 60 s, past every non-goal
# stoppage. exp06 tunes it on IDSSE.
MAX_DEAD_FRAMES = 1500

# Smart Tagging codes allowed to vote on the team in possession, used only where the ball is not
# tracked: the codes whose Team tag names the team *in possession* by definition -- the attacking
# phases, and set pieces, whose Team is the side taking them. The DEFENDING IN * codes name the
# other team and are excluded for that reason.
TEAM_VOTE_CODES = ("BUILD UP", "PROGRESSION", "CREATING CHANCES", "ATTACKING TRANSITION",
                   "LONG BALL", "SET PIECES")

# -- boundary refinement ---------------------------------------------------------------------------

# Snap each possession boundary onto a nearby touch (refine.py). Off: there is no a priori value
# for its search radius.
SNAP_MODE = "none"
SNAP_WINDOW = 8
