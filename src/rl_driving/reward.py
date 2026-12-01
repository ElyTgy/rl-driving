"""The RL reward: what PPO maximises, one number per env step (26 ms).

    r = progress                      metres the car moved along the track direction this step (not centerline
                                      metres: those pay more on the inside of a turn, see below)
      + PASS         for each obstacle the car gets past (its position along the lap is crossed)
      - CRASH        if any part of the car touches a wall or box (the episode ends)
      - STUCK        if the AEB stopped the car for good (the episode ends)
      - AEB_STAGE_1  per step while the AEB slows the car down
      - AEB_STAGE_2  per step while the AEB stops the car
      - CLEARANCE * (1 - c / CLEARANCE_DIST)   while the closest thing is c < CLEARANCE_DIST from the car's body
      - CENTRE * (ey / half_width)^2  ey = sideways offset from the centerline, half_width = half the track width there
      - STEER_CHANGE * |change of the steering action since the last step|   (action units, [-1, 1] = full lock)

Why these sizes (the user's priorities: no crashes > complete laps > stay central):
    - Progress is the main term: about +0.026 per step at 1 m/s. Its sign follows the driving direction, so
      turning around is punished by itself. It is the car's own movement along the track direction, so every
      lane earns the same per metre driven. Measured along the centerline instead (until 2026-12-01), a
      metre on the inside of a turn counted up to ~1.5x at the real track's ends: the policy learned to hug
      the inside (left, counterclockwise) wall and then drove into boxes on that side.
    - PASS = 1 (~25 steps of progress) makes "get past the box" an explicit goal instead of a side effect.
      PASS_LEFT can make boxes on the left worth more: on the car the policy drove into left boxes
      (2026-12-01), so training can weight them up (train_ppo.py --left-bonus).
    - CRASH = 20 > STUCK = 10. Head-on crashes can't happen on the car (the AEB stops it first), but
      clipping a box with the side or rear while swerving can: the AEB only sees +-135 deg ahead and its side
      thresholds are small. With equal penalties (first runs) the policy traded AEB stops for clipping.
      Both still end the episode, so every metre after it is lost too.
    - AEB: stage 1 already forces 0.85 m/s (less progress); the penalty makes "don't make the brake fire"
      explicit. Stage 2 costs 5x more (it stops the car and is one step from stuck).
    - CLEARANCE: a dense, early warning. Without it the policy only learns about an obstacle when the AEB
      fires or it crashes; this grows smoothly as anything (box or wall) comes within 25 cm of the body.
      At most 0.02 per step, half a step's progress, so it never outweighs driving on.
    - CENTRE: 0.02 per step at the wall (~3/4 of a step's progress at 1 m/s), 0.005 halfway. Raised from 0.005
      (2026-12-01): the car drove close to the left wall. Swerving around a box for 2 s costs ~0.4-0.8, less
      than the pass bonus and far less than getting stuck, so avoiding still wins.
    - STEER_CHANGE discourages twitching (the proposal's lambda |delta steer|).
Weights live in RewardWeights so they can be tuned and saved with each training run.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class RewardWeights:
    crash: float = 20.0
    stuck: float = 10.0
    passed: float = 1.0
    passed_left: float = 1.0       # bonus for a box on the left of the driving direction (default: same)
    aeb_stage_1: float = 0.02
    aeb_stage_2: float = 0.1
    clearance: float = 0.02
    clearance_dist: float = 0.25   # m between the car's body and the nearest lidar hit
    centre: float = 0.02
    steer_change: float = 0.01


def compute_reward(ds, crashed, stuck, aeb_stage, ey, half_width, steer_change, clearance, n_passed,
                   w=RewardWeights(), n_passed_left=0):
    """Reward for one step and its terms (dict, for logging). ds in m (driving direction), aeb_stage 0/1/2,
    ey and half_width in m, steer_change = |steering action - previous one|, clearance = m from the car's
    body to the nearest lidar hit, n_passed = obstacles passed this step, n_passed_left = how many of them were
    on the left of the driving direction (they earn passed_left instead of passed)."""
    terms = {
        'progress': float(ds),
        'passed': w.passed * (n_passed - n_passed_left) + w.passed_left * n_passed_left,
        'fail': -w.crash if crashed else -w.stuck if stuck else 0.0,
        'aeb': -(w.aeb_stage_2 if aeb_stage == 2 else w.aeb_stage_1 if aeb_stage == 1 else 0.0),
        'clearance': -w.clearance * max(0.0, 1.0 - max(clearance, 0.0) / w.clearance_dist),
        'centre': -w.centre * min(float(ey / half_width) ** 2, 1.0),
        'steer': -w.steer_change * steer_change,
    }
    return sum(terms.values()), terms
