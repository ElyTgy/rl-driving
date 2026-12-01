"""The RL reward: what PPO maximises, one number per env step (26 ms).

    r = progress                      metres driven along the lap this step, in the driving direction
      - FAIL         if crashed or stuck behind the AEB (the episode also ends)
      - AEB_STAGE_1  per step while the AEB slows the car down
      - AEB_STAGE_2  per step while the AEB stops the car
      - CENTRE * (ey / half_width)^2  ey = sideways offset from the centerline, half_width = half the track width there
      - STEER_CHANGE * |change of the steering action since the last step|   (action units, [-1, 1] = full lock)

Why these sizes (the user's priorities: no crashes > complete laps > stay central):
    - Progress is the main term: about +0.04 per step at 1.5 m/s, +22.8 per lap of the real track.
      Its sign follows the driving direction, so turning around is punished by itself.
    - FAIL = 10 is ~250 steps (~6.5 s) of full-speed progress. PPO's discount (gamma ~0.99, i.e. it looks
      ~100 steps / ~4 m ahead) means a crash is worth far more than any shortcut it could buy. A crash also
      ends the episode, so every metre after it is lost too. Stuck counts exactly as a crash (user's choice).
    - AEB: stage 1 already forces 0.85 m/s (less progress); the penalty makes "don't make the brake fire"
      explicit. Stage 2 costs 5x more (it stops the car and is one step from stuck).
    - CENTRE is deliberately tiny: even at the wall it costs 0.005 per step, ~1/8 of a step's progress, so
      swerving around an obstacle for 2 s costs at most ~0.4, far less than one AEB stop or a crash. It only
      decides between paths that are otherwise equally safe and fast.
    - STEER_CHANGE discourages twitching (the proposal's lambda |delta steer|). bc_v2's normal steering
      jitter costs ~0.001 per step.
Weights live in RewardWeights so they can be tuned and saved with each training run.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class RewardWeights:
    fail: float = 10.0
    aeb_stage_1: float = 0.02
    aeb_stage_2: float = 0.1
    centre: float = 0.005
    steer_change: float = 0.01


def compute_reward(ds, failed, aeb_stage, ey, half_width, steer_change, w=RewardWeights()):
    """Reward for one step and its terms (dict, for logging). ds in m (driving direction), failed = crashed
    or stuck, aeb_stage 0/1/2, ey and half_width in m, steer_change = |steering action - previous one|."""
    terms = {
        'progress': float(ds),
        'fail': -w.fail if failed else 0.0,
        'aeb': -(w.aeb_stage_2 if aeb_stage == 2 else w.aeb_stage_1 if aeb_stage == 1 else 0.0),
        'centre': -w.centre * min(float(ey / half_width) ** 2, 1.0),
        'steer': -w.steer_change * steer_change,
    }
    return sum(terms.values()), terms
