"""The car's lidar emergency braking (AEB), as a plain-numpy copy for the simulator.

Copied from the team's ROS nodes in Project_A1/project_ltd (same as MS5):
    safety/safety_node.py        decides the stage from each lidar scan (LidarAEB.update below)
    drive_arbiter/drive_arbiter.py  turns the stage into the command sent to the motors (apply_aeb below)
Keep the constants and the logic identical to those files: the point is that the RL policy trains against
the same brake it will meet on the car (the safety stack stays on when the policy is deployed).

How the node decides, per scan:
    - time to collision (TTC) for every beam: range / (cos(beam angle) * speed), where speed is the odometry
      speed but at least 0.7 m/s (at least 0.75 m/s while fully stopped, the speed it would restart at).
      Beams pointing backwards (negative closing speed) never trigger.
    - beams hitting something within 0.22 m of the car's centre line ("ahead") use the forward thresholds,
      all others the side thresholds (smaller, to avoid false alarms from walls passing alongside).
    - stage 2 (full stop) if any TTC is below the stage-2 threshold, else stage 1 (slow down) if any is below
      the stage-1 threshold. While in stage 1, the TTCs are scaled by speed / speed-when-stage-1-started,
      so slowing down by itself does not immediately end stage 1 (hysteresis).
    - nothing latches: as soon as no TTC is below a threshold, the car drives normally again.
How the arbiter applies it:
    stage 1: speed SET to 0.85 m/s (also when the driver asked for less), driver's steering kept
    stage 2: speed 0, steering 0

Quirks kept on purpose: the node's `self.command.drive.speed` is never updated (always 0), so the speed used
is max(|odometry speed|, 0.7). Its speed is |odom vx|, so the car's sign-flipped odometry does not matter.
Numpy only (no ROS, no torch); Python 3.10 compatible, like the other shared modules.
"""
import numpy as np

MINIMUM_TTC_STAGE_1 = 0.9        # s, ahead
MINIMUM_TTC_STAGE_2 = 0.6
MINIMUM_TTC_S1_SIDE = 0.55       # s, to the sides
MINIMUM_TTC_S2_SIDE = 0.2
PREDICTED_RESTART_SPEED = 0.75   # m/s, speed assumed while fully stopped
MIN_SPEED = 0.7                  # m/s, lowest speed used for the TTC otherwise
MIN_HALF_DIST = 0.22             # m, half width of the "ahead" corridor
STAGE_1_SPEED = 0.85             # m/s, speed the arbiter sends in stage 1
STAGE_2_SPEED = 0.0

# The car's lidar (and the sim's, see src/rl_driving/env.py): 1081 beams from -135 to +135 deg, valid 0.02-30 m.
ANGLE_MIN, ANGLE_MAX, N_BEAMS = np.deg2rad(-135.0), np.deg2rad(135.0), 1081
RANGE_MIN, RANGE_MAX = 0.02, 30.0


class LidarAEB:
    """safety_node's state machine. Call update(ranges, speed) once per scan; it returns the stage 0, 1 or 2."""

    def __init__(self, angle_min=ANGLE_MIN, angle_max=ANGLE_MAX, n_beams=N_BEAMS,
                 range_min=RANGE_MIN, range_max=RANGE_MAX):
        self.angles = np.linspace(angle_min, angle_max, n_beams)
        self.cos, self.sin = np.cos(self.angles), np.sin(self.angles)
        self.range_min, self.range_max = range_min, range_max
        self.reset()

    def reset(self):
        self.braking = False
        self.full_stop = False
        self.slow_entry_speed = STAGE_1_SPEED

    def update(self, ranges, odom_speed):
        """One scan (ranges in m) and the odometry forward speed (m/s, any sign) -> stage 0, 1 or 2."""
        rs = np.asarray(ranges, dtype=float)
        rs = np.where((rs < self.range_min) | (rs > self.range_max), np.inf, rs)
        speed = abs(odom_speed)                          # max(|odom|, command speed), command speed is always 0
        speed = max(speed, PREDICTED_RESTART_SPEED if self.full_stop else MIN_SPEED)

        with np.errstate(divide='ignore', invalid='ignore'):
            ts = rs / (self.cos * speed)
            lateral = np.abs(rs * self.sin)
        ts = np.where(ts < 0, np.inf, ts)
        ttc_forward = np.where(lateral > MIN_HALF_DIST, np.inf, ts)
        ttc_side = np.where(lateral <= MIN_HALF_DIST, np.inf, ts)

        stop_stage_2 = np.any(ttc_forward < MINIMUM_TTC_STAGE_2) or np.any(ttc_side < MINIMUM_TTC_S2_SIDE)
        if self.braking and not self.full_stop:          # hysteresis while slowed down
            scale = speed / self.slow_entry_speed
            ttc_forward = ttc_forward * scale
            ttc_side = ttc_side * scale
        stop_stage_1 = np.any(ttc_forward < MINIMUM_TTC_STAGE_1) or np.any(ttc_side < MINIMUM_TTC_S1_SIDE)

        if stop_stage_2:
            self.braking, self.full_stop = True, True
            return 2
        if stop_stage_1:
            if not self.braking or self.full_stop:
                self.slow_entry_speed = speed
            self.braking, self.full_stop = True, False
            return 1
        self.braking, self.full_stop = False, False
        return 0


def apply_aeb(stage, steer, speed):
    """drive_arbiter: the (steer, speed) actually sent to the motors for a driver command and an AEB stage."""
    if stage == 2:
        return 0.0, STAGE_2_SPEED
    if stage == 1:
        return steer, STAGE_1_SPEED
    return steer, speed
