"""The RL environment: f1tenth_gym wrapped so PPO sees exactly what the car's network sees.

PPO talks to it through two calls (the gymnasium API):
    reset()      -> observation, info              start a new episode
    step(action) -> observation, reward, terminated, truncated, info

Observation: make_observation(scan, previous scan, speed, yaw rate), the SAME function BC training and
             the ROS node on the car use (driving_common.preprocess), so the policy sees identical inputs.
Action:      2 numbers in [-1, 1] -> steering and speed with action_to_steer / action_to_speed, the
             same mapping as BC (steering +-0.42 rad, speed 0.5-2.0 m/s).
Time:        one step = one lidar scan period on the car (DT = 26 ms), simulated as SUBSTEPS physics steps.
Episodes:    reset picks a map (weighted), a direction and a start pose near the centerline (random sideways
             offset and heading error, clear of walls and boxes) and a start speed (standstill or moving). The episode
             ends with terminated=True on a collision and truncated=True at the time limit (2 minutes). These are
             different for PPO: after a crash there is no future reward; at the time limit there would
             have been, so the critic's estimate is used instead.
AEB:         the car's lidar emergency braking (rl_driving.aeb, a copy of the team's safety_node + drive_arbiter)
             runs on every scan, as on the car with the safety stack on: stage 1 sets the speed to 0.85 m/s,
             stage 2 stops the car. The policy's command is replaced, not the observation. info['aeb_stage'].
             Stuck: stage 2 firing while the car is already stopped can never clear (the command stays (0, 0),
             so the scan and the speed never change), so the episode ends there, as a failure like a crash
             (the user's choice: on the car someone has to pick it up).
Obstacles:   each reset draws a random passable layout of boxes into the map (rl_driving.obstacles,
             DriveConfig.obstacles); the lidar sees them and hitting one is a crash. info['obstacles'].
Steering:    optional fixed steering offset per episode (DriveConfig.steer_offset), like a servo centre that is
             slightly off; the policy has to notice and correct it. Off by default.
Lidar:       optional sensor errors (DriveConfig.lidar_noise, LidarNoise): noise, dropouts, calibration and
             mount errors, false short readings; off by default.
Reward:      rl_driving.reward.compute_reward (progress, crash/stuck, AEB, centring, steering changes);
             its terms are in info['reward_terms'].

f1tenth_gym details handled here (found while building the maps, see CLAUDE.md):
    - max_laps defaults to 1 (the episode would end after one lap): set to None.
    - the observation from reset has an all-zero scan: one zero-speed settle step after reset.
    - the sim's own random reset can put the car outside the track: start poses come from the centerline.
    - the sim detects collisions only along lidar beams (a beam shorter than the lidar-to-body distance).
      The lidar covers +-135 deg, so the rear end and the back of each side are never checked: 46% of the
      car's outline with LIDAR_X = 0.1. A policy could learn to clip walls with the back of the car.
      So the env also checks the whole outline against the map (_body_hits_wall); either one is a crash.
"""
import copy
import os
from dataclasses import dataclass, field

import gymnasium as gym
import numpy as np
from scipy.ndimage import distance_transform_edt

from .aeb import LidarAEB, apply_aeb
from driving_common.preprocess import OBS_DIM, STEER_MAX, action_to_speed, action_to_steer, make_observation
from .obstacles import ObstacleConfig, island_pixel, place_boxes, rasterize
from .reward import RewardWeights, compute_reward
from .tracks import load_track

MAPS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'tracks', 'maps')

DT = 0.026            # s per step: the car's lidar scan period (~38 Hz)
SUBSTEPS = 4          # physics steps per env step (6.5 ms each)
N_BEAMS = 1081        # lidar like the car: -135..+135 deg, 30 m
LIDAR_RANGE = 30.0
# Lidar position ahead of the sim's reference point. The ST model's pose is the centre of mass, which is
# lr = 0.17145 m ahead of the rear axle. The official F1TENTH bringup (f1tenth_system, f1tenth_stack/launch/
# bringup_launch.py) puts the laser 0.27 m ahead of base_link = the rear axle; NOT yet measured on our car.
LIDAR_FROM_REAR_AXLE = 0.27
LIDAR_X = LIDAR_FROM_REAR_AXLE - 0.17145      # 0.099 m
STOPPED_SPEED = 0.05  # m/s, below this the car counts as stopped (for "stuck behind the AEB")


def map_paths(subdir, split):
    """Sorted yaml paths of the maps in MAPS_DIR/subdir whose names start with `split` ('train' / 'eval')."""
    folder = os.path.join(MAPS_DIR, subdir)
    return sorted(os.path.join(folder, f) for f in os.listdir(folder) if f.startswith(split) and f.endswith('.yaml'))


def default_train_maps():
    """The training mix: [(yaml path, weight)], weights summing to 1. The real track comes first
    (the user's priority): the nominal map 30%, its variants 40%, random tracks 30%."""
    maps = [(os.path.join(MAPS_DIR, 'real_track.yaml'), 0.30)]
    for subdir, share in [('real_variants', 0.40), ('random', 0.30)]:
        paths = map_paths(subdir, 'train')
        maps += [(p, share / len(paths)) for p in paths]
    return maps


@dataclass
class LidarNoise:
    """Ways the car's lidar differs from the sim's perfect one. Every range/number is drawn once per episode; the
    defaults (all zero) leave the scan untouched. Measured on the recorded MS5 runs (2026-12-01): a bin changes
    3.4x more between consecutive real scans than in the sim, and 11% of real scans have beams < 0.3 m, mostly on
    the left (+45 to +135 deg), which the sim never produces. Most of the real scan-to-scan change is in bins
    beyond ~4 m, which jump or flip to "no return"; close bins change by ~1 cm."""
    noise_std: tuple = (0.0, 0.0)    # m, Gaussian noise on every beam of every scan
    dropout: tuple = (0.0, 0.0)      # share of beams per scan that read "no return" (65.533, as the real lidar)
    far_dropout: tuple = (0.0, 0.0)  # extra dropout chance for beams beyond far_range: real long-range bins flicker
    far_range: tuple = (3.0, 8.0)    # m                                 between a reading and "no return"
    scale: float = 0.0               # +- range calibration error (fraction)
    shift_beams: int = 0             # +- mount angle error, in beams (0.25 deg each)
    ghost_prob: tuple = (0.0, 0.0)   # chance per scan of a cluster of short false readings on a side...
    ghost_ranges: tuple = (0.05, 0.4)  # ...m, at these ranges, 1-15 beams wide, more than 40 deg off straight ahead.
                                       # Only in the policy's input, not the AEB's: they may not exist on the car.

    def enabled(self):
        return any(v != 0 and v != (0.0, 0.0) for v in (self.noise_std, self.dropout, self.far_dropout, self.scale,
                                                         self.shift_beams, self.ghost_prob))


NO_RETURN = 65.533     # what the real lidar reports for a beam with no return


def real_track_maps():
    """Only the real track (the map of the user's physical track)."""
    return [(os.path.join(MAPS_DIR, 'real_track.yaml'), 1.0)]


@dataclass
class DriveConfig:
    maps: list = field(default_factory=default_train_maps)   # [(yaml path, weight)]
    reverse_prob: float = 0.5        # chance of driving against the centerline direction (clockwise)
    episode_seconds: float = 120.0   # time limit (about 6-7 laps of the real track)
    start_lateral: float = 0.15      # m, start up to this far left/right of the centerline
    start_heading: float = 0.15      # rad, start heading up to this far off the track direction
    start_speed: tuple = (0.0, 0.0)  # m/s, start speed drawn uniformly from this range...
    start_stopped_prob: float = 1.0  # ...except this share of episodes, which start at standstill (as the car does)
    start_margin: float = 0.05       # m, a random start pose must keep the body this far from walls and boxes
    start_on_straights: bool = False # start near the middle of one of the two straights (as on the real car)...
    start_window: float = 0.5        # ...m, up to this far along the track from it; False: anywhere on the lap
    steer_delay_steps: int = 0       # steering delay in env steps (domain randomization, step 10)
    aeb: bool = True                 # apply the car's lidar AEB (as on the car with the safety stack on)
    reward: RewardWeights = field(default_factory=RewardWeights)
    obstacles: ObstacleConfig = field(default_factory=ObstacleConfig)
    max_speed: float = None          # m/s cap on the commanded speed, like the ROS node's max_speed (None = no cap)
    lidar_noise: LidarNoise = field(default_factory=LidarNoise)
    steer_offset: float = 0.0        # rad, each episode the steering is off by a fixed amount drawn from +-this
                                     # (a servo centre that isn't quite straight); 0 = off


class DriveEnv(gym.Env):
    """One car on one of several maps. See the module docstring."""

    metadata = {'render_modes': []}

    def __init__(self, config=None):
        super().__init__()
        self.cfg = config or DriveConfig()
        paths, weights = zip(*self.cfg.maps)
        self.map_paths = list(paths)
        self.map_weights = np.asarray(weights, dtype=float) / np.sum(weights)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, shape=(OBS_DIM,), dtype=np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32)
        self.max_steps = int(round(self.cfg.episode_seconds / DT))
        self._sims = {}        # yaml path -> MapData; built on first use
        self.sim = None
        self.body_outline = car_outline()
        self.start_outline = car_outline(margin=self.cfg.start_margin)
        self.aeb = LidarAEB()

    # ------------------------------------------------------------------ gymnasium API

    def reset(self, seed=None, options=None):
        """options (all optional, for evaluation): 'map' (yaml path), 'reverse' (bool), 's0' (start
        position along the centerline in metres), 'noise' (False = exactly on the centerline),
        'obstacles' (list of boxes (x, y, length, width, yaw) to use instead of a random layout; [] = none)."""
        super().reset(seed=seed)
        options = options or {}
        rng = self.np_random
        path = options.get('map') or self.map_paths[rng.choice(len(self.map_paths), p=self.map_weights)]
        m = self._get_sim(path)
        self.sim, centerline, cum_len, self.half_widths = m.env, m.centerline, m.cum_len, m.half_widths
        self.centerline = centerline
        self.cum_len = cum_len
        self.map_path = path
        self.reverse = bool(options.get('reverse', rng.random() < self.cfg.reverse_prob))
        self.lap_length = cum_len[-1]

        # Start pose: a point on the centerline, facing along it (flipped when reversed), plus noise.
        if 's0' in options:
            s0 = options['s0']
        elif self.cfg.start_on_straights:
            s0 = m.straight_middles[rng.integers(len(m.straight_middles))] + rng.uniform(-1, 1) * self.cfg.start_window
        else:
            s0 = rng.uniform(0, self.lap_length)
        s0 %= self.lap_length
        i = int(np.searchsorted(cum_len, s0, side='right') - 1) % len(centerline)
        p, q = centerline[i], centerline[(i + 1) % len(centerline)]
        yaw = np.arctan2(q[1] - p[1], q[0] - p[0])
        left = np.array([-np.sin(yaw), np.cos(yaw)])
        yaw += np.pi if self.reverse else 0.0
        noise = options.get('noise', True)

        # Obstacles: draw this episode's boxes into the map (or restore the empty map).
        if 'obstacles' in options:
            self.boxes = [tuple(b) for b in options['obstacles']]
        else:
            self.boxes = place_boxes(rng, self.cfg.obstacles, centerline, cum_len, m.half_widths, s0, self.reverse,
                                     m.blocked, m.resolution, m.origin, m.island)
        blocked = m.blocked
        if self.boxes:
            box_mask = rasterize(self.boxes, m.blocked.shape, m.resolution, m.origin)
            blocked = m.blocked | box_mask
            track = copy.copy(m.track)
            track.occupancy_map = np.where(box_mask, 0.0, m.track.occupancy_map).astype(np.float32)
            self.sim.sim.set_map(track)
            m.boxes_drawn = True
        elif m.boxes_drawn:
            self.sim.sim.set_map(m.track)
            m.boxes_drawn = False
        self.wall_map = (blocked, m.resolution, m.origin)
        # Start pose: random sideways offset and heading error, redrawn until the car (plus a margin) is clear of
        # walls and boxes; exactly on the centerline if no draw fits.
        x, y = p
        for _ in range(50 if noise else 0):
            lat, dyaw = rng.uniform(-1, 1) * self.cfg.start_lateral, rng.uniform(-1, 1) * self.cfg.start_heading
            if not self._body_hits_wall(*(p + lat * left), yaw + dyaw, self.start_outline):
                (x, y), yaw = p + lat * left, yaw + dyaw
                break
        stopped = not noise or rng.random() < self.cfg.start_stopped_prob
        v0 = 0.0 if stopped else float(rng.uniform(*self.cfg.start_speed))
        # Where each box is along the lap, as distance ahead of the start in the driving direction: passing it
        # earns the PASS reward (and again one lap later).
        lap = cum_len[-1]
        nearest = [int(np.argmin(np.hypot(*(centerline - b[:2]).T))) for b in self.boxes]
        self.next_pass = np.array([((cum_len[i] - s0) * (-1.0 if self.reverse else 1.0)) % lap for i in nearest])
        # Which boxes are on the left of the driving direction (for the left-box bonus).
        self.box_left = np.array([np.cross(centerline[(i + 1) % len(centerline)] - centerline[i],
                                           np.asarray(b[:2]) - centerline[i]) * (-1.0 if self.reverse else 1.0) > 0
                                  for i, b in zip(nearest, self.boxes)], dtype=bool)

        # Full state [x, y, steering, speed, yaw, yaw rate, slip], so the car can start already moving.
        self.sim.reset(options={'states': np.array([[x, y, 0.0, v0, yaw, 0.0, 0.0]])})

        obs, *_ = self.sim.step(np.array([[0.0, v0]]))      # settle step (the reset scan is all zeros), holding v0
        self._draw_lidar_noise()
        self.steer_offset = float(rng.uniform(-1, 1) * self.cfg.steer_offset) if self.cfg.steer_offset else 0.0
        self._read(obs)
        self.prev_obs_scan = self.obs_scan
        self.s = self._frenet()[0]
        self.steps = 0
        self.progress = 0.0                                    # metres along the lap, driving direction
        self.aeb.reset()
        self.prev_steer_action = None
        info = self._info(crashed=False, ds=0.0)
        info['stuck'] = False
        info['obstacles'] = list(self.boxes)
        return self._observation(), info

    def step(self, action):
        action = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        steer, speed = float(action_to_steer(action[0])), float(action_to_speed(action[1]))
        # The AEB judges the same scan the policy just acted on (on the car both nodes get each scan),
        # and the arbiter replaces the policy's command while it fires.
        aeb_stage = self.aeb.update(self.scan, self.speed) if self.cfg.aeb else 0
        if self.cfg.max_speed is not None:
            speed = min(speed, self.cfg.max_speed)
        sent_steer, sent_speed = apply_aeb(aeb_stage, steer, speed)
        pos_before = self.sim.sim.state.standard_state[0][:2].copy()
        direction = self._track_direction()
        # The steering offset applies to every command the car gets, the AEB's too (it is in the servo).
        wheel_steer = float(np.clip(sent_steer + self.steer_offset, -STEER_MAX, STEER_MAX))
        obs, _, _, _, _ = self.sim.step(np.array([[wheel_steer, sent_speed]]))
        self.prev_obs_scan = self.obs_scan
        self._read(obs)
        self.steps += 1

        s_new = self._frenet()[0]
        ds = (s_new - self.s + self.lap_length / 2) % self.lap_length - self.lap_length / 2   # wrap at the lap line
        ds = -ds if self.reverse else ds
        self.s = s_new
        self.progress += ds
        # Rewarded progress: metres the car actually moved along the track direction. Not ds, which counts
        # centerline metres and so pays more per metre driven on the inside of a turn: that made the policy
        # hug the inside (left) wall and drive into boxes on that side (ppo_real1, sim and car, 2026-12-01).
        driven = float(np.dot(self.sim.sim.state.standard_state[0][:2] - pos_before, direction))
        n_passed = n_passed_left = 0
        if len(self.next_pass):
            passed = self.progress >= self.next_pass
            n_passed, n_passed_left = int(passed.sum()), int((passed & self.box_left).sum())
            self.next_pass[passed] += self.lap_length

        crashed = bool(obs['agent_0']['collision']) or self._body_hits_wall()
        # Stuck: the AEB judged this step's scan at (almost) zero speed and stopped the car again.
        stuck = not crashed and aeb_stage == 2 and abs(self.speed) < STOPPED_SPEED
        terminated = crashed or stuck
        truncated = not terminated and self.steps >= self.max_steps
        info = self._info(crashed=crashed, ds=ds)
        info['stuck'] = stuck
        # Steering change of the policy's own action (not of what the AEB sent), 0 on the first step.
        steer_change = 0.0 if self.prev_steer_action is None else abs(float(action[0]) - self.prev_steer_action)
        self.prev_steer_action = float(action[0])
        # Clearance: lidar range minus the lidar-to-body distance per beam (the sim's own collision geometry).
        clearance = float(np.min(self.clean_scan - self.sim.sim.scan_cache[0].side_distances))
        info['clearance'], info['passed'] = clearance, n_passed
        info['driven'] = driven
        reward, info['reward_terms'] = compute_reward(driven, crashed, stuck, aeb_stage, info['ey'], self._half_width(),
                                                      steer_change, clearance, n_passed, self.cfg.reward,
                                                      n_passed_left)
        info['steer'], info['speed_cmd'] = steer, speed           # what the policy asked for
        info['aeb_stage'] = aeb_stage                              # 0 none, 1 slow (0.85 m/s), 2 stop
        return self._observation(), reward, terminated, truncated, info

    # ------------------------------------------------------------------ helpers

    def _observation(self):
        return make_observation(self.obs_scan, self.prev_obs_scan, self.speed, self.yaw_rate)

    def _read(self, obs):
        """Sim output -> self.clean_scan (the sim's perfect scan: clearance), self.scan (with the lidar's errors:
        what the AEB sees), self.obs_scan (plus false short readings: what the policy sees), speed and yaw rate."""
        self.clean_scan, self.speed, self.yaw_rate = self._unpack(obs)
        self.scan = self.obs_scan = self.clean_scan
        n = self.noise
        if n is None:
            return
        rng = self.np_random
        scan = np.roll(self.clean_scan, n['shift']) * n['scale']
        scan = scan + rng.normal(0.0, n['std'], scan.shape)
        p_drop = np.where(self.clean_scan > n['far_range'], n['dropout'] + n['far_dropout'], n['dropout'])
        scan[rng.random(scan.shape) < p_drop] = NO_RETURN
        self.scan = scan.astype(np.float32)
        self.obs_scan = self.scan
        if rng.random() < n['ghost']:
            width = int(rng.integers(1, 16))
            side = 1 if rng.random() < 0.5 else -1                    # left half or right half of the scan
            centre = len(scan) // 2 + side * int(rng.integers(160, len(scan) // 2 - width))   # > 40 deg off ahead
            ghost = self.scan.copy()
            ghost[centre:centre + width] = rng.uniform(*self.cfg.lidar_noise.ghost_ranges, width)
            self.obs_scan = ghost

    def _draw_lidar_noise(self):
        """This episode's lidar errors (DriveConfig.lidar_noise), or None when it is off."""
        c, rng = self.cfg.lidar_noise, self.np_random
        self.noise = None if not c.enabled() else {
            'std': rng.uniform(*c.noise_std), 'dropout': rng.uniform(*c.dropout),
            'far_dropout': rng.uniform(*c.far_dropout), 'far_range': rng.uniform(*c.far_range),
            'scale': 1.0 + rng.uniform(-c.scale, c.scale), 'shift': int(rng.integers(-c.shift_beams, c.shift_beams + 1)),
            'ghost': rng.uniform(*c.ghost_prob)}

    @staticmethod
    def _unpack(obs):
        st = obs['agent_0']['std_state']           # [x, y, steering angle, speed, yaw, yaw rate, slip]
        return np.asarray(obs['agent_0']['scan'], dtype=np.float32), float(st[3]), float(st[5])

    def _frenet(self):
        """(s, ey) on the map's centerline; ey > 0 = left of the centerline direction."""
        s, ey, _ = self.sim.sim.state.frenet[0]
        return float(s), float(ey)

    def _info(self, crashed, ds):
        s, ey = self._frenet()
        st = self.sim.sim.state.standard_state[0]
        return {
            'map': os.path.relpath(self.map_path, MAPS_DIR),
            'reverse': self.reverse,
            'ds': ds,                                   # m this step, along the lap in the driving direction
            'progress': self.progress,                  # m since reset
            'laps': self.progress / self.lap_length,
            'ey': -ey if self.reverse else ey,          # m, + = left of the driving direction
            'speed': self.speed,
            'crashed': crashed,
            'x': float(st[0]), 'y': float(st[1]), 'yaw': float(st[4]),
        }

    def _track_direction(self):
        """Unit vector of the track direction (the driving direction) at the car's position along the lap."""
        c = self.centerline
        i = int(np.searchsorted(self.cum_len, self.s % self.lap_length, side='right') - 1) % len(c)
        t = c[(i + 1) % len(c)] - c[i]
        t = t / np.linalg.norm(t)
        return -t if self.reverse else t

    def _half_width(self):
        """Half the track width at the car's position along the lap (wall clearance of the nearest centerline point)."""
        i = int(np.searchsorted(self.cum_len, self.s % self.lap_length, side='right') - 1) % len(self.half_widths)
        return self.half_widths[i]

    def _body_hits_wall(self, x=None, y=None, yaw=None, outline=None):
        """True if any point of the car's outline is on a blocked pixel (or off the map). Default: the current
        pose and the real body; reset passes a candidate start pose and a body grown by a margin."""
        if x is None:
            x, y, yaw = self.sim.sim.state.standard_state[0][[0, 1, 4]]
        outline = self.body_outline if outline is None else outline
        c, s = np.cos(yaw), np.sin(yaw)
        pts = outline @ np.array([[c, s], [-s, c]]) + (x, y)      # rotate, then move to the pose
        blocked, resolution, origin = self.wall_map
        col = np.floor((pts[:, 0] - origin[0]) / resolution).astype(int)
        row = np.floor((pts[:, 1] - origin[1]) / resolution).astype(int)
        inside = (row >= 0) & (row < blocked.shape[0]) & (col >= 0) & (col < blocked.shape[1])
        return bool(not inside.all() or blocked[row, col].any())

    def _get_sim(self, path):
        """Everything the env needs about one map (MapData), built the first time the map is used and then kept."""
        if path not in self._sims:
            track = load_track(path)
            centerline = np.loadtxt(os.path.splitext(path)[0] + '_centerline.csv', delimiter=',', skiprows=1)
            seg = np.linalg.norm(np.diff(np.vstack([centerline, centerline[:1]]), axis=0), axis=1)
            cum_len = np.r_[0.0, np.cumsum(seg)]
            blocked = track.occupancy_map == 0                                  # row 0 = bottom
            resolution, origin = track.spec.resolution, tuple(track.spec.origin[:2])
            # Half width along the centerline: distance from each centerline point to the nearest wall.
            clearance = distance_transform_edt(~blocked) * resolution
            col = np.clip(((centerline[:, 0] - origin[0]) / resolution).astype(int), 0, clearance.shape[1] - 1)
            row = np.clip(((centerline[:, 1] - origin[1]) / resolution).astype(int), 0, clearance.shape[0] - 1)
            self._sims[path] = MapData(make_f110_env(track, self.cfg.steer_delay_steps), track, centerline, cum_len,
                                       blocked, resolution, origin, clearance[row, col], island_pixel(blocked),
                                       straight_middles(centerline, cum_len))
        return self._sims[path]


@dataclass
class MapData:
    """One map, loaded once: its simulator and what reset/step need about it."""
    env: object                  # f1tenth_gym F110Env for this map
    track: object                # the empty Track (restored when an episode has no boxes)
    centerline: np.ndarray       # (N, 2) m, nominal direction
    cum_len: np.ndarray          # (N + 1,) m along the centerline, last = lap length
    blocked: np.ndarray          # bool grid of the empty map, row 0 = bottom
    resolution: float
    origin: tuple
    half_widths: np.ndarray      # (N,) m, wall clearance at each centerline point
    island: tuple                # (row, col) of a pixel of the island, for the passability check
    straight_middles: tuple      # s (m) of the middle of the two straights (straight_middles)
    boxes_drawn: bool = False    # the simulator currently has boxes drawn in


def straight_middles(centerline, cum_len, window=1.0):
    """s (m) of the middles of the two straights: where the centerline curves least (curvature averaged over
    +-window m), once in each half of the lap. On the real track these are the middles of the two long sides
    (s = 5.7 and 17.1 m), where the car is put down to start."""
    seg = np.diff(cum_len)
    heading = np.unwrap(np.arctan2(*np.diff(np.vstack([centerline, centerline[:1]]), axis=0).T[::-1]))
    curvature = np.abs(np.gradient(heading) / seg)
    n = max(1, int(round(window / np.mean(seg))))
    smooth = np.convolve(np.r_[curvature[-n:], curvature, curvature[:n]], np.ones(2 * n + 1) / (2 * n + 1), 'valid')
    s = cum_len[:-1]
    first = int(np.argmin(smooth))
    opposite = np.abs(((s - s[first]) % cum_len[-1]) - cum_len[-1] / 2) < cum_len[-1] / 4   # the other half of the lap
    second = int(np.flatnonzero(opposite)[np.argmin(smooth[opposite])])
    return float(s[first]), float(s[second])


def car_outline(spacing=0.01, margin=0.0):
    """Points (N, 2) every `spacing` m around the car body, relative to the sim's pose (the centre of mass,
    x forward, y left). Same rectangle as f1tenth_gym's collision body: length x width, centred
    collision_body_center_x ahead of the rear axle, i.e. -lr + collision_body_center_x from the pose.
    margin grows the rectangle by that much on every side."""
    from f1tenth_gym.envs.dynamic_models import get_f1tenth_vehicle_parameters

    p = get_f1tenth_vehicle_parameters()
    cx = -p.lr + p.collision_body_center_x
    back, front, half_w = cx - p.length / 2 - margin, cx + p.length / 2 + margin, p.width / 2 + margin
    xs = np.arange(back, front + 1e-9, spacing)
    ys = np.arange(-half_w, half_w + 1e-9, spacing)
    return np.r_[np.c_[xs, np.full_like(xs, half_w)], np.c_[xs, np.full_like(xs, -half_w)],
                 np.c_[np.full_like(ys, back), ys], np.c_[np.full_like(ys, front), ys]]


def make_f110_env(track, steer_delay_steps=0):
    """An f1tenth_gym F110Env set up like the car: 1081-beam lidar, 26 ms steps, Frenet frame on."""
    from f1tenth_gym.envs import F110Env
    from f1tenth_gym.envs.action import LongitudinalActionType, SteerActionType
    from f1tenth_gym.envs.dynamic_models import DynamicModel, get_f1tenth_vehicle_parameters
    from f1tenth_gym.envs.env_config import (ControlConfig, EnvConfig, LoopCounterMode, ObservationConfig,
                                             ResetConfig, SimulationConfig)
    from f1tenth_gym.envs.integrators import IntegratorType
    from f1tenth_gym.envs.lidar import LiDARConfig
    from f1tenth_gym.envs.observation import ObservationType
    from f1tenth_gym.envs.reset import ResetStrategy

    config = EnvConfig(
        map_name=track, map_scale=1.0, params=get_f1tenth_vehicle_parameters(), num_agents=1,
        control_config=ControlConfig(longitudinal_mode=LongitudinalActionType.SPEED,
                                     steering_mode=SteerActionType.STEERING_ANGLE,
                                     steer_delay_steps=steer_delay_steps),
        simulation_config=SimulationConfig(timestep=DT, integrator_timestep=DT / SUBSTEPS,
                                           integrator=IntegratorType.RK4, dynamics_model=DynamicModel.ST,
                                           loop_counter=LoopCounterMode.FRENET_BASED, compute_frenet_frame=True,
                                           max_laps=None),
        observation_config=ObservationConfig(type=ObservationType.DIRECT),
        reset_config=ResetConfig(strategy=ResetStrategy.MAP_RANDOM_STATIC),   # unused: poses are always given
        lidar_config=LiDARConfig(enabled=True, num_beams=N_BEAMS, range_min=0.0, range_max=LIDAR_RANGE,
                                 angle_min=np.deg2rad(-135), angle_max=np.deg2rad(135), noise_std=0.0,
                                 base_link_to_lidar_tf=(LIDAR_X, 0.0, 0.0)),
        render_enabled=False)
    return F110Env(config=config, render_mode=None)
