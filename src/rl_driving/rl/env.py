"""The RL environment: f1tenth_gym wrapped so PPO sees exactly what the car's network sees.

PPO talks to it through two calls (the gymnasium API):
    reset()      -> observation, info              start a new episode
    step(action) -> observation, reward, terminated, truncated, info

Observation: make_observation(scan, previous scan, speed, yaw rate), the SAME function BC training and
             the ROS node on the car use (rl_driving.preprocess), so the policy sees identical inputs.
Action:      2 numbers in [-1, 1] -> steering and speed with action_to_steer / action_to_speed, the
             same mapping as BC (steering +-0.42 rad, speed 0.5-2.0 m/s).
Time:        one step = one lidar scan period on the car (DT = 26 ms), simulated as SUBSTEPS physics steps.
Episodes:    reset picks a map (weighted), a direction and a start pose on the centerline. The episode
             ends with terminated=True on a collision and truncated=True at the time limit (2 minutes). These are
             different for PPO: after a crash there is no future reward; at the time limit there would
             have been, so the critic's estimate is used instead.
Reward:      0 for now (step 5). info has what it will be built from: progress along the lap in the
             driving direction, the sideways offset, laps, map and direction.

f1tenth_gym details handled here (found while building the maps, see CLAUDE.md):
    - max_laps defaults to 1 (the episode would end after one lap): set to None.
    - the observation from reset has an all-zero scan: one zero-speed settle step after reset.
    - the sim's own random reset can put the car outside the track: start poses come from the centerline.
    - the sim detects collisions only along lidar beams (a beam shorter than the lidar-to-body distance).
      The lidar covers +-135 deg, so the rear end and the back of each side are never checked: 46% of the
      car's outline with LIDAR_X = 0.104. A policy could learn to clip walls with the back of the car.
      So the env also checks the whole outline against the map (_body_hits_wall); either one is a crash.
"""
import os
from dataclasses import dataclass, field

import gymnasium as gym
import numpy as np

from ..preprocess import OBS_DIM, action_to_speed, action_to_steer, make_observation
from .tracks import load_track

REPO_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
MAPS_DIR = os.path.join(REPO_DIR, 'rl', 'tracks', 'maps')

DT = 0.026            # s per step: the car's lidar scan period (~38 Hz)
SUBSTEPS = 4          # physics steps per env step (6.5 ms each)
N_BEAMS = 1081        # lidar like the car: -135..+135 deg, 30 m
LIDAR_RANGE = 30.0
# Lidar position ahead of the sim's reference point. The ST model's pose is the centre of mass, which is
# lr = 0.171 m ahead of the rear axle. The standard F1TENTH lidar sits 0.275 m ahead of the rear axle
# (not yet measured on our car), so 0.275 - 0.171 = 0.104 m ahead of the centre of mass.
LIDAR_X = 0.104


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
class DriveConfig:
    maps: list = field(default_factory=default_train_maps)   # [(yaml path, weight)]
    reverse_prob: float = 0.5        # chance of driving against the centerline direction (clockwise)
    episode_seconds: float = 120.0   # time limit (about 6-7 laps of the real track)
    start_lateral: float = 0.15      # m, start up to this far left/right of the centerline
    start_heading: float = 0.15      # rad, start heading up to this far off the track direction
    steer_delay_steps: int = 0       # steering delay in env steps (domain randomization, step 10)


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
        self._sims = {}        # yaml path -> (F110Env, centerline, cumulative length, map); built on first use
        self.sim = None
        self.body_outline = car_outline()

    # ------------------------------------------------------------------ gymnasium API

    def reset(self, seed=None, options=None):
        """options (all optional, for evaluation): 'map' (yaml path), 'reverse' (bool), 's0' (start
        position along the centerline in metres), 'noise' (False = exactly on the centerline)."""
        super().reset(seed=seed)
        options = options or {}
        rng = self.np_random
        path = options.get('map') or self.map_paths[rng.choice(len(self.map_paths), p=self.map_weights)]
        self.sim, centerline, cum_len, self.wall_map = self._get_sim(path)
        self.map_path = path
        self.reverse = bool(options.get('reverse', rng.random() < self.cfg.reverse_prob))
        self.lap_length = cum_len[-1]

        # Start pose: a point on the centerline, facing along it (flipped when reversed), plus noise.
        s0 = options.get('s0', rng.uniform(0, self.lap_length)) % self.lap_length
        i = int(np.searchsorted(cum_len, s0, side='right') - 1) % len(centerline)
        p, q = centerline[i], centerline[(i + 1) % len(centerline)]
        yaw = np.arctan2(q[1] - p[1], q[0] - p[0])
        left = np.array([-np.sin(yaw), np.cos(yaw)])
        noise = options.get('noise', True)
        lateral = rng.uniform(-1, 1) * self.cfg.start_lateral if noise else 0.0
        yaw += (np.pi if self.reverse else 0.0) + (rng.uniform(-1, 1) * self.cfg.start_heading if noise else 0.0)
        x, y = p + lateral * left
        self.sim.reset(options={'poses': np.array([[x, y, yaw]])})

        obs, *_ = self.sim.step(np.array([[0.0, 0.0]]))     # settle step: the reset scan is all zeros
        self.scan, self.speed, self.yaw_rate = self._unpack(obs)
        self.prev_scan = self.scan
        self.s = self._frenet()[0]
        self.steps = 0
        self.progress = 0.0                                    # metres along the lap, driving direction
        return self._observation(), self._info(crashed=False, ds=0.0)

    def step(self, action):
        action = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        steer, speed = float(action_to_steer(action[0])), float(action_to_speed(action[1]))
        obs, _, _, _, _ = self.sim.step(np.array([[steer, speed]]))
        self.prev_scan = self.scan
        self.scan, self.speed, self.yaw_rate = self._unpack(obs)
        self.steps += 1

        s_new = self._frenet()[0]
        ds = (s_new - self.s + self.lap_length / 2) % self.lap_length - self.lap_length / 2   # wrap at the lap line
        ds = -ds if self.reverse else ds
        self.s = s_new
        self.progress += ds

        crashed = bool(obs['agent_0']['collision']) or self._body_hits_wall()
        terminated = crashed
        truncated = not terminated and self.steps >= self.max_steps
        reward = 0.0                                           # step 5
        info = self._info(crashed=crashed, ds=ds)
        info['steer'], info['speed_cmd'] = steer, speed
        return self._observation(), reward, terminated, truncated, info

    # ------------------------------------------------------------------ helpers

    def _observation(self):
        return make_observation(self.scan, self.prev_scan, self.speed, self.yaw_rate)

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

    def _body_hits_wall(self):
        """True if any point of the car's outline is on a blocked pixel (or off the map)."""
        x, y, yaw = self.sim.sim.state.standard_state[0][[0, 1, 4]]
        c, s = np.cos(yaw), np.sin(yaw)
        pts = self.body_outline @ np.array([[c, s], [-s, c]]) + (x, y)      # rotate, then move to the pose
        blocked, resolution, origin = self.wall_map
        col = np.floor((pts[:, 0] - origin[0]) / resolution).astype(int)
        row = np.floor((pts[:, 1] - origin[1]) / resolution).astype(int)
        inside = (row >= 0) & (row < blocked.shape[0]) & (col >= 0) & (col < blocked.shape[1])
        return bool(not inside.all() or blocked[row, col].any())

    def _get_sim(self, path):
        """The f1tenth_gym simulator for one map, built the first time the map is used and then kept."""
        if path not in self._sims:
            track = load_track(path)
            centerline = np.loadtxt(os.path.splitext(path)[0] + '_centerline.csv', delimiter=',', skiprows=1)
            seg = np.linalg.norm(np.diff(np.vstack([centerline, centerline[:1]]), axis=0), axis=1)
            cum_len = np.r_[0.0, np.cumsum(seg)]
            wall_map = (track.occupancy_map == 0, track.spec.resolution, track.spec.origin[:2])  # row 0 = bottom
            self._sims[path] = (make_f110_env(track, self.cfg.steer_delay_steps), centerline, cum_len, wall_map)
        return self._sims[path]


def car_outline(spacing=0.01):
    """Points (N, 2) every `spacing` m around the car body, relative to the sim's pose (the centre of mass,
    x forward, y left). Same rectangle as f1tenth_gym's collision body: length x width, centred
    collision_body_center_x ahead of the rear axle, i.e. -lr + collision_body_center_x from the pose."""
    from f1tenth_gym.envs.dynamic_models import get_f1tenth_vehicle_parameters

    p = get_f1tenth_vehicle_parameters()
    cx = -p.lr + p.collision_body_center_x
    back, front, half_w = cx - p.length / 2, cx + p.length / 2, p.width / 2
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
