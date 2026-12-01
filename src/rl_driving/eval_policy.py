"""Evaluate a driving policy on a fixed set of simulator episodes (plan step 7).

The same episodes every time (seeded), so bc_v2 and every RL checkpoint are compared on exactly the
same starts and obstacle layouts. The policy acts deterministically, with the car's AEB on, as when deployed.

Episode set (EPISODE_SECONDS each):
    real track (the main score, the user's priority): real_track, both directions,
        REAL_EMPTY starts without obstacles + REAL_LAYOUTS seeded obstacle layouts
    generalisation: the held-out eval maps (real_variants/eval_*, random/eval_*: never trained on),
        both directions, GEN_EMPTY start without obstacles + GEN_LAYOUTS layouts each
Obstacle layouts come from rl_driving.obstacles.place_boxes with prob 1 (always boxes) and a fixed seed
per episode, so they change only if obstacles.py or its config changes (then re-run the baseline too).

Per episode: how it ended (time limit = success, crash, stuck behind the AEB), laps, first-lap time,
AEB stage 1/2 share of steps, mean speed, mean |offset from the centerline| / half width, return.
Results: a table per group, and a JSON with every episode (default checkpoints/eval/<policy name>.json).

Usage (from the repo root, sim venv):
    ~/sim_ws/.venv/bin/python src/rl_driving/eval_policy.py checkpoints/bc_v2.npz [--workers 8] [--out results.json]
"""
import argparse
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

REPO_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # src/<package>/ -> repo root
sys.path.insert(0, os.path.join(REPO_DIR, 'src'))
from driving_common.numpy_policy import NumpyPolicy  # noqa: E402
from driving_common.preprocess import speed_to_action  # noqa: E402
from rl_driving.env import DT, MAPS_DIR, DriveConfig, DriveEnv, map_paths  # noqa: E402
from rl_driving.obstacles import ObstacleConfig, place_boxes  # noqa: E402

EPISODE_SECONDS = 60.0
REAL_EMPTY, REAL_LAYOUTS = 3, 20     # per direction on real_track
GEN_EMPTY, GEN_LAYOUTS = 1, 2        # per direction on each held-out map
SEED = 12345


def eval_maps():
    return ([os.path.join(MAPS_DIR, 'real_track.yaml')] + map_paths('real_variants', 'eval')
            + map_paths('random', 'eval'))


def build_episodes(env):
    """The fixed episode list: dicts with map, group, reverse, s0 and the boxes."""
    episodes = []
    real = os.path.join(MAPS_DIR, 'real_track.yaml')
    for path in eval_maps():
        group = 'real_track' if path == real else 'generalisation'
        n_empty, n_layouts = (REAL_EMPTY, REAL_LAYOUTS) if path == real else (GEN_EMPTY, GEN_LAYOUTS)
        m = env._get_sim(path)
        for reverse in (False, True):
            for k in range(n_empty + n_layouts):
                rng = np.random.default_rng([SEED, len(episodes)])
                s0 = float(rng.uniform(0, m.cum_len[-1]))
                boxes = [] if k < n_empty else place_boxes(
                    rng, ObstacleConfig(prob=1.0), m.centerline, m.cum_len, m.half_widths, s0, reverse,
                    m.blocked, m.resolution, m.origin, m.island)
                episodes.append({'id': len(episodes), 'group': group, 'map': os.path.relpath(path, MAPS_DIR),
                                 'reverse': reverse, 's0': s0, 'obstacles': boxes})
    return episodes


_env, _policy = None, None


def _init_worker(policy_path, steer_delay, max_speed=None):
    global _env, _policy, _max_speed_action
    _max_speed_action = None if max_speed is None else float(speed_to_action(max_speed))
    _env = DriveEnv(DriveConfig(maps=[(p, 1.0) for p in eval_maps()], episode_seconds=EPISODE_SECONDS,
                                steer_delay_steps=steer_delay))
    _policy = NumpyPolicy.load(policy_path)


def run_episode(ep):
    env = _env
    obs, _ = env.reset(seed=0, options={'map': os.path.join(MAPS_DIR, ep['map']), 'reverse': ep['reverse'],
                                        's0': ep['s0'], 'noise': False, 'obstacles': ep['obstacles']})
    steps, ret, first_lap, aeb = 0, 0.0, None, np.zeros(3)
    speeds, offsets = [], []
    done = False
    while not done:
        action = np.array(_policy(obs), dtype=np.float32)
        if _max_speed_action is not None:                 # like the ROS node's max_speed cap
            action[1] = min(action[1], _max_speed_action)
        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        steps += 1
        ret += reward
        aeb[info['aeb_stage']] += 1
        speeds.append(info['speed'])
        offsets.append(min(abs(info['ey']) / env._half_width(), 1.0))
        if first_lap is None and info['laps'] >= 1.0:
            first_lap = steps * DT
    end = 'crash' if info['crashed'] else 'stuck' if info['stuck'] else 'time'
    return dict(ep, end=end, seconds=steps * DT, laps=info['laps'], progress_m=info['progress'], ret=ret,
                first_lap_s=first_lap, aeb1=aeb[1] / steps, aeb2=aeb[2] / steps,
                speed=float(np.mean(speeds)), offset=float(np.mean(offsets)))


def summarize(rows):
    n = len(rows)
    ok = [r for r in rows if r['end'] == 'time']
    km = sum(max(r['progress_m'], 0.0) for r in rows) / 1000
    laps = [r['first_lap_s'] for r in rows if r['first_lap_s'] is not None]
    return {
        'episodes': n,
        'success': len(ok) / n,                                   # no crash and not stuck for the whole episode
        'crash': sum(r['end'] == 'crash' for r in rows) / n,
        'stuck': sum(r['end'] == 'stuck' for r in rows) / n,
        'failures_per_km': (n - len(ok)) / km if km > 0 else float('inf'),
        'laps': float(np.mean([r['laps'] for r in rows])),       # per episode, until it ends (max ~3.5 in 60 s)
        'first_lap_s': float(np.mean(laps)) if laps else None,
        'aeb1': float(np.mean([r['aeb1'] for r in rows])),
        'aeb2': float(np.mean([r['aeb2'] for r in rows])),
        'speed': float(np.mean([r['speed'] for r in rows])),
        'offset': float(np.mean([r['offset'] for r in rows])),
        'return': float(np.mean([r['ret'] for r in rows])),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('policy', help='exported policy (.npz, NumpyPolicy format)')
    parser.add_argument('--workers', type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument('--steer-delay', type=int, default=0, help='steering delay in env steps (26 ms each)')
    parser.add_argument('--max-speed', type=float, help='cap the speed (m/s) like the ROS node\'s max_speed')
    parser.add_argument('--out', help='JSON results (default checkpoints/eval/<policy name>.json)')
    args = parser.parse_args()
    out = args.out or os.path.join(REPO_DIR, 'checkpoints', 'eval',
                                   os.path.splitext(os.path.basename(args.policy))[0] + '.json')

    episodes = build_episodes(DriveEnv(DriveConfig(maps=[(p, 1.0) for p in eval_maps()])))
    t0 = time.perf_counter()
    with Pool(args.workers, initializer=_init_worker, initargs=(os.path.abspath(args.policy), args.steer_delay, args.max_speed)) as pool:
        rows = pool.map(run_episode, episodes, chunksize=1)
    print(f'{len(rows)} episodes of {EPISODE_SECONDS:.0f} s in {time.perf_counter() - t0:.0f} s '
          f'({args.workers} workers), policy {args.policy}\n')

    groups = {}
    for r in rows:
        boxes = 'obstacles' if r['obstacles'] else 'empty'
        direction = 'CW' if r['reverse'] else 'CCW'
        for key in [(r['group'], direction, boxes), (r['group'], 'all', 'all')]:
            groups.setdefault(' / '.join(key), []).append(r)
    summary = {k: summarize(v) for k, v in groups.items()}

    print(f'{"group":38s} {"n":>3s} {"success":>7s} {"crash":>6s} {"stuck":>6s} {"fail/km":>7s} {"laps":>5s} '
          f'{"lap s":>6s} {"AEB1":>5s} {"AEB2":>5s} {"m/s":>5s} {"offset":>6s} {"return":>7s}')
    for k in sorted(summary):
        s = summary[k]
        lap = f'{s["first_lap_s"]:6.1f}' if s['first_lap_s'] else '     -'
        print(f'{k:38s} {s["episodes"]:3d} {s["success"]*100:6.0f}% {s["crash"]*100:5.0f}% {s["stuck"]*100:5.0f}% '
              f'{s["failures_per_km"]:7.1f} {s["laps"]:5.2f} {lap} {s["aeb1"]*100:4.0f}% {s["aeb2"]*100:4.0f}% '
              f'{s["speed"]:5.2f} {s["offset"]:6.2f} {s["return"]:7.1f}')
    print('\nsuccess = drove the whole episode without crashing or getting stuck; offset = mean |distance from the '
          'centerline| / half the track width (0 = centre, 1 = wall); laps = per episode; lap s = time of the first full lap')

    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, 'w') as f:
        json.dump({'policy': args.policy, 'episode_seconds': EPISODE_SECONDS, 'summary': summary,
                   'episodes': rows}, f, indent=1)
    print(f'saved {out}')


if __name__ == '__main__':
    main()
