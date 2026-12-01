"""Make variants of the real track for RL training (plan step 3b).

Why: maps/real_track is an estimate (sketch measurements, the chosen outer-wall shape), and the
physical track is set up slightly differently from day to day. Training on one exact map lets the
policy memorise its distances; training on variants makes it react to what the lidar shows.

Each variant, from the committed real_track files only:
    1. the real centerline, stretched by its own factor along x and along y (STRETCH)
    2. plus smooth sideways bends: a few slow waves around the lap (BEND_*), so straights curve a
       little and corners get tighter or looser
    3. the real width profile (2 x distance to the nearest wall at each centerline point), times one
       factor for the whole lap (WIDTH_SCALE) and a slow wobble along it (WIDTH_WOBBLE), never below RULES.min_width
    4. walls drawn as a band around the new centerline (track_tools.build_band_track), then the centerline is
       re-centred halfway between the new walls and checked against RULES
A variant is rejected and re-drawn if the band overlaps itself (not exactly one island), is too narrow,
is too wide (the island has shrunk away at an end, leaving a wide open area), or has a turn too tight
to drive (track_tools.TrackRules). Final check: check_track.py --driver pp in both directions.
Both driving directions come from the env, not from separate files.

Output: src/rl_driving/tracks/maps/real_variants/{train,eval}_NNN.{png,yaml}, *_centerline.csv, plus previews/real_variants.png.
Train and eval variants use separate seeds, so the eval maps are never trained on.
Usage (from the repo root): ~/sim_ws/.venv/bin/python src/rl_driving/tracks/make_track_variants.py [--train 30 --eval 5]
"""
import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))                 # src/rl_driving/tracks/
REPO_DIR = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, os.path.join(REPO_DIR, 'src'))
from rl_driving.tracks import read_map  # noqa: E402
from track_tools import (TrackRules, build_band_track, closed_length, closed_normals,  # noqa: E402
                         save_previews, smooth_periodic, width_along, write_track)

SOURCE = os.path.join(HERE, 'maps', 'real_track.yaml')
OUT_DIR = os.path.join(HERE, 'maps', 'real_variants')

STRETCH = (0.88, 1.12)      # factor along x and (separately) along y
BEND_CYCLES = 5             # sideways bends: waves with 1..5 cycles per lap
BEND_MAX = 0.25             # m, largest sideways shift of the centerline
WIDTH_SCALE = (0.8, 1.2)    # whole-lap width factor (real width: 1.35-1.60 m)
WIDTH_WOBBLE = 0.10         # +-10% slow variation of the width along the lap
RULES = TrackRules()        # width 1.1-2.0 m (real 1.35-1.60 m, x 1.2 = 1.92), tightest turn >= 0.5 m (real 0.64 m),
                            # outer-wall radius there >= 1.3 m (real 1.42 m); see track_tools.TrackRules
SEED_TRAIN, SEED_EVAL = 1000, 9000


def make_variant(rng, centerline, widths, resolution):
    """One random variant, or None if it fails the checks. Returns (free, grid, centerline, info)."""
    sx, sy = rng.uniform(*STRETCH, size=2)
    cl = centerline * [sx, sy]
    cl = cl + smooth_periodic(len(cl), rng, BEND_CYCLES, rng.uniform(0, BEND_MAX))[:, None] * closed_normals(cl)
    w = widths * rng.uniform(*WIDTH_SCALE) * (1 + smooth_periodic(len(cl), rng, 3, WIDTH_WOBBLE))
    w = np.maximum(w, RULES.min_width)
    built = build_band_track(cl, w, resolution, RULES)
    if built is None:
        return None
    built[3]['stretch'] = (sx, sy)
    return built


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--train', type=int, default=30, help='number of training variants')
    parser.add_argument('--eval', type=int, default=5, help='number of held-out evaluation variants')
    args = parser.parse_args()

    free, grid, centerline = read_map(SOURCE)
    widths = width_along(free, grid, centerline)
    print(f'real_track: width {widths.min():.2f}-{widths.max():.2f} m, lap {closed_length(centerline):.2f} m')

    made = []
    for split, count, seed in [('train', args.train, SEED_TRAIN), ('eval', args.eval, SEED_EVAL)]:
        rng = np.random.default_rng(seed)
        rejected = 0
        for i in range(count):
            while (variant := make_variant(rng, centerline, widths, grid.resolution)) is None:
                rejected += 1
            v_free, v_grid, v_cl, info = variant
            name = f'{split}_{i:03d}'
            write_track(OUT_DIR, name, v_free, v_grid, v_cl)
            made.append((name, v_free, v_grid, v_cl))
            print(f'{name}: stretch x {info["stretch"][0]:.2f} y {info["stretch"][1]:.2f} | '
                  f'width {info["width"][0]:.2f}-{info["width"][1]:.2f} m | tightest turn {info["radius"]:.2f} m | '
                  f'lap {info["length"]:.2f} m')
        print(f'{split}: {count} variants written, {rejected} rejected and re-drawn')
    save_previews(made, os.path.join(HERE, 'maps', 'previews', 'real_variants.png'))


if __name__ == '__main__':
    main()
