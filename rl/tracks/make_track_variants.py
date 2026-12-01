"""Make variants of the real track for RL training (plan step 3b).

Why: maps/real_track is an estimate (sketch measurements, the chosen outer-wall shape), and the
physical track is set up slightly differently from day to day. Training on one exact map lets the
policy memorise its distances; training on variants makes it react to what the lidar shows.

Each variant, from the committed real_track files only:
    1. the real centerline, stretched by its own factor along x and along y (STRETCH)
    2. plus smooth sideways bends: a few slow waves around the lap (BEND_*), so straights curve a
       little and corners get tighter or looser
    3. the real width profile (2 x distance to the nearest wall at each centerline point), times one
       factor for the whole lap (WIDTH_SCALE) and a slow wobble along it (WIDTH_WOBBLE), never below MIN_WIDTH
    4. walls drawn as a band around the new centerline (tracks.band_track), then the centerline is
       re-centred halfway between the new walls (tracks.centerline_between)
A variant is rejected and re-drawn if the band overlaps itself (not exactly one island), is too narrow,
is too wide (the island has shrunk away at an end, leaving a wide open area), or has a turn too tight
to drive (MIN_RADIUS, MIN_OUTER_RADIUS). Final check: check_track.py --driver pp in both directions.
Both driving directions come from the env, not from separate files.

Output: rl/tracks/maps/real_variants/{train,eval}_NNN.{png,yaml}, *_centerline.csv, plus previews/real_variants.png.
Train and eval variants use separate seeds, so the eval maps are never trained on.
Usage (from the repo root): ~/sim_ws/.venv/bin/python rl/tracks/make_track_variants.py [--train 30 --eval 5]
"""
import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))                 # rl/tracks/
REPO_DIR = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(REPO_DIR, 'src'))
from rl_driving.rl.tracks import read_map  # noqa: E402
from track_tools import (band_track, centerline_between, closed_length, closed_normals,  # noqa: E402
                         smooth_periodic, split_walls, turn_radii, width_along, write_track)

SOURCE = os.path.join(HERE, 'maps', 'real_track.yaml')
OUT_DIR = os.path.join(HERE, 'maps', 'real_variants')

STRETCH = (0.88, 1.12)      # factor along x and (separately) along y
BEND_CYCLES = 5             # sideways bends: waves with 1..5 cycles per lap
BEND_MAX = 0.25             # m, largest sideways shift of the centerline
WIDTH_SCALE = (0.8, 1.2)    # whole-lap width factor (real width: 1.35-1.60 m)
WIDTH_WOBBLE = 0.10         # +-10% slow variation of the width along the lap
MIN_WIDTH = 1.1             # m, about 3.5 car widths
MAX_WIDTH = 2.0             # m; wider means the island has shrunk away at an end (real max 1.6 m x 1.2)
MIN_RADIUS = 0.5            # m, tightest centerline turn (real track 0.64 m). The car's own turning radius at
                            # full lock is ~0.74 m, so it needs the width to cut the corner; pure pursuit
                            # crashed on a 0.45 m variant and managed 0.52 m
MIN_OUTER_RADIUS = 1.3      # m, radius + half width at the tightest turn: room on the outside to swing wide.
                            # Real track 1.42 m; pure pursuit managed 1.32 m and crashed at 1.24 m
SEED_TRAIN, SEED_EVAL = 1000, 9000


def make_variant(rng, centerline, widths, resolution):
    """One random variant, or None if it fails the checks. Returns (free, grid, centerline, info)."""
    sx, sy = rng.uniform(*STRETCH, size=2)
    cl = centerline * [sx, sy]
    cl = cl + smooth_periodic(len(cl), rng, BEND_CYCLES, rng.uniform(0, BEND_MAX))[:, None] * closed_normals(cl)
    w = widths * rng.uniform(*WIDTH_SCALE) * (1 + smooth_periodic(len(cl), rng, 3, WIDTH_WOBBLE))
    w = np.maximum(w, MIN_WIDTH)

    free, grid = band_track(cl, w, resolution)
    island, outside, n_islands = split_walls(free)
    if n_islands != 1:
        return None
    new_cl = centerline_between(island, outside, grid, cl)
    new_w = width_along(free, grid, new_cl)
    radii = turn_radii(new_cl)
    radius, tightest = radii.min(), int(np.argmin(radii))
    outer_radius = radius + new_w[tightest] / 2
    if (new_w.min() < MIN_WIDTH - 2 * resolution or new_w.max() > MAX_WIDTH
            or radius < MIN_RADIUS or outer_radius < MIN_OUTER_RADIUS):
        return None
    info = dict(stretch=(sx, sy), width=(new_w.min(), new_w.max()), length=closed_length(new_cl), radius=radius)
    return free, grid, new_cl, info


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


def save_previews(made, path):
    """All variants in one image, each with its centerline, at the same scale."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    cols = 5
    rows = int(np.ceil(len(made) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.2 * cols, 1.5 * rows))
    for ax in axes.ravel():
        ax.axis('off')
    for ax, (name, free, grid, cl) in zip(axes.ravel(), made):
        x0, y0 = grid.origin
        ax.imshow(free, origin='lower', cmap='gray',
                  extent=[x0, x0 + grid.width * grid.resolution, y0, y0 + grid.height * grid.resolution])
        loop = np.vstack([cl, cl[:1]])
        ax.plot(loop[:, 0], loop[:, 1], 'g-', lw=0.5)
        ax.set_xlim(-7.5, 7.5)
        ax.set_ylim(-3, 3)
        ax.set_aspect('equal')
        ax.set_title(name, fontsize=7)
    fig.tight_layout()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=110)
    print(f'preview: {path}')


if __name__ == '__main__':
    main()
