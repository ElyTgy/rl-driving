"""Make random tracks for RL training (plan step 3c).

Why: the real track and its variants are all one kind of loop (a long island, two end turns that are
both left turns when driven counterclockwise). Random tracks add right turns inside a counterclockwise
lap (S-bends), other sizes and other turn sequences, so the policy does not learn "an oval" as the
whole world. They are the smaller, generalisation share of the training mix.

Each track:
    1. Shape: radius around a centre r(theta) = R0 * (1 + a few random waves with 2..WAVES_MAX cycles per
       lap), then x and y stretched differently. A curve drawn this way cannot cross itself while r > 0,
       and its dents become right turns when driven counterclockwise. R0 is set so the lap is LAP_LENGTH long.
    2. Width: one value per track (WIDTH) with a slow +-10% wobble along the lap.
    3. Walls drawn as a band around the centerline, re-centred, and checked against the same rules as
       the variants (track_tools.TrackRules: width, tightest turn, room on the outside of it).
    4. Also kept only if at least MIN_OTHER_TURN of the lap turns the other way (right turns when driven
       counterclockwise), so every track has real S-bends.
The centerline is written counterclockwise; the env drives each map in both directions.

Output: src/rl_driving/tracks/maps/random/{train,eval}_NNN.{png,yaml}, *_centerline.csv, plus previews/random.png.
Train and eval tracks use separate seeds, so the eval tracks are never trained on.
Usage (from the repo root): ~/sim_ws/.venv/bin/python src/rl_driving/tracks/make_random_tracks.py [--train 20 --eval 5]
"""
import argparse
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))                 # src/rl_driving/tracks/
from track_tools import (TrackRules, build_band_track, closed_length, curvature,  # noqa: E402
                         resample_closed, save_previews, smooth_periodic, write_track)

OUT_DIR = os.path.join(HERE, 'maps', 'random')

LAP_LENGTH = (18.0, 40.0)   # m (real track 22.8 m)
WAVES_MAX = 5               # shape waves with 2..5 cycles per lap (1 cycle would just shift the centre)
WAVE_STRENGTH = (0.15, 0.35)  # largest relative change of the radius
STRETCH = (0.5, 1.0)        # y is squeezed by this factor relative to x (1 = round, 0.5 = twice as long)
WIDTH = (1.2, 2.0)          # m, one value per track (real 1.35-1.60 m)
WIDTH_WOBBLE = 0.10         # +-10% slow variation of the width along the lap
MIN_OTHER_TURN = 0.10       # share of the lap that must turn right (counterclockwise lap)
RULES = TrackRules()
RESOLUTION = 0.025          # m per pixel, as real_track
SEED_TRAIN, SEED_EVAL = 2000, 8000


def random_centerline(rng):
    """A random closed curve, counterclockwise, scaled to a random lap length, points every 5 cm."""
    theta = np.linspace(0, 2 * np.pi, 720, endpoint=False)
    shape = np.zeros_like(theta)
    for k in range(2, WAVES_MAX + 1):
        shape += rng.uniform(-1, 1) / k * np.sin(k * theta + rng.uniform(0, 2 * np.pi))
    shape *= rng.uniform(*WAVE_STRENGTH) / max(np.abs(shape).max(), 1e-9)
    r = 1 + shape                                       # > 0 since the waves are at most 0.35
    pts = np.c_[r * np.cos(theta), r * rng.uniform(*STRETCH) * np.sin(theta)]
    pts *= rng.uniform(*LAP_LENGTH) / closed_length(pts)
    return resample_closed(pts, 0.05)


def make_random_track(rng):
    """One random track, or None if it fails the checks. Returns (free, grid, centerline, info)."""
    cl = random_centerline(rng)
    w = rng.uniform(*WIDTH) * (1 + smooth_periodic(len(cl), rng, 3, WIDTH_WOBBLE))
    w = np.maximum(w, RULES.min_width)
    built = build_band_track(cl, w, RESOLUTION, RULES)
    if built is None:
        return None
    free, grid, new_cl, info = built
    k = curvature(new_cl)
    other = float(np.mean(k < -1 / 5))                 # turning right with a radius under 5 m
    if other < MIN_OTHER_TURN:
        return None
    info['right_turns'] = other
    return built


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--train', type=int, default=20, help='number of training tracks')
    parser.add_argument('--eval', type=int, default=5, help='number of held-out evaluation tracks')
    args = parser.parse_args()

    made = []
    for split, count, seed in [('train', args.train, SEED_TRAIN), ('eval', args.eval, SEED_EVAL)]:
        rng = np.random.default_rng(seed)
        rejected = 0
        for i in range(count):
            while (track := make_random_track(rng)) is None:
                rejected += 1
            free, grid, cl, info = track
            name = f'{split}_{i:03d}'
            write_track(OUT_DIR, name, free, grid, cl)
            made.append((name, free, grid, cl))
            print(f'{name}: lap {info["length"]:5.2f} m | width {info["width"][0]:.2f}-{info["width"][1]:.2f} m | '
                  f'tightest turn {info["radius"]:.2f} m | right turns {info["right_turns"] * 100:.0f}% of the lap')
        print(f'{split}: {count} tracks written, {rejected} rejected and re-drawn')
    save_previews(made, os.path.join(HERE, 'maps', 'previews', 'random.png'), limits=None)


if __name__ == '__main__':
    main()
