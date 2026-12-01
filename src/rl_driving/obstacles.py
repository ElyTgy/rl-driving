"""Random box obstacles for the RL env (plan step 6).

Why: avoiding obstacles is the user's first priority, and an empty track never asks for it. Each episode
draws a new random layout, so the policy has to react to what the lidar shows, not memorise positions.

A layout (place_boxes):
    - with probability `prob` the episode gets obstacles at all; then 1..max boxes, max = one per
      `metres_per_box` of lap (real track 22.8 m -> up to 4)
    - each box: a rectangle with sides `size_long` x `size_short` (m), random rotation, centred at a random point of the track
      (random distance along the lap, random sideways position anywhere across the track, so some boxes
      touch a wall and some sit in the middle)
    - with probability `slalom_prob` a box gets a partner `slalom_gap` further along on the other side
      of the track (forces a left-right swerve)
    - boxes at least `min_spacing` apart along the lap (room to swerve between them), none within
      `clear_ahead` m in front of the start or `clear_behind` m behind it
    - the layout is kept only if the track stays passable (is_passable): with walls and boxes grown by
      half the car width + a margin, the island must still be cut off from the outer wall, i.e. a
      corridor at least 2 x PASS_RADIUS wide still goes all the way round. Otherwise it is re-drawn
      (and after `tries` failures the episode simply has no obstacles).
Boxes are drawn into the occupancy map (rasterize), so the simulator's lidar sees them and both crash
checks (the sim's and the env's body check) treat them like walls.

Box = (x, y, length, width, yaw) in world coordinates (m, rad).
"""
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import distance_transform_edt, label

CAR_HALF_WIDTH = 0.155       # m (f1tenth_gym body: 0.31 m wide)
PASS_MARGIN = 0.15           # m of room on each side of the car in the narrowest gap
PASS_RADIUS = CAR_HALF_WIDTH + PASS_MARGIN   # gaps narrower than 2 x 0.305 = 0.61 m count as closed


@dataclass(frozen=True)
class ObstacleConfig:
    prob: float = 0.8              # share of episodes with obstacles
    metres_per_box: float = 6.0    # at most one box per this many metres of lap
    # Box sides (user, 2026-12-01): 30-60 cm each, independently (so squares and oblong boxes).
    size_long: tuple = (0.30, 0.60)  # m, one side
    size_short: tuple = (0.30, 0.60) # m, the other side
    slalom_prob: float = 0.3       # chance that a box gets a partner on the other side
    slalom_gap: tuple = (2.0, 3.5) # m along the lap between slalom partners
    min_spacing: float = 2.0       # m along the lap between any two boxes
    clear_ahead: float = 3.0       # m in front of the start kept free
    clear_behind: float = 1.0      # m behind the start kept free
    tries: int = 20
    left_share: float = None       # share of (non-partner) boxes on the LEFT of the driving direction; None = anywhere


def place_boxes(rng, cfg, centerline, cum_len, half_widths, s0, reverse, blocked, resolution, origin, island):
    """A random passable layout: list of boxes (x, y, length, width, yaw), possibly empty.
    centerline/cum_len/half_widths describe the track, s0 is the start (m along the centerline),
    reverse = driving against the centerline direction, blocked/resolution/origin = the empty map,
    island = (row, col) of one pixel of the island (island_pixel)."""
    if rng.random() >= cfg.prob:
        return []
    lap = cum_len[-1]
    max_boxes = max(1, int(lap // cfg.metres_per_box))
    direction = -1.0 if reverse else 1.0
    for _ in range(cfg.tries):
        n = int(rng.integers(1, max_boxes + 1))
        # positions along the lap, measured from the start in the driving direction
        ahead = []
        while len(ahead) < n:
            a = rng.uniform(cfg.clear_ahead, lap - cfg.clear_behind)
            ahead.append((a, None))
            if len(ahead) < n and rng.random() < cfg.slalom_prob:
                ahead.append((a + rng.uniform(*cfg.slalom_gap), 'partner'))
        ahead = ahead[:n]
        if not _spaced(ahead, lap, cfg):
            continue
        boxes, side = [], 1.0
        for a, kind in ahead:
            s = (s0 + direction * a) % lap
            i = int(np.searchsorted(cum_len, s, side='right') - 1) % len(centerline)
            p, q = centerline[i], centerline[(i + 1) % len(centerline)]
            t = (q - p) / np.linalg.norm(q - p)
            left = np.array([-t[1], t[0]])
            hw = half_widths[i]
            if kind == 'partner':          # other side of the track from the previous box
                side = -side
                lateral = side * rng.uniform(0.2, 1.0) * hw
            elif cfg.left_share is not None:
                # left of the driving direction is +left when driving with the centerline, -left when reversed
                on_left = rng.random() < cfg.left_share
                lateral = (1.0 if on_left else -1.0) * direction * rng.uniform(0.0, 1.0) * hw
                side = np.sign(lateral) or 1.0
            else:
                lateral = rng.uniform(-hw, hw)
                side = np.sign(lateral) or 1.0
            x, y = p + lateral * left
            boxes.append((float(x), float(y), float(rng.uniform(*cfg.size_long)), float(rng.uniform(*cfg.size_short)),
                          float(rng.uniform(0, np.pi))))
        if is_passable(blocked | rasterize(boxes, blocked.shape, resolution, origin), resolution, island):
            return boxes
    return []


def _spaced(ahead, lap, cfg):
    """All boxes at least min_spacing apart along the lap, and inside the allowed stretch."""
    a = np.sort([x for x, _ in ahead])
    if a[-1] > lap - cfg.clear_behind:
        return False
    return len(a) < 2 or np.diff(a).min() >= cfg.min_spacing


def rasterize(boxes, shape, resolution, origin):
    """Boolean grid (row 0 = bottom) that is True inside any box."""
    out = np.zeros(shape, dtype=bool)
    for x, y, length, width, yaw in boxes:
        r = 0.5 * np.hypot(length, width)
        c0, c1 = int((x - r - origin[0]) / resolution), int((x + r - origin[0]) / resolution) + 2
        r0, r1 = int((y - r - origin[1]) / resolution), int((y + r - origin[1]) / resolution) + 2
        c0, r0 = max(c0, 0), max(r0, 0)
        c1, r1 = min(c1, shape[1]), min(r1, shape[0])
        if c0 >= c1 or r0 >= r1:
            continue
        px = origin[0] + (np.arange(c0, c1) + 0.5) * resolution          # pixel centres
        py = origin[1] + (np.arange(r0, r1) + 0.5) * resolution
        dx, dy = px[None, :] - x, py[:, None] - y
        along = dx * np.cos(yaw) + dy * np.sin(yaw)                     # box frame
        across = -dx * np.sin(yaw) + dy * np.cos(yaw)
        out[r0:r1, c0:c1] |= (np.abs(along) <= length / 2) & (np.abs(across) <= width / 2)
    return out


def island_pixel(blocked):
    """(row, col) of a pixel of the island: the blocked area not connected to the map border."""
    labels, _ = label(blocked)
    border = np.unique(np.r_[labels[0], labels[-1], labels[:, 0], labels[:, -1]])
    rows, cols = np.nonzero(blocked & ~np.isin(labels, border))
    if len(rows) == 0:
        raise ValueError('map has no island (blocked area not touching the border)')
    return int(rows[0]), int(cols[0])


def is_passable(blocked, resolution, island, radius=PASS_RADIUS):
    """True if a corridor at least 2 x radius wide still goes all the way round the island: grow every
    blocked pixel by `radius`; the island's blob must then still be separate from the blob(s) touching
    the map border (the outer wall). Boxes floating mid-track form blobs of their own and don't matter."""
    grown = distance_transform_edt(~blocked) * resolution <= radius
    labels, _ = label(grown)
    border = np.unique(np.r_[labels[0], labels[-1], labels[:, 0], labels[:, -1]])
    return labels[island] not in border
