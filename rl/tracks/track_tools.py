"""Tools for MAKING simulator tracks: drawing walls, finding the centerline, writing the map files.

Used by the track scripts next to this file (make_real_track.py, make_track_variants.py, ...), which
import it directly (Python searches the running script's own folder). The file format and the map
reader are in rl_driving.rl.tracks, which the RL env imports.
"""
import pathlib
import sys

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import distance_transform_edt, map_coordinates

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / 'src'))
from rl_driving.rl.tracks import MapGrid  # noqa: E402


def superellipse(a, b, n, num=2000):
    """`num` points on the curve |x/a|^n + |y/b|^n = 1, counterclockwise, starting at (a, 0).

    n = 2 is an ordinary ellipse; larger n is a fuller, flatter-sided oval (n -> infinity is the a x b box).
    """
    t = np.linspace(0, 2 * np.pi, num, endpoint=False)
    c, s = np.cos(t), np.sin(t)
    return np.c_[a * np.sign(c) * np.abs(c) ** (2 / n), b * np.sign(s) * np.abs(s) ** (2 / n)]


def polygon_mask(points, grid):
    """Boolean (height, width) grid, True inside the closed polygon `points` (N, 2) in world metres."""
    px = grid.to_pixels(points)
    img = Image.new('L', (grid.width, grid.height), 0)
    # PIL addresses pixel centres at integer coordinates; our pixel (0, 0) centre is at (0.5, 0.5).
    ImageDraw.Draw(img).polygon([tuple(p) for p in (px - 0.5)], fill=1)
    return np.asarray(img, dtype=bool)


def centerline_between(blocked_a, blocked_b, grid, initial, spacing=0.05, iterations=20, smooth=0.5):
    """Closed curve halfway between two blocked regions (e.g. the inner island and the outer wall).

    blocked_a, blocked_b: boolean grids, True where the region is.
    initial: (N, 2) closed curve roughly between them, in world metres, in the driving direction.

    Method: d_a(p) and d_b(p) are the distances from p to each region (distance transforms). The
    centerline is where f = d_a - d_b = 0. Each point is moved by a Newton step p <- p - f * grad f / |grad f|^2,
    which slides it towards the middle. The result is resampled every `spacing` metres.

    The exact middle has kinks where the nearest wall point jumps (e.g. from an island's side to its
    pointed tip). A moving average over `smooth` metres removes them, so the progress ruler and the
    centring term change smoothly; it moves the line by at most a few cm.
    """
    dist_a = distance_transform_edt(~blocked_a) * grid.resolution
    dist_b = distance_transform_edt(~blocked_b) * grid.resolution
    f = dist_a - dist_b
    grad_row, grad_col = np.gradient(f, grid.resolution)

    def sample(field, pts):
        px = grid.to_pixels(pts) - 0.5   # continuous index of pixel centres
        return map_coordinates(field, [px[:, 1], px[:, 0]], order=1, mode='nearest')

    pts = np.array(initial, dtype=float)
    for _ in range(iterations):
        g = np.c_[sample(grad_col, pts), sample(grad_row, pts)]
        step = sample(f, pts)[:, None] * g / np.maximum((g ** 2).sum(axis=1, keepdims=True), 1e-6)
        pts = pts - step
    pts = resample_closed(pts, spacing)
    return smooth_closed(pts, max(int(round(smooth / spacing)), 1))


def smooth_closed(points, window):
    """Moving average over `window` neighbouring points of a closed curve (wraps around the ends)."""
    if window <= 1:
        return points
    kernel = np.ones(window) / window
    padded = np.vstack([points[-window:], points, points[:window]])
    out = np.c_[np.convolve(padded[:, 0], kernel, 'same'), np.convolve(padded[:, 1], kernel, 'same')]
    return out[window:-window]


def resample_closed(points, spacing):
    """Points every ~`spacing` metres along the closed curve through `points` (first point kept)."""
    loop = np.vstack([points, points[:1]])
    seg = np.linalg.norm(np.diff(loop, axis=0), axis=1)
    s = np.r_[0, np.cumsum(seg)]
    n = max(int(round(s[-1] / spacing)), 8)
    s_new = np.linspace(0, s[-1], n, endpoint=False)
    return np.c_[np.interp(s_new, s, loop[:, 0]), np.interp(s_new, s, loop[:, 1])]


def closed_normals(points):
    """Unit normals (N, 2) pointing to the LEFT of the direction the closed curve is listed in."""
    tangent = np.roll(points, -1, axis=0) - np.roll(points, 1, axis=0)    # central differences, wraps
    tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
    return np.c_[-tangent[:, 1], tangent[:, 0]]


def turn_radii(points, span=0.3):
    """Turn radius (m) of a closed curve at each point: the circle through the points `span` metres
    before and after it (inf on straights). Assumes roughly even spacing, as from resample_closed."""
    step = np.linalg.norm(np.diff(points, axis=0), axis=1).mean()
    k = max(int(round(span / step)), 1)
    a, b, c = np.roll(points, k, axis=0), points, np.roll(points, -k, axis=0)
    ab, bc, ca = (np.linalg.norm(b - a, axis=1), np.linalg.norm(c - b, axis=1), np.linalg.norm(a - c, axis=1))
    cross = np.abs((b - a)[:, 0] * (c - a)[:, 1] - (b - a)[:, 1] * (c - a)[:, 0])   # 2 x triangle area
    with np.errstate(divide='ignore'):
        return np.where(cross > 1e-12, ab * bc * ca / (2 * cross), np.inf)


def width_along(free, grid, centerline):
    """Track width at each centerline point: 2 x the distance to the nearest wall."""
    clearance = distance_transform_edt(free) * grid.resolution
    px = np.floor(grid.to_pixels(centerline)).astype(int)
    return 2 * clearance[px[:, 1], px[:, 0]]


def band_track(centerline, widths, resolution, margin=0.5):
    """Draw a track as a band: a pixel is free if it is within half the local width of the centerline.

    centerline: (N, 2) closed curve in metres; widths: (N,) track width at each point.
    Returns (free, grid). Where the centerline curves tightly, the inner edge simply becomes rounded.
    """
    from scipy.spatial import cKDTree

    dense = resample_closed(centerline, resolution / 2)                  # so gaps between points don't show
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(np.vstack([centerline, centerline[:1]]), axis=0), axis=1))]
    s_dense = np.r_[0, np.cumsum(np.linalg.norm(np.diff(np.vstack([dense, dense[:1]]), axis=0), axis=1))]
    w_dense = np.interp(s_dense[:-1] / s_dense[-1], s / s[-1], np.r_[widths, widths[:1]])
    grid = MapGrid.around(dense, resolution, margin + w_dense.max() / 2)
    cols, rows = np.meshgrid(np.arange(grid.width) + 0.5, np.arange(grid.height) + 0.5)
    centres = np.c_[cols.ravel(), rows.ravel()] * resolution + np.asarray(grid.origin)
    dist, nearest = cKDTree(dense).query(centres)
    free = (dist <= w_dense[nearest] / 2).reshape(grid.height, grid.width)
    return free, grid


def split_walls(free):
    """Split the blocked area of a ring-shaped track into (island, outside), as boolean grids.

    outside = the blocked region touching the image border; island = everything else that is blocked.
    Also returns how many separate islands there are (a valid ring track has exactly 1).
    """
    from scipy.ndimage import label

    labels, n = label(~free)
    border = np.unique(np.r_[labels[0], labels[-1], labels[:, 0], labels[:, -1]])
    border = border[border > 0]
    outside = np.isin(labels, border)
    island = ~free & ~outside
    n_islands = n - len(border)
    return island, outside, n_islands


def smooth_periodic(n, rng, max_cycles, amplitude):
    """A smooth random closed signal of n samples: a sum of sine waves with 1..max_cycles cycles per
    lap (slower waves stronger), scaled so its largest absolute value is `amplitude`."""
    t = np.arange(n) / n
    signal = np.zeros(n)
    for k in range(1, max_cycles + 1):
        signal += rng.uniform(-1, 1) / k * np.sin(2 * np.pi * (k * t + rng.uniform()))
    return amplitude * signal / max(np.abs(signal).max(), 1e-9)


def closed_length(points):
    """Length of the closed curve through `points`, in metres."""
    return float(np.linalg.norm(np.diff(np.vstack([points, points[:1]]), axis=0), axis=1).sum())


def write_track(out_dir, name, free, grid, centerline):
    """Write <name>.png, <name>.yaml and <name>_centerline.csv into out_dir. Returns the yaml path.

    free: boolean grid (row 0 = bottom), True where the car may drive.
    """
    out_dir = pathlib.Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    png = np.where(free, 255, 0).astype(np.uint8)[::-1]          # flip: image row 0 is the top
    Image.fromarray(png, mode='L').save(out_dir / f'{name}.png')
    (out_dir / f'{name}.yaml').write_text(
        f'image: {name}.png\n'
        f'resolution: {grid.resolution}\n'
        f'origin: [{grid.origin[0]:.4f}, {grid.origin[1]:.4f}, 0.0]\n'
        'negate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.196\n')
    np.savetxt(out_dir / f'{name}_centerline.csv', centerline, delimiter=',', fmt='%.4f',
               header='x_m,y_m', comments='')
    return out_dir / f'{name}.yaml'


