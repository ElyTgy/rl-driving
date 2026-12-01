"""Simulator tracks: drawing maps, finding their centerline, and loading them into f1tenth_gym.

A track on disk is three files in one folder (the format f1tenth_gym and the ROS sim both read):
    <name>.png              occupancy image: white = free floor, black = wall/blocked. Row 0 is the TOP of the map.
    <name>.yaml             ROS map_server metadata: image file, metres per pixel, world position of the
                            bottom-left pixel (origin)
    <name>_centerline.csv   the centerline as a closed loop, columns x_m,y_m, listed once around in the
                            nominal driving direction (the sim's spline closes the loop itself)

The centerline is only a ruler: the sim measures progress s along it and the sideways offset ey from it
(Frenet coordinates). The car is never told to follow it.

World coordinates: x right, y up, metres. Grids below are stored with row 0 = bottom (y increasing with
the row index), and flipped only when written to the PNG.
"""
import pathlib
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import distance_transform_edt, map_coordinates


@dataclass
class MapGrid:
    """A rectangular pixel grid laid over the world. Pixel (row, col) covers the square whose lower-left
    corner is origin + (col, row) * resolution."""
    resolution: float   # metres per pixel
    origin: tuple       # (x, y) of the lower-left corner of pixel (0, 0)
    width: int          # pixels (columns)
    height: int         # pixels (rows)

    @classmethod
    def around(cls, points, resolution, margin):
        """Smallest grid that contains `points` (N, 2) plus `margin` metres on every side."""
        lo = points.min(axis=0) - margin
        hi = points.max(axis=0) + margin
        width, height = np.ceil((hi - lo) / resolution).astype(int)
        return cls(resolution, (float(lo[0]), float(lo[1])), int(width), int(height))

    def to_pixels(self, points):
        """World (N, 2) -> continuous pixel coordinates (N, 2) as (col, row), row 0 at the bottom."""
        return (np.asarray(points) - np.asarray(self.origin)) / self.resolution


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


def load_track(yaml_path):
    """Load a track written by write_track (or any ROS-style map with a <name>_centerline.csv next to it)
    as an f1tenth_gym Track. f1tenth_gym's own Track.from_track_path expects a different file layout
    (<name>_map.yaml), hence this loader (same steps as gym_bridge.py's _load_track_from_yaml)."""
    from f1tenth_gym.envs.track import Raceline, Track   # only in the sim venv

    yaml_path = pathlib.Path(yaml_path)
    spec = Track.load_spec(track=yaml_path.stem, filespec=str(yaml_path))
    image_path = yaml_path.parent / spec.image
    occupancy = np.array(Image.open(image_path).transpose(Image.Transpose.FLIP_TOP_BOTTOM)).astype(np.float32)
    occupancy[occupancy <= 128] = 0.0
    occupancy[occupancy > 128] = 255.0
    csv = yaml_path.parent / f'{yaml_path.stem}_centerline.csv'
    centerline = Raceline.from_centerline_file(csv) if csv.exists() else None
    return Track(spec=spec, filepath=str(yaml_path.absolute()), ext=image_path.suffix,
                 occupancy_map=occupancy, centerline=centerline, raceline=centerline)
