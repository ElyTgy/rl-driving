"""Reading simulator tracks: the map format, and loading a map into f1tenth_gym.

The tools that MAKE maps (drawing walls, finding the centerline, writing the files) live with the
track scripts in src/rl_driving/tracks/track_tools.py. This module only has what the RL env and the training and
evaluation code need to READ maps, so it stays importable from anywhere as rl_driving.tracks.

A track on disk is three files in one folder (the format f1tenth_gym and the ROS sim both read):
    <name>.png              occupancy image: white = free floor, black = wall/blocked. Row 0 is the TOP of the map.
    <name>.yaml             ROS map_server metadata: image file, metres per pixel, world position of the
                            bottom-left pixel (origin)
    <name>_centerline.csv   the centerline as a closed loop, columns x_m,y_m, listed once around in the
                            nominal driving direction (the sim's spline closes the loop itself)

The centerline is only a ruler: the sim measures progress s along it and the sideways offset ey from it
(Frenet coordinates). The car is never told to follow it.

World coordinates: x right, y up, metres. Grids are stored with row 0 = bottom (y increasing with the
row index), and flipped only in the PNG.
"""
import pathlib
from dataclasses import dataclass

import numpy as np
from PIL import Image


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




def read_map(yaml_path):
    """Read a map written by write_track: returns (free, grid, centerline or None), free with row 0 = bottom."""
    import yaml

    yaml_path = pathlib.Path(yaml_path)
    spec = yaml.safe_load(yaml_path.read_text())
    free = np.asarray(Image.open(yaml_path.parent / spec['image']).convert('L'))[::-1] > 128
    grid = MapGrid(float(spec['resolution']), tuple(spec['origin'][:2]), free.shape[1], free.shape[0])
    csv = yaml_path.parent / f'{yaml_path.stem}_centerline.csv'
    centerline = np.loadtxt(csv, delimiter=',', skiprows=1) if csv.exists() else None
    return free, grid, centerline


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
