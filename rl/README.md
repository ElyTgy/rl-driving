# rl/: RL fine-tuning of the BC policy

Scripts for training the BC policy further with PPO in `f1tenth_gym`. The library code is in
`src/rl_driving/rl/`. BC lives in `bc/` and `src/rl_driving/bc/`; the code both use (observation
preprocessing, car signal conversions, the numpy policy) is in `src/rl_driving/`.

Run these with the **sim venv** (`~/sim_ws/.venv/bin/python`), which has `f1tenth_gym`. The project
`.venv` is for BC training.

The sim venv also needs CPU torch and stable-baselines3. `requirements-sim.txt` lists the exact
versions and the install command. A matplotlib warning about `Axes3D` is harmless: the system's old
`mpl_toolkits` is visible next to the venv's matplotlib, so only 3D plots are unavailable.

`tracks/` makes and checks the simulator maps:
- `track_tools.py`: drawing walls, finding the centerline, writing the map files.
- `make_track_variants.py`: variants of the real track for training (and held-out ones for evaluation).
- `make_random_tracks.py`: random tracks with S-bends and other sizes, for generalisation.
- `maps/`: the maps (`real_track`, `real_variants/`, `random/`) and preview images.

Reading maps (`load_track`, `read_map`) is in `src/rl_driving/rl/tracks.py`, so the env can import it.

Library code in `src/rl_driving/rl/`:
- `env.py`: `DriveEnv`, the gymnasium environment PPO trains in (same observation and action mapping as
  BC and the car, the car's AEB, random obstacles, crash = any body contact).
- `reward.py`: the reward and its weights. `obstacles.py`: random box layouts.
- `policy.py`: the PPO actor-critic started from the BC weights, and the export back to `.npz`.
- `src/rl_driving/aeb.py`: a copy of the car's lidar AEB (safety_node + drive_arbiter).

Scripts:
- `eval_policy.py <policy.npz>`: a fixed set of 106 seeded episodes (real track both directions, with and
  without obstacles, plus held-out maps). Results in `checkpoints/eval/<name>.json`.

Training (PPO) is next.
