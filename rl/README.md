# rl/: RL fine-tuning of the BC policy

Scripts for training the BC policy further with PPO in `f1tenth_gym`. The library code is in
`src/rl_driving/rl/`. BC lives in `bc/` and `src/rl_driving/bc/`; the code both use (observation
preprocessing, car signal conversions, the numpy policy) is in `src/rl_driving/`.

Run these with the **sim venv** (`~/sim_ws/.venv/bin/python`), which has `f1tenth_gym`. The project
`.venv` is for BC training.

The sim venv also needs CPU torch and stable-baselines3. `requirements-sim.txt` lists the exact
versions and the install command. A matplotlib warning about `Axes3D` is harmless: the system's old
`mpl_toolkits` is visible next to the venv's matplotlib, so only 3D plots are unavailable.

Nothing here yet; this is built step by step (env, reward, tracks, obstacles, evaluation, PPO).
