"""RL fine-tuning of the BC policy with PPO in f1tenth_gym.

Runs in the sim venv (~/sim_ws/.venv, Python 3.10), so code here must stay Python 3.10 compatible and must
not import bc_driving (that needs the project .venv's torch setup).

Library: env.py (DriveEnv), reward.py, obstacles.py, aeb.py (copy of the car's AEB), policy.py (PPO <-> numpy),
vec_env.py (parallel envs), tracks/ (map reading in __init__.py; map making scripts and the maps).
Scripts: train_ppo.py, eval_policy.py.
"""
