"""Fine-tune the BC policy with PPO in the simulator (plan step 9).

What happens:
    1. N_ENVS copies of DriveEnv run in parallel processes (each with its own random maps, directions,
       starts and obstacles). PPO collects n_steps from each, then updates the networks, and repeats.
    2. Start: the actor is bc_v2 (rl_driving.policy.load_bc), the critic predicts 0 everywhere.
    3. Critic warm-up (--warmup steps): the actor (and its noise level) is frozen and only the critic
       learns. Why: PPO judges each action by comparing what happened with what the critic expected
       (the "advantage"). A critic that still says 0 everywhere gives nonsense advantages, and the first
       updates would push bc_v2's driving in random directions.
    4. PPO (--steps more): actor and critic both learn, with small careful updates so bc_v2's skill is
       kept: small learning rate, clip range 0.1 (each update may change an action's probability by at
       most ~10%), and an update stops early if the policy moves too far (target_kl).
    5. Every --save-every steps and at the end: the SB3 model (.zip, to continue training) and the actor
       exported as .npz (the format eval_policy.py and the ROS node use). At the end, src/rl_driving/eval_policy.py
       runs on the final policy unless --no-eval.

Output: checkpoints/rl/<name>/ with config.json, progress.csv (SB3 training log plus our episode stats),
model_<steps>.zip, policy_<steps>.npz, policy_final.npz, eval.json.

Reading the log (progress.csv / printed tables), per update:
    episode/crash, episode/stuck, episode/laps   share of finished episodes that crashed / got stuck, laps per episode
    rollout/ep_rew_mean                          mean episode return
    train/explained_variance                     how well the critic predicts returns (1 = perfectly, 0 = no better
                                                 than a constant); should rise during warm-up
    train/approx_kl, train/clip_fraction         how much an update changed the policy; small is careful
    train/std                                    exploration noise (starts at 0.22)
    anchor/steer_diff                            mean |steering - the anchor policy's| on real car scans (with --bc-anchor)

Usage (from the repo root, sim venv):
    nice ~/sim_ws/.venv/bin/python src/rl_driving/train_ppo.py --name first_run [--steps 200000 --warmup 50000 --n-envs 8]
"""
import argparse
import dataclasses
import json
import os
import subprocess
import sys
import time

import numpy as np
import torch

REPO_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # src/<package>/ -> repo root
sys.path.insert(0, os.path.join(REPO_DIR, 'src'))
from stable_baselines3 import PPO  # noqa: E402
from stable_baselines3.common.callbacks import BaseCallback  # noqa: E402
from stable_baselines3.common.logger import configure  # noqa: E402
from stable_baselines3.common.vec_env import VecMonitor  # noqa: E402

from rl_driving.env import DriveConfig, DriveEnv, LidarNoise, default_train_maps, real_track_maps  # noqa: E402
from driving_common.numpy_policy import NumpyPolicy  # noqa: E402
from rl_driving.policy import BCAnchor, export_numpy, load_bc, policy_kwargs  # noqa: E402
from rl_driving.vec_env import BatchedSubprocVecEnv  # noqa: E402


STEER_DELAYS = [0]   # set from --steer-delay in main (module level so the worker processes get it)
MAX_SPEED = None     # set from --max-speed in main
MAPS = 'mix'         # set from --maps in main
RANDOM_START = False # set from --random-start in main
LIDAR_NOISE = False  # set from --lidar-noise in main
CCW_ONLY = False     # set from --ccw-only in main
LEFT_SHARE = None    # set from --left-share in main
LEFT_BONUS = None    # set from --left-bonus in main
STEER_OFFSET = 0.0   # set from --steer-offset in main
CENTRE = None        # set from --centre in main
MAP_SETS = {'mix': default_train_maps, 'real': real_track_maps}


def make_env():
    """One env; its steering delay is drawn once from STEER_DELAYS, so the envs train on a mix of delays."""
    return DriveEnv(env_config(int(np.random.default_rng().choice(STEER_DELAYS))))


def env_config(delay):
    """The DriveConfig every training env uses (apart from its steering delay)."""
    cfg = DriveConfig(maps=MAP_SETS[MAPS](), steer_delay_steps=delay, max_speed=MAX_SPEED)
    if RANDOM_START:
        # As the car is started: within 0.5 m of the middle of a straight, up to 0.15 m off the centerline and
        # 20 deg off the track direction (poses within 5 cm of a wall or box are redrawn). 30% of starts at
        # standstill, as on the car, the rest moving at 0.3-1.0 m/s.
        cfg.start_on_straights, cfg.start_window = True, 0.5
        cfg.start_lateral, cfg.start_heading = 0.15, np.radians(20)
        cfg.start_stopped_prob, cfg.start_speed = 0.3, (0.3, 1.0)
    cfg.steer_offset = STEER_OFFSET
    if CENTRE is not None:
        cfg.reward = dataclasses.replace(cfg.reward, centre=CENTRE)
    if LEFT_BONUS is not None:
        cfg.reward = dataclasses.replace(cfg.reward, passed_left=LEFT_BONUS)
    if LEFT_SHARE is not None:
        cfg.obstacles = dataclasses.replace(cfg.obstacles, left_share=LEFT_SHARE)
    if CCW_ONLY:
        cfg.reverse_prob = 0.0
    if LIDAR_NOISE:
        cfg.lidar_noise = LidarNoise(noise_std=(0.005, 0.04), dropout=(0.0, 0.03), far_dropout=(0.3, 0.9),
                                     far_range=(3.0, 8.0), scale=0.02, shift_beams=2,
                                     ghost_prob=(0.0, 0.15))
    return cfg


def actor_parameters(policy):
    return (list(policy.mlp_extractor.policy_net.parameters()) + list(policy.action_net.parameters())
            + [policy.log_std])


def set_actor_frozen(policy, frozen):
    for p in actor_parameters(policy):
        p.requires_grad_(not frozen)


class EpisodeStats(BaseCallback):
    """Logs how finished episodes ended (crash / stuck / time limit), their laps and AEB use, and saves
    the model and the exported actor every `save_every` steps."""

    def __init__(self, out_dir, save_every, anchor=None):
        super().__init__()
        self.anchor = anchor
        self.out_dir, self.save_every, self.next_save = out_dir, save_every, save_every
        self.ends, self.laps, self.aeb = [], [], []
        self.aeb_steps = np.zeros(3)

    def _on_step(self):
        for done, info in zip(self.locals['dones'], self.locals['infos']):
            self.aeb_steps[info['aeb_stage']] += 1
            if done:
                self.ends.append('crash' if info['crashed'] else 'stuck' if info['stuck'] else 'time')
                self.laps.append(info['laps'])
        if self.num_timesteps >= self.next_save:
            save(self.model, self.out_dir, str(self.num_timesteps))
            self.next_save += self.save_every
        return True

    def _on_rollout_end(self):
        if self.ends:
            ends = np.array(self.ends)
            self.logger.record('episode/count', len(ends))
            self.logger.record('episode/crash', float(np.mean(ends == 'crash')))
            self.logger.record('episode/stuck', float(np.mean(ends == 'stuck')))
            self.logger.record('episode/time_limit', float(np.mean(ends == 'time')))
            self.logger.record('episode/laps', float(np.mean(self.laps)))
        total = self.aeb_steps.sum()
        if total:
            self.logger.record('episode/aeb1_steps', self.aeb_steps[1] / total)
            self.logger.record('episode/aeb2_steps', self.aeb_steps[2] / total)
        if self.anchor is not None:
            for k, v in self.anchor.drift().items():
                self.logger.record(f'anchor/{k}', v)
        self.logger.record('train/actor_frozen', int(not self.model.policy.action_net.weight.requires_grad))
        self.ends, self.laps, self.aeb_steps = [], [], np.zeros(3)


def save(model, out_dir, tag):
    model.save(os.path.join(out_dir, f'model_{tag}.zip'))
    export_numpy(model.policy).save(os.path.join(out_dir, f'policy_{tag}.npz'))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--name', required=True, help='run name: output goes to checkpoints/rl/<name>/')
    parser.add_argument('--bc', default=os.path.join(REPO_DIR, 'checkpoints', 'bc_v2.npz'),
                        help='starting actor (.npz): bc_v2 or an earlier run\'s policy_*.npz')
    parser.add_argument('--maps', choices=sorted(MAP_SETS), default='mix',
                        help='mix: real track 30%%, its variants 40%%, random tracks 30%%; real: only the real track')
    parser.add_argument('--random-start', action='store_true',
                        help='start as on the car: middle of a straight, up to 0.15 m off the centerline, +-20 deg, '
                        'standstill or moving')
    parser.add_argument('--steer-offset', type=float, default=0.0, metavar='RAD',
                        help='each episode the steering is off by a fixed amount drawn from +-RAD (servo centre error)')
    parser.add_argument('--centre', type=float, help='centring penalty per step at the wall (default 0.02, reward.py)')
    parser.add_argument('--left-bonus', type=float,
                        help='reward for passing a box on the left of the driving direction (default: same as any box, 1.0)')
    parser.add_argument('--left-share', type=float,
                        help='share of boxes placed on the left of the driving direction (default: anywhere across the track)')
    parser.add_argument('--ccw-only', action='store_true',
                        help='only drive counterclockwise (the direction the car runs); default: half the episodes clockwise')
    parser.add_argument('--lidar-noise', action='store_true',
                        help='lidar errors: noise 0.5-4 cm, dropouts 0-3%% (30-90%% beyond 3-8 m), scale +-2%%, '
                        'mount +-0.5 deg, false short readings')
    parser.add_argument('--max-speed', type=float, help='cap the commanded speed (m/s) like the car node\'s max_speed')
    parser.add_argument('--steer-delay', default='0', help='steering delay in env steps (26 ms each); a comma list '
                        '(e.g. 0,2,4) gives each env one of them at random')
    parser.add_argument('--bc-anchor', type=float, default=0.0, metavar='COEF',
                        help='keep the actor close to --anchor-policy on real car scans with this weight (0 = off)')
    parser.add_argument('--anchor-policy', default=os.path.join(REPO_DIR, 'checkpoints', 'bc_v2.npz'),
                        help='the policy to stay close to (default: the original BC model)')
    parser.add_argument('--anchor-data', default=os.path.join(REPO_DIR, 'processed', 'bc_v2_folds.npz'),
                        help='real car observations (X) for the anchor, built by src/bc_driving/build_dataset.py')
    parser.add_argument('--steps', type=int, default=200_000, help='PPO steps after the warm-up')
    parser.add_argument('--warmup', type=int, default=50_000, help='critic-only steps at the start (actor frozen)')
    parser.add_argument('--workers', type=int, default=8, help='worker processes')
    parser.add_argument('--envs-per-worker', type=int, default=2)
    parser.add_argument('--n-steps', type=int, default=256, help='steps per env per update (x envs = batch)')
    parser.add_argument('--batch-size', type=int, default=1024, help='minibatch size')
    parser.add_argument('--epochs', type=int, default=10, help='passes over each batch per update')
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--clip', type=float, default=0.1)
    parser.add_argument('--gamma', type=float, default=0.99, help='discount: 0.99 looks ~100 steps (~2.6 s) ahead')
    parser.add_argument('--gae-lambda', type=float, default=0.95)
    parser.add_argument('--target-kl', type=float, default=0.02)
    parser.add_argument('--save-every', type=int, default=50_000)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--no-eval', action='store_true', help='skip src/rl_driving/eval_policy.py at the end')
    args = parser.parse_args()

    out_dir = os.path.join(REPO_DIR, 'checkpoints', 'rl', args.name)
    if os.path.exists(out_dir):
        sys.exit(f'{out_dir} exists; pick another --name')
    os.makedirs(out_dir)
    torch.set_num_threads(2)
    global STEER_DELAYS, MAX_SPEED, MAPS, RANDOM_START, LIDAR_NOISE, CCW_ONLY, LEFT_SHARE, LEFT_BONUS, STEER_OFFSET, CENTRE
    CCW_ONLY, LEFT_SHARE, LEFT_BONUS, STEER_OFFSET = args.ccw_only, args.left_share, args.left_bonus, args.steer_offset
    CENTRE = args.centre
    MAX_SPEED, MAPS, RANDOM_START, LIDAR_NOISE = args.max_speed, args.maps, args.random_start, args.lidar_noise
    STEER_DELAYS = [int(d) for d in args.steer_delay.split(',')]
    with open(os.path.join(out_dir, 'config.json'), 'w') as f:
        json.dump({'args': vars(args), 'env': dataclasses.asdict(env_config(STEER_DELAYS[0]))}, f,
                  indent=1, default=str)

    venv = VecMonitor(BatchedSubprocVecEnv(make_env, args.workers, args.envs_per_worker, start_method='fork'))
    venv.seed(args.seed)
    model = PPO('MlpPolicy', venv, policy_kwargs=policy_kwargs(args.bc), learning_rate=args.lr,
                n_steps=args.n_steps, batch_size=args.batch_size, n_epochs=args.epochs, gamma=args.gamma,
                gae_lambda=args.gae_lambda, clip_range=args.clip, ent_coef=0.0, vf_coef=0.5, max_grad_norm=0.5,
                target_kl=args.target_kl, seed=args.seed, device='cpu', verbose=0)
    load_bc(model.policy, args.bc)
    model.set_logger(configure(out_dir, ['stdout', 'csv']))
    anchor = None
    if args.bc_anchor > 0:
        anchor = BCAnchor(model.policy, np.load(args.anchor_data)['X'], NumpyPolicy.load(args.anchor_policy),
                          args.bc_anchor, max_grad_norm=model.max_grad_norm, seed=args.seed)
        print(f'BC anchor: weight {args.bc_anchor}, {len(anchor.obs)} real observations, start drift {anchor.drift()}')
    stats = EpisodeStats(out_dir, args.save_every, anchor)

    t0 = time.perf_counter()
    if args.warmup > 0:
        print(f'--- critic warm-up: {args.warmup} steps, actor frozen ---')
        set_actor_frozen(model.policy, True)
        model.learn(args.warmup, callback=stats, reset_num_timesteps=True)
        set_actor_frozen(model.policy, False)
    print(f'--- PPO: {args.steps} steps ---')
    model.learn(args.steps, callback=stats, reset_num_timesteps=args.warmup <= 0)
    minutes = (time.perf_counter() - t0) / 60
    save(model, out_dir, 'final')
    venv.close()
    print(f'trained {model.num_timesteps} steps in {minutes:.1f} min ({model.num_timesteps / minutes / 60:.0f} steps/s)')

    if not args.no_eval:
        subprocess.run([sys.executable, '-W', 'ignore', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'eval_policy.py'),
                        os.path.join(out_dir, 'policy_final.npz'), '--out', os.path.join(out_dir, 'eval.json'),
                        '--steer-delay', str(max(STEER_DELAYS))]
                       + (['--max-speed', str(args.max_speed)] if args.max_speed else []),
                       check=True)


if __name__ == '__main__':
    main()
