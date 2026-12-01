"""The PPO policy, started from the BC network (plan step 8), and its export back to the car format.

PPO (stable-baselines3) trains an actor-critic:
    actor  = obs -> mean action (2 numbers in [-1, 1]); during training the action is drawn from a Gaussian
             around that mean with a learned standard deviation exp(log_std), which is how PPO explores
    critic = obs -> V(obs), the expected future reward from here. Only used during training, then dropped.

The actor has exactly bc_v2's shape (218 -> 64 -> 64 -> 2, tanh, linear head; read from the .npz), and
load_bc copies bc_v2's weights into it, so before any training the PPO actor's mean action IS bc_v2.
SB3 layout used:
    policy.mlp_extractor.policy_net = [Linear W0, Tanh, Linear W1, Tanh]    actor body
    policy.action_net               = Linear W2                              actor head (the mean)
    policy.log_std                  = per-action log standard deviation
    policy.mlp_extractor.value_net  = [Linear, Tanh, Linear, Tanh]           critic body (separate weights)
    policy.value_net                = Linear -> V                            critic head
Choices:
    - log_std starts at -1.5 (std 0.22 in action units: ~0.09 rad of steering, ~0.17 m/s of speed): enough
      noise to explore near bc_v2's driving, not so much that the car mostly crashes from the start.
    - ortho_init=False, otherwise SB3 re-initialises the layers after we load them.
    - The critic body also starts from bc_v2's hidden layers (its features already describe the track and
      obstacles), with a zero head (V = 0 everywhere). Step 9 trains the critic first with the actor frozen.
    - No observation normalisation (no VecNormalize): make_observation already scales with fixed constants,
      and the car's node must see identical inputs.
export_numpy turns the trained actor's mean back into a NumpyPolicy (.npz), the format the eval script and
the ROS node already use (deterministic: no noise on the car).
"""
import numpy as np
import torch
from torch import nn

from driving_common.numpy_policy import NumpyPolicy

LOG_STD_INIT = -1.5


def bc_layers(npz_path):
    """(weights, biases) of an exported BC policy, checked to be [hidden, hidden, head] like bc_v2."""
    bc = NumpyPolicy.load(npz_path)
    if len(bc.weights) != 3:
        raise ValueError(f'{npz_path}: expected 2 hidden layers + head, got {len(bc.weights)} layers')
    return bc.weights, bc.biases


def policy_kwargs(npz_path, log_std_init=LOG_STD_INIT):
    """SB3 policy_kwargs for an actor (and critic) shaped like the BC network in npz_path."""
    weights, _ = bc_layers(npz_path)
    hidden = [weights[0].shape[0], weights[1].shape[0]]
    return dict(net_arch=dict(pi=hidden, vf=hidden), activation_fn=nn.Tanh, ortho_init=False,
                log_std_init=log_std_init)


def load_bc(policy, npz_path, critic_from_bc=True):
    """Copy the BC weights into an SB3 ActorCriticPolicy built with policy_kwargs(npz_path)."""
    weights, biases = bc_layers(npz_path)
    actor = [policy.mlp_extractor.policy_net[0], policy.mlp_extractor.policy_net[2], policy.action_net]
    with torch.no_grad():
        for layer, W, b in zip(actor, weights, biases):
            if tuple(layer.weight.shape) != W.shape:
                raise ValueError(f'layer shape {tuple(layer.weight.shape)} != BC {W.shape}')
            layer.weight.copy_(torch.as_tensor(W))
            layer.bias.copy_(torch.as_tensor(b))
        if critic_from_bc:
            critic = [policy.mlp_extractor.value_net[0], policy.mlp_extractor.value_net[2]]
            for layer, W, b in zip(critic, weights[:2], biases[:2]):
                layer.weight.copy_(torch.as_tensor(W))
                layer.bias.copy_(torch.as_tensor(b))
            policy.value_net.weight.zero_()
            policy.value_net.bias.zero_()


def export_numpy(policy):
    """The actor's mean action as a NumpyPolicy (save it with .save(path) for the eval script / ROS node)."""
    layers = [policy.mlp_extractor.policy_net[0], policy.mlp_extractor.policy_net[2], policy.action_net]
    return NumpyPolicy([l.weight.detach().cpu().numpy() for l in layers],
                       [l.bias.detach().cpu().numpy() for l in layers])


def mean_action(policy, obs):
    """The actor's mean action (unclipped) for a batch of observations, as numpy."""
    with torch.no_grad():
        dist = policy.get_distribution(torch.as_tensor(np.asarray(obs, dtype=np.float32)))
        return dist.distribution.mean.cpu().numpy()


class BCAnchor:
    """Keeps the actor close to a BC policy on real car observations, during PPO training.

    Why: PPO only limits how far each single update moves the policy. Over thousands of updates it can drift far
    from bc_v2, and on the car (ppo_car3, 2026-12-01) that drift showed up as steering hard into the left wall,
    on real scans that look a bit different from the sim's. Here every PPO gradient step also gets the gradient
    of   coef * mean((actor mean(X) - anchor(X))^2)   over a random batch of X = real observations recorded on the
    car, and anchor = the BC policy's outputs on them. So on what the car actually sees, the policy stays near
    BC, while in situations the recordings never contain (other start poses, obstacle layouts, clockwise) RL is
    free to change it.

    How: wraps policy.optimizer.step, so the anchor's gradient is added to PPO's own before each step (then the
    total is clipped to max_grad_norm, as PPO does). Nothing happens while the actor is frozen (critic warm-up).
    drift() reports how far the policy is from the anchor on all the real observations.
    """

    def __init__(self, policy, obs, anchor_policy, coef, batch_size=1024, max_grad_norm=0.5, seed=0):
        self.policy, self.coef, self.batch_size, self.max_grad_norm = policy, coef, batch_size, max_grad_norm
        obs = np.asarray(obs, dtype=np.float32)
        self.obs = torch.as_tensor(obs)
        self.target = torch.as_tensor(anchor_policy(obs).astype(np.float32))
        self.rng = np.random.default_rng(seed)
        self._optimizer_step = policy.optimizer.step
        policy.optimizer.step = self.step

    def actor_mean(self, obs):
        features = self.policy.extract_features(obs, self.policy.pi_features_extractor)
        return self.policy.action_net(self.policy.mlp_extractor.forward_actor(features))

    def step(self, *args, **kwargs):
        if self.coef > 0 and self.policy.action_net.weight.requires_grad:
            idx = torch.as_tensor(self.rng.integers(0, len(self.obs), self.batch_size))
            loss = self.coef * ((self.actor_mean(self.obs[idx]) - self.target[idx]) ** 2).mean()
            loss.backward()
            nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
        return self._optimizer_step(*args, **kwargs)

    def drift(self):
        """{'steer_diff', 'speed_diff'}: mean |policy - anchor| in action units on all the real observations
        (clipped to [-1, 1] like the car), and 'mse' (unclipped, what the anchor loss sees)."""
        with torch.no_grad():
            mean = self.actor_mean(self.obs)
        diff = (mean.clamp(-1, 1) - self.target.clamp(-1, 1)).abs().mean(0).numpy()
        return {'steer_diff': float(diff[0]), 'speed_diff': float(diff[1]),
                'mse': float(((mean - self.target) ** 2).mean())}
