"""Behavioural cloning: the steering network and its training loop.

The network maps an observation from `preprocess.make_observation` (OBS_DIM numbers) to one
normalised [steer, speed] pair (use `preprocess.action_to_steer` / `action_to_speed` for rad and m/s).
It is a plain MLP with tanh hidden layers, the same shape SB3's PPO actor uses with
net_arch=list(HIDDEN) and activation_fn=nn.Tanh, so the weights can be copied into PPO later
(PPO's net_arch must match the HIDDEN the model was trained with).
"""
import copy

import numpy as np
import torch
from torch import nn

from driving_common.preprocess import OBS_DIM, PREPROC_VERSION #OBS_DIM is the dimension of data fed to the network which is 2*N_BINS(108 after reducing lidar) +2 for speed and yaw_rate

# Hidden layer sizes. 2x64 is SB3's PPO default and is plenty for the wall_follow data:
# a linear ridge baseline already reaches the label-noise floor (~0.022 rad), so extra
# capacity only adds overfitting risk with ~5k samples.
# TODO: when there is more data (cv-nav expert, ~20k samples), try (256, 256) and compare
# on the same folds. Keep whichever is chosen in sync with PPO's net_arch.
HIDDEN = (64, 64)


class SteeringMLP(nn.Module):
    """obs (B, OBS_DIM) -> normalised actions (B, out_dim), or (B,) when out_dim is 1 (bc_v1).
    The output is linear, not squashed (like PPO's action mean)."""

    def __init__(self, obs_dim=OBS_DIM, hidden=HIDDEN, out_dim=2):
        super().__init__()
        layers, last = [], obs_dim
        for h in hidden:
            layers += [nn.Linear(last, h), nn.Tanh()]
            last = h
        self.body = nn.Sequential(*layers)
        self.head = nn.Linear(last, out_dim)

    def forward(self, obs):
        out = self.head(self.body(obs))
        return out.squeeze(-1) if out.shape[-1] == 1 else out


def predict(model, X, batch_size=4096):
    """Run the model on a numpy array, return a numpy array of normalised actions."""
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), batch_size):
            out.append(model(torch.as_tensor(X[i:i + batch_size], dtype=torch.float32)).numpy())
    return np.concatenate(out)


def train_bc(X_train, y_train, X_val=None, y_val=None, epochs=200, lr=1e-3, weight_decay=1e-4,
             batch_size=256, patience=30, seed=0, hidden=HIDDEN, verbose=False):
    """Train a SteeringMLP with MSE loss and Adam.

    If validation data is given, the weights from the epoch with the lowest val loss are returned
    (early stopping: training stops after `patience` epochs without improvement).
    Without validation data it trains for exactly `epochs` epochs (used for the final model).
    Returns (model, history) where history has per-epoch 'train' and 'val' MSE and 'best_epoch'.
    """
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = SteeringMLP(X_train.shape[1], hidden, 1 if y_train.ndim == 1 else y_train.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    # Cosine decay: big steps early, tiny steps at the end so the weights settle instead of bouncing.
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.01)
    loss_fn = nn.MSELoss()

    Xt = torch.as_tensor(X_train, dtype=torch.float32)
    yt = torch.as_tensor(y_train, dtype=torch.float32)
    has_val = X_val is not None
    history = {'train': [], 'val': [], 'best_epoch': epochs - 1}
    best_val, best_state, since_best = np.inf, None, 0

    for epoch in range(epochs):
        model.train()
        order = rng.permutation(len(Xt))             # reshuffle rows every epoch
        for i in range(0, len(order), batch_size):
            idx = order[i:i + batch_size]
            opt.zero_grad()
            loss = loss_fn(model(Xt[idx]), yt[idx])
            loss.backward()
            opt.step()
        sched.step()

        history['train'].append(float(np.mean((predict(model, X_train) - y_train) ** 2)))
        if has_val:
            val_mse = float(np.mean((predict(model, X_val) - y_val) ** 2))
            history['val'].append(val_mse)
            if val_mse < best_val:
                best_val, best_state, since_best = val_mse, copy.deepcopy(model.state_dict()), 0
                history['best_epoch'] = epoch
            else:
                since_best += 1
                if since_best >= patience:
                    break
        if verbose and epoch % 20 == 0:
            print(f'epoch {epoch:3d}  train {history["train"][-1]:.4f}'
                  + (f'  val {history["val"][-1]:.4f}' if has_val else ''))

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history


def save_model(model, path, **extra):
    """Save weights plus what is needed to rebuild and use the model correctly."""
    torch.save({
        'state_dict': model.state_dict(),
        'obs_dim': model.body[0].in_features,
        'hidden': tuple(m.out_features for m in model.body if isinstance(m, nn.Linear)),
        'out_dim': model.head.out_features,
        'preproc_version': PREPROC_VERSION,
        **extra,
    }, path)


def load_model(path):
    """Load a model saved with save_model. Refuses a model built for another preprocessing version."""
    ckpt = torch.load(path, weights_only=False)
    if ckpt['preproc_version'] != PREPROC_VERSION:
        raise ValueError(f'model uses preprocessing v{ckpt["preproc_version"]}, code is v{PREPROC_VERSION}')
    model = SteeringMLP(ckpt['obs_dim'], ckpt['hidden'], ckpt.get('out_dim', 1))
    model.load_state_dict(ckpt['state_dict'])
    model.eval()
    return model, ckpt
