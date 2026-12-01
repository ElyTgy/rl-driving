# rl-driving: learned driving for our F1TENTH car

A small neural network drives the car from the lidar scan, speed and yaw rate. It was first trained by
behavioural cloning (BC, `bc_v2`) on recorded gap_follow runs, then fine-tuned with reinforcement learning
(PPO) in the simulator. On the car, the network runs in plain numpy inside a ROS 2 node, behind the team's
milestone 5 safety stack (package `project_ltd`: AEB safety node, drive arbiter, lap counter, stop node).

This page explains how to **set up a Jetson from scratch and drive the car**. Simulator use and details
are kept in local notes (not on GitHub).

---

## What runs on the car

```
bc_drive_node ──/gap_follow_drive──► drive_arbiter ──/drive──► car
safety_node ────/safety_drive, /aeb_true──►  ▲   (AEB: stage 1 slows to 0.85 m/s, stage 2 stops)
lap_count ──────/safety_drive───────────────┤   (stops the car after target_laps)
stop_node ──────/stop───────────────────────┘   (press Space: stop and stay stopped)
```

- `ros/bc_drive_launch.py` starts the safety node, the arbiter, the lap counter and our driving node
  (`ros/bc_drive_node.py`), and records a rosbag. The stop node runs in its own terminal.
- The driving node runs **any exported policy file** (`.npz`), BC or RL: choose it with `policy_path:=`.
  Without it, the node uses `checkpoints/bc_v2.npz` (the BC policy).
- The node needs only numpy, no torch. It imports the shared code from this repo's `src/` folder.

---

## 1. One-time setup on a new Jetson

### What the Jetson needs first
- **ROS 2 Humble**, sourced in every terminal (`source /opt/ros/humble/setup.bash`).
- **The car drivers** (lidar, VESC/odometry, IMU, camera), set up as for milestone 5. Check that these
  topics exist when the drivers run: `ros2 topic list | grep -E "^/scan|^/odom|/sensors/imu/raw"`.
- **The team's MS5 package `project_ltd`**, built in the colcon workspace and sourced. From the workspace:
  ```bash
  colcon build --packages-select project_ltd
  source install/local_setup.bash
  ```
  Check: `ros2 pkg executables project_ltd` lists `safety_node`, `drive_arbiter`, `lap_count`, `stop_node`.
- **numpy in the ROS Python**: `python3 -c "import numpy; print(numpy.__version__)"`.
  If that fails: `sudo apt install python3-numpy`.

### Get this repo onto the Jetson
Put it **outside** the colcon workspace (e.g. `~/rl-driving`), so colcon never tries to build it.

**Option A, with git** (the Jetson needs internet access and access to the GitHub repo):
```bash
git clone -b real-driving https://github.com/ElyTgy/rl-driving.git ~/rl-driving
```
Later updates: `cd ~/rl-driving && git pull`.

**Option B, copy from the laptop** (no internet needed on the Jetson). On the laptop:
```bash
cd ~/sim_ws/src/rl-driving
rsync -av --mkpath --exclude __pycache__ src ros <jetson-user>@<jetson-ip>:~/rl-driving/
```
Re-run the same command after code changes.

### Copy the policy files (always from the laptop)
Policy files are not in git (`checkpoints/` is gitignored), so copy them over. On the laptop:
```bash
cd ~/sim_ws/src/rl-driving
# the BC policy (the node's default)
rsync -av --mkpath checkpoints/bc_v2.npz <jetson-user>@<jetson-ip>:~/rl-driving/checkpoints/
# an RL policy, under a clear name (pick the run and checkpoint to test; see "Which policy" below)
rsync -av --mkpath checkpoints/rl/ppo_first/policy_final.npz <jetson-user>@<jetson-ip>:~/rl-driving/checkpoints/rl_ppo_first.npz
```
Each RL run saves `policy_<steps>.npz` checkpoints and `policy_final.npz` in `checkpoints/rl/<run name>/`.
Every run calls its last file `policy_final.npz`, so give each copy its own name on the Jetson.

### Check the setup (once)
```bash
cd ~/rl-driving
python3 -c "import sys; sys.path.insert(0, 'src'); \
from rl_driving.numpy_policy import NumpyPolicy; p = NumpyPolicy.load('checkpoints/rl_ppo_first.npz'); \
print('policy loads, input size', p.obs_dim)"
```
It should print `policy loads, input size 218`. An error about the preprocessing version means the policy
file and the code don't match: update the code (git pull / rsync) or copy a matching policy.

---

## 2. Driving the car (every session, 3 terminals)

In **every** terminal first:
```bash
source /opt/ros/humble/setup.bash
source <your colcon workspace>/install/local_setup.bash     # for project_ltd and the car drivers
cd ~/rl-driving
```

**Terminal 1: car drivers**, as for milestone 5. Check that `/scan`, `/odom` and `/sensors/imu/raw` publish.

**Terminal 2: stop node** (it reads Space from this terminal's keyboard):
```bash
ros2 run project_ltd stop_node
```

**Terminal 3: the driving stack.** With the RL policy:
```bash
ros2 launch ros/bc_drive_launch.py mode:=car policy_path:=$HOME/rl-driving/checkpoints/rl_ppo_first.npz max_speed:=1.0
```
With the BC policy (the default):
```bash
ros2 launch ros/bc_drive_launch.py mode:=car max_speed:=1.0
```
Use an **absolute** `policy_path` (`$HOME/...`), since the node runs as a separate process.

The node first logs `waiting for: ...` until scan, odometry and IMU arrive, then prints the loaded policy
and starts driving. A bag of the inputs and commands goes to `~/bc_logs/bc_run_<time>/`.

**Stopping:** press **Space** in terminal 2. The arbiter keeps the car stopped until you relaunch
(Ctrl-C terminal 3, then launch again). Keep the physical kill switch in hand: Ctrl-C over SSH is not an
emergency stop.

### Launch options
| option | default | meaning |
|---|---|---|
| `mode:=car` | `car` | `car` reads `/odom` + IMU and runs the lap counter; `sim` is for the simulator |
| `policy_path:=...` | `checkpoints/bc_v2.npz` | which policy file to drive with (BC or RL) |
| `max_speed:=1.0` | `1.0` | cap on the speed the policy asks for, in m/s |
| `target_laps:=1` | `1` | the lap counter stops the car after this many laps |
| `record:=false` | `true` | record a rosbag of each run |
| `log_dir:=~/bc_logs` | `~/bc_logs` | where the rosbags go |

**Match `max_speed` to how the policy was trained.** The current RL runs (`ppo_car2`, `ppo_car3`) train with
the speed capped at 1.0 m/s, so drive them with `max_speed:=1.0`. A policy trained with a different cap
should be driven at that cap.

### Which policy
| policy | where (laptop) | notes |
|---|---|---|
| `bc_v2` | `checkpoints/bc_v2.npz` | behavioural cloning only; reliable counterclockwise, fails clockwise |
| `ppo_first` | `checkpoints/rl/ppo_first/policy_final.npz` | first RL fine-tune; in the sim: more obstacle passes than bc_v2, few crashes |
| newer RL runs | `checkpoints/rl/<run>/policy_*.npz` | check `checkpoints/rl/<run>/eval.json` (or run `rl/eval_policy.py`) before taking one to the car |

Clockwise driving is not solved yet by any policy: expect the AEB to stop the car at the first turn.

### Before the first drive with a new setup (wheels off the ground)
- `ros2 topic hz /gap_follow_drive` shows about 38 Hz.
- Hold a board close on the car's **right**: the logged steering goes **positive** (left, away from it).
- Turn the car **left** by hand: the logged yaw rate is **positive** and roughly in rad/s (not 50+).
- On the first real drive, the logged speed must be positive (about the commanded speed). If it is
  negative, the odometry sign is not what the recorded data showed: stop and check.

---

## 3. Updating the car after new training
1. On the laptop, pick the policy file (see "Which policy").
2. Copy it to the Jetson under a new name (see "Copy the policy files").
3. If the code changed too: `git pull` on the Jetson (option A) or rerun the `rsync` of `src` and `ros`
   (option B). The policy and the code must use the same preprocessing version, which the check in
   section 1 confirms.
4. Launch with `policy_path:=` pointing to the new file.

---

## Repo layout
| folder | what |
|---|---|
| `src/` | the Python code that other code imports (observation preprocessing, car signal conversions, the numpy policy, BC and RL libraries) |
| `ros/` | the driving node, the car launch file, simulator configs |
| `bc/` | BC scripts: build the dataset, train, export the policy |
| `rl/` | RL scripts: train with PPO, evaluate policies, make simulator tracks |
| `checkpoints/`, `processed/`, `raw-data/` | models, built datasets and recordings (gitignored) |
