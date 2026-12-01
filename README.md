# rl-driving

## Setup on the Jetson

1. Have ROS 2 Humble, the car drivers, and the team's `project_ltd` package built and sourced.

2. Get the code (outside the colcon workspace):
   ```bash
   git clone https://github.com/ElyTgy/rl-driving.git ~/rl-driving
   ```

3. Copy a policy from the laptop (policies are not in git):
   ```bash
   rsync -av --mkpath checkpoints/rl/ppo_car3/policy_final.npz <jetson-user>@<jetson-ip>:~/rl-driving/checkpoints/ppo_car3.npz
   ```

4. Check that it loads:
   ```bash
   cd ~/rl-driving
   python3 -c "import sys; sys.path.insert(0, 'src'); from driving_common.numpy_policy import NumpyPolicy; NumpyPolicy.load('checkpoints/ppo_car3.npz'); print('ok')"
   ```

## Run

```bash
# terminal 1: car drivers, as for milestone 5
# terminal 2:
ros2 run project_ltd stop_node
# terminal 3:
cd ~/rl-driving
ros2 launch ros/bc_drive_launch.py mode:=car policy_path:=$HOME/rl-driving/checkpoints/ppo_car3.npz max_speed:=1.0
```
Press Space in terminal 2 to stop.
