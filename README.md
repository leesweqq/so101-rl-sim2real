<h1 align="center">SO101 Sim-to-Real Pick and Place</h1>

<p align="center">
  Vision-based pick and place for the SO101 arm, trained entirely in NVIDIA Isaac Lab and deployed on real hardware.
  <br>
  No real training images and no manual labels.
</p>

<p align="center">
  <a href="https://docs.isaacsim.omniverse.nvidia.com/latest/index.html"><img alt="Isaac Sim 6.2" src="https://img.shields.io/badge/Isaac%20Sim-6.2-76B900.svg"></a>
  <a href="https://isaac-sim.github.io/IsaacLab/"><img alt="Isaac Lab 3.0" src="https://img.shields.io/badge/Isaac%20Lab-3.0-76B900.svg"></a>
  <a href="https://github.com/huggingface/lerobot"><img alt="LeRobot 0.7.1" src="https://img.shields.io/badge/LeRobot-0.7.1-FFD21E.svg"></a>
  <img alt="Python 3.12" src="https://img.shields.io/badge/Python-3.12-3776AB.svg">
  <a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/License-MIT-blue.svg"></a>
  <img alt="Ubuntu 24.04" src="https://img.shields.io/badge/Ubuntu-24.04-E95420.svg">
</p>

<p align="center">
  <a href="media/training.mp4"><img src="media/training.webp" width="100%" alt="One hundred SO101 arms in Isaac Lab, shown at successive PPO iterations"></a>
  <br>
  <em>The same scene replayed with checkpoints from PPO iterations 0 to 2279, at 1.5× speed. <a href="media/training.mp4">Full-resolution video</a></em>
</p>

## Overview

The robot picks up a small paper box, places it in a tray and returns to its start pose. At run time the policy receives two RGB images and six joint angles, with no markers, depth camera or external tracking.

- **Teacher.** Learns how to move with PPO in 4,096 parallel environments. Its critic sees the exact simulator state, while its action network gets pose estimates with realistic vision errors.
- **Student.** Learns to see from simulated images only. Every frame is labeled automatically by the teacher and the simulator. On the robot, it finds the box and the tray and drives the arm with the teacher's action network.
- **Deployment.** Only the student runs on the robot. It has no access to simulator information.
- **Shared code.** The same tracking and safety code runs in simulation and on the robot.
- **Single file.** Environment, training, evaluation and the robot interface are all in [`so101_rl.py`](so101_rl.py).

## Real-Robot Results

<p align="center">
  <a href="media/real.mp4"><img src="media/real.webp" width="720" alt="A real SO101 picks up a paper box and places it in a tray, five times in a row"></a>
  <br>
  <em>Five consecutive runs on the real arm at 1.5× speed. In the third one, the box is moved while the arm is reaching for it. <a href="media/real.mp4">Full-resolution video</a></em>
</p>

Results with the released weights, checked by hand from the recorded images. The box started at a different position and angle in each run:

| Metric | Result |
|---|---|
| Box ends up in the tray | 12 / 12 |
| Grasped on the first attempt | 11 / 12 |
| Box flat in the tray, not leaning on the wall | 10 / 12 |
| Time per run, at 70% speed | 8.5 to 11.1 s |

The video shows the last five of these runs, including both in which the box ended up leaning. Twelve runs are a small sample, so treat this as an early indication.

## Simulation Results

Full camera pipeline, 512 episodes with random layouts:

| Metric | Success rate |
|---|---|
| Box grasped | 98% |
| Box flat in the tray | 89% |
| Flat, placed gently, no dragging or tray contact, arm back at the start pose | 68% |

## System Architecture

<p align="center">
  <img src="media/architecture.png" width="100%" alt="The teacher learns to act with PPO, the student learns to see from cameras, and only the student runs on the real SO101">
</p>

| | Teacher | Student |
|---|---|---|
| Learns | How to move | Where the box and the tray are |
| Input | Pose estimates and joint state; the critic also gets the exact simulator state | Two RGB images and six joint angles |
| Method | PPO, 4,096 environments | Supervised on its own rollouts (DAgger), 128 environments with cameras |
| Trained on | Simulation only | Simulation only |
| Labels | None needed, learns from rewards | Automatic: the teacher's action and the simulator's true poses |
| Network | MLP, 256-256-128 | Two ResNet18 encoders with spatial keypoints, pretrained on ImageNet |
| Runs on the robot | Its action network, inside the student policy | Yes |

### How the student is trained

The teacher drives the simulated arm at first, then the student gradually takes over, so it also learns from the situations its own errors lead to. In every frame, the student is trained to predict two things:

- **The teacher's action,** through an action head that is used only during training.
- **The true poses** of the box and the tray, and whether the box is held or placed.

On the robot, the predicted poses go through the tracker into the teacher's action network. The policy is therefore modular rather than end to end. In simulation, earlier versions that mapped images directly to actions placed the box in 70 to 72% of 128 episodes, compared with 90% for this design and the same vision network.

### Fixed rules

Two rule-based parts run the same code in simulation and on the robot:

- **Tracker.** Fuses the estimates over time. Once the box is grasped, it follows the box using forward kinematics.
- **Safety layer.** Enforces the order lift, turn, lower, open, and keeps the jaws off the desk.

### Closing the sim-to-real gap

No real image is used for training. Recordings from the real setup serve two other purposes: calibrating the simulation, including the camera poses, joint offsets and object textures, and testing the result.

| Gap | Approach |
|---|---|
| Camera poses and joint offsets | Fitted from 50 real demonstrations and stored in `real2sim.json`, plus a 0.75-pixel tilt correction of the front camera |
| Hard shadows, bright spots and desk color | Ray-traced from the simulated depth image with a random lamp, desk and surface brightness |
| Exposure, sharpening and blur of cheap cameras | Random image filters |
| Camera mounting | Randomized for every environment |
| Motor stiffness and latency | Randomized for every episode |
| Arm sags 4 to 10 mm below its command | Sag measured live and compensated |
| Box dragged sideways at release | Arm holds still until the gripper is open |
| Soft box turns by about 9° when released | Constant correction, `TWIST` in `so101_rl.py` |

Shadows and desk brightness mattered most. Without this randomization, the box estimate was shifted by about 8 mm on real photos.

On 700 photos from 10 recorded demonstrations, the median error of the released student is 6.4 mm for the box before the grasp and 2.7 mm for the tray. The tilt correction was measured on photos from the same set, so these numbers are slightly optimistic.

## Installation

Tested on Ubuntu 24.04 with an RTX 4070 (12 GB).

```bash
git clone https://github.com/leesweqq/so101-rl-sim2real.git
cd so101-rl-sim2real
```

1. Install [Isaac Lab](https://isaac-sim.github.io/IsaacLab/) in a conda environment named `env_isaaclab`.

2. For the real robot, install [LeRobot](https://huggingface.co/docs/lerobot/so101) in a conda environment named `lerobot`, calibrate the arm, then add the GUI package:

   ```bash
   conda run -n lerobot pip install customtkinter
   ```

3. From the root of this repository, download the SO101 model and build the scene assets:

   ```bash
   python3 so101_rl.py assets
   ```

The script switches to the right environment by itself and looks in `~/anaconda3/envs/`. For other locations, set `SO101_SIM_PY` and `SO101_REAL_PY` to the two Python executables.

## Quick Start

Pretrained weights are included. Watch the policy in Isaac Sim:

```bash
python3 so101_rl.py play
```

Record a video without opening a window:

```bash
python3 so101_rl.py play --envs 3 --video demo.mp4
```

Measure the success rate:

```bash
python3 so101_rl.py eval
```

## Training

Train the teacher:

```bash
python3 so101_rl.py teacher
```

Train the student:

```bash
python3 so101_rl.py student
```

Both commands write to `runs/`. The released weights came from several resumed runs with reward changes in between, so a single run from scratch may not reproduce them exactly.

## Running on the Real Robot

> [!WARNING]
> The included weights and `real2sim.json` match one specific setup. On a different arm, camera placement or object, recalibrate and retrain the student before running the policy.

1. Set the arm port, the calibration ID and the two cameras in `devices.json`. If two connected cameras are the same model, use their `/dev/v4l/by-path/` names.

2. Try the interface with a simulated arm. The real cameras are used, but no motor moves:

   ```bash
   python3 so101_rl.py real --sim
   ```

3. Check that the outlines on the front image match the box and the tray, then run:

   ```bash
   python3 so101_rl.py real
   ```

Start at 40 to 50% speed and keep a hand on <kbd>Esc</kbd>, which brings the arm to a smooth stop. The arm also stops if it is blocked, if an image is dark or lost, or if the time limit is reached.

## Checking Your Camera Setup

Training needs no real photos. To measure the pose error on your own setup, save recorded photos as `assets/real_check.npz` and run `python3 so101_rl.py check`. The photos used here show a private room and are not included. The file holds N photos:

| Array | Shape | Content |
|---|---|---|
| `front`, `wrist` | N × 120 × 160 × 3, `uint8` | RGB images |
| `q` | N × 6 | Joint angles in the simulation model |
| `label` | N × 9 | Reference box x, y, z, yaw; tray x, y, yaw; held; placed |
| `phase` | N | 0 before the grasp, 1 held, 2 placed |
| `ep` | N | Episode index |

Positions are in meters and angles in radians, in the arm base frame: x forward, y left, z up.

## Repository Structure

```text
so101-rl-sim2real/
├── so101_rl.py          # environment, training, evaluation, robot interface
├── devices.json         # arm port and cameras
├── real2sim.json        # fitted camera poses and joint offsets
├── LICENSE
├── assets/              # textures, kinematics, object layouts
├── media/               # figures and videos
└── runs/
    ├── student.pt       # complete policy: vision network and the teacher's action network
    └── teacher.pt       # teacher checkpoint, for resuming PPO
```

## Limitations

- The box sometimes ends up leaning against the tray wall. Along its long side, it has only 6 mm of clearance at each end.
- Only one box and one tray have been tested.
- Moving a camera or the arm base requires a new calibration.

## Acknowledgements

- [SO-ARM100](https://github.com/TheRobotStudio/SO-ARM100) by TheRobotStudio, for the arm design (Apache-2.0). The kinematics in `assets/` are derived from its model.
- [Isaac Lab](https://github.com/isaac-sim/IsaacLab) and Isaac Sim by NVIDIA. The SO101 simulation model is downloaded from the official Isaac assets and is not redistributed here.
- [RSL-RL](https://github.com/leggedrobotics/rsl_rl) for PPO, and [LeRobot](https://github.com/huggingface/lerobot) for motor control.

## License

Released under the [MIT License](LICENSE). Trademarks visible on the box belong to their owner and are not covered by this license. This project is not affiliated with the brand.
