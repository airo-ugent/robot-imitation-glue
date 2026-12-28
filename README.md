# robot-imitation-glue

Framework to reduce engineering efforts in using imitation learning for robot manipulation.

Facilitates:
- Dataset Collection (Lerobot dataset format) through **teleoperation** (Gello, SpaceMouse and phone via [airo-teleop](https://github.com/airo-ugent/airo-teleop), but you can easily add others)
- Modifying/filtering **Lerobot Datasets**
- Replaying datasets on real hardware (for debugging)
- **Evaluating trained policies** on real hardware and save rollout observations(supports Lerobot ACT/ DP, OpenVLA, Pi0 and Pi-Fast but you can easily add others)

Everything is visualized using Rerun.


The code is written modularly so that you can easily:

1) integrate a new hardware setup
2) evaluate new learning algorithms
3) integrate new teleoperation methods


## Some core design decisions and assumptions

- code to describe and train networks for policy is mostly not part of this codebase (the exception being the small plain-pytorch BC and DiT baselines in `robot_imitation_glue/baseline/`), recommended flow is to collect dataset here, train in separate codebase and then evalute the trained policy using a webserver (to avoid dependency issues and maintain separation of concerns).

- policies and teleop devices are both abstracted as agents.

- we assume a single robot arm + gripper. The default control interface is absolute end-effector poses + absolute gripper width (`BaseEnv.act`). Envs can also accept absolute joint configurations + gripper width (`BaseEnv.act_joints`, implemented by the station envs and the mock env); `ActionType` in `base.py` names the action spaces.

- we use the Lerobot dataset format and tooling to store demonstrations and rollouts.

- Callbacks are provided to switch between different action formats for the dataset/ policies:
![](docs/action-flow.png)


## Documentation

- [Debugging best practices](docs/debugging.md): replaying episodes, running inference offline, hardware-free testing with the mock env, dataset utilities and the common pitfalls.


## Examples

2 examples are available of how to integrate this codebase for your robot.
Both are powered using our airo-mono repo, but you can freely select a control stack for your hardware.

Both stations are a small subclass of `ManipulatorStation` ([`robot_imitation_glue/station_env.py`](robot_imitation_glue/station_env.py)),
which works with any airo-robots `PositionManipulator` + parallel gripper and a wrist and scene camera. To add a
station (e.g. a RealMan arm), create the robot and the camera factories in a new station file (subclass
`TabletopStation` from the same file for the safety checks of the UR stations) and override
`preprocess_images`, `is_safe_pose` or `servo_gripper` where it differs. The teleop devices
(`make_gello_agent`, `make_spacemouse_agent`, `make_phone_agent` in
[`agents/airo_teleop_agent.py`](robot_imitation_glue/agents/airo_teleop_agent.py)) work with any station.

### UR5station

[`robot_imitation_glue/ur5station/`](robot_imitation_glue/ur5station/): UR5e + Schunk EGK40 gripper, teleoperated with a
Gello arm, with a scene and a wrist camera. Contains the env (`ur5_robot_env.py`), data collection
(`data_collection.py`), dataset preparation (`prepare_datasets.py`, e.g. EEF to joint actions via IK), episode replay
(`replay.py`), the LeRobot training configs (`lerobot_train/`), evaluation of LeRobot policies such as ACT and Diffusion
Policy (`eval_lerobot.py`, `--state joints` or `eef`) and evaluation of pi0 (`eval_pi0.py`).

### UR3station

[`robot_imitation_glue/ur3station/`](robot_imitation_glue/ur3station/): UR3e + Robotiq 2F-85 gripper, teleoperated with
a SpaceMouse using relative (delta) actions. Contains the env (`ur3_robot_env.py`), data collection (`data_collection.py`) and
OpenVLA evaluation (`eval_openvla.py`).


## Development

### installation

We use [uv](https://docs.astral.sh/uv/) for dependency management.

- clone this repo with its submodules: `git clone --recurse-submodules git@github.com:airo-ugent/robot-imitation-glue.git`
  (already cloned? `git submodule update --init --recursive`)
- create the environment: `uv sync --all-extras`
- run anything in it with `uv run <cmd>`, e.g. `uv run pytest test/`

Everything that lives in a submodule, and everything that is heavy or hardware-only, is an
optional extra, so you can install only what you need instead of `--all-extras`:

| extra | contents |
| --- | --- |
| `airo` | vendored `airo-ipc` + `airo-mono` packages (typing, dataset-tools, spatial-algebra, camera-toolkit, robots with the UR driver) |
| `lerobot` | vendored `lerobot` (airo-ugent fork of huggingface/lerobot, v0.6.1): dataset recording/replay, `lerobot-train` and the lerobot agents |
| `teleop` | vendored `airo-teleop` packages: teleop devices (Gello, SpaceMouse, phone) and their agents |
| `baseline` | `torch` / `torchvision` / `transformers`, for policies that run in-process |
| `hardware` | vendor SDKs of the UR3/UR5 stations (RealSense, Schunk, Dynamixel, SpaceMouse, UR IK) |
| `remote-policy` | client for policies served over HTTP (OpenVLA) |

A bare `uv sync` (no extras) needs no submodule checkout; that is what CI uses to run the tests.


