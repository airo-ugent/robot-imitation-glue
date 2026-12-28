"""tests for the keyboard and approach logic of the eval loop with EEF actions, using the mock env (no hardware)."""

from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("lerobot.datasets.lerobot_dataset")

import robot_imitation_glue.eval_agent as eval_agent_module  # noqa: E402
from robot_imitation_glue import action_spaces  # noqa: E402
from robot_imitation_glue.base import BaseAgent, BaseDatasetRecorder  # noqa: E402
from robot_imitation_glue.mock import MockActionSpec, MockEnv, mock_agent_to_pose_converter  # noqa: E402


class ScriptedMockEnv(MockEnv):
    """sets keyboard events at the given observations and logs everything that moves the robot"""

    def __init__(self, holder, event_script, safe_approach=True):
        super().__init__()
        self.holder = holder
        self.event_script = event_script
        self.safe_approach = safe_approach
        self.n_observations = 0
        self.log = []
        self.reset()

    def get_observations(self):
        for attribute in self.event_script.get(self.n_observations, ()):
            setattr(self.holder["event"], attribute, True)
        self.n_observations += 1
        return super().get_observations()

    def act(self, robot_pose_se3, gripper_pose, timestamp):
        self.log.append("act")
        super().act(robot_pose_se3, gripper_pose, timestamp)

    def is_safe_approach_pose(self, pose):
        return self.safe_approach

    def move_robot_to_tcp_pose(self, pose):
        self.log.append("approach")
        MockEnv.act(self, pose, self.gripper_opening, 0)


class ConstantAgent(BaseAgent):
    ACTION_SPEC = MockActionSpec

    def __init__(self, dx):
        self.action = np.array([dx, 0, 0, 0, 0, 0, 0], dtype=np.float32)

    def get_action(self, observation):
        return self.action


class CountingRecorder(BaseDatasetRecorder):
    def __init__(self):
        self.episodes = []
        self.steps = 0
        self.finished = False

    def start_episode(self):
        self.steps = 0

    def record_step(self, obs, action):
        self.steps += 1

    def save_episode(self):
        self.episodes.append(self.steps)

    def finish_recording(self):
        self.finished = True

    @property
    def n_recorded_episodes(self):
        return len(self.episodes)


@pytest.fixture
def holder(monkeypatch):
    holder = {}

    def fake_init_keyboard_listener(event, state):
        holder["event"] = event
        return SimpleNamespace(stop=lambda: None)

    monkeypatch.setattr(eval_agent_module, "init_keyboard_listener", fake_init_keyboard_listener)
    for name in ("init", "log", "Image"):
        monkeypatch.setattr(eval_agent_module.rr, name, lambda *args, **kwargs: None)
    return holder


def run_eval(env, teleop_dx=5.0, confirm=None):
    recorder = CountingRecorder()
    eval_agent_module.eval(
        env,
        ConstantAgent(teleop_dx),
        ConstantAgent(1.0),
        recorder,
        policy_to_pose_converter=mock_agent_to_pose_converter,
        teleop_to_pose_converter=mock_agent_to_pose_converter,
        fps=50,
        env_observation_image_key="scene_image",
        confirm_pose_approach=confirm,
    )
    return recorder


@pytest.mark.parametrize("keys", [("quit",), ("stop_rollout", "quit")])
def test_quit_during_a_rollout(holder, keys):
    # observation 0: approach, 1: teleop + start, 2/3: rollout + quit
    env = ScriptedMockEnv(holder, {1: ("start_rollout",), 3: keys})
    recorder = run_eval(env)

    # the rollout is saved, and the robot does not move back to the teleop device
    assert recorder.episodes == [2]
    assert recorder.finished
    assert env.log == ["approach", "act", "act", "act"]


def test_quit_while_the_episode_is_saved(holder, monkeypatch):
    def save_episode(self):
        self.episodes.append(self.steps)
        holder["event"].quit = True

    monkeypatch.setattr(CountingRecorder, "save_episode", save_episode)
    env = ScriptedMockEnv(holder, {1: ("start_rollout",), 2: ("stop_rollout",)})
    assert run_eval(env).episodes == [1]
    assert env.log == ["approach", "act", "act"]


def test_enter_during_the_approach_does_not_start_the_policy(holder):
    env = ScriptedMockEnv(holder, {0: ("start_rollout",), 3: ("quit",)})
    recorder = run_eval(env)
    assert recorder.episodes == []
    assert env.log == ["approach", "act", "act", "act"]


def test_approach_needs_confirmation_and_a_safe_pose(holder):
    def abort(current_pose, target_pose):
        raise RuntimeError("aborted")

    env = ScriptedMockEnv(holder, {})
    with pytest.raises(RuntimeError, match="aborted"):
        run_eval(env, confirm=abort)
    assert env.log == []

    env = ScriptedMockEnv(holder, {}, safe_approach=False)
    with pytest.raises(RuntimeError, match="not safe"):
        run_eval(env)
    assert env.log == []


def test_no_confirmation_without_motion(holder):
    # e.g. a phone, which starts from the measured pose
    env = ScriptedMockEnv(holder, {1: ("quit",)})
    run_eval(env, teleop_dx=0.0, confirm=lambda current_pose, target_pose: pytest.fail("asked to confirm"))
    assert env.log == ["act"]


def test_typed_ahead_enter_does_not_confirm(monkeypatch):
    """the Enter that stopped a rollout is still in the terminal's input when the confirmation is asked"""
    pty = pytest.importorskip("pty")
    import os

    controller, terminal = pty.openpty()
    with os.fdopen(terminal) as stdin:
        monkeypatch.setattr(action_spaces.sys, "stdin", stdin)
        os.write(controller, b"\n")  # typed before the question

        def fake_input(prompt):
            os.write(controller, b"no\n")  # the answer to the question
            return stdin.readline()

        monkeypatch.setattr("builtins.input", fake_input)
        with pytest.raises(RuntimeError, match="aborted"):
            action_spaces.confirm_pose_approach(np.eye(4), np.eye(4))
    os.close(controller)
