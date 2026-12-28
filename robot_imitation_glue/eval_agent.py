import time

import cv2
import loguru
import numpy as np
import rerun as rr
from lerobot.datasets.lerobot_dataset import LeRobotDataset

from robot_imitation_glue.action_spaces import (
    DEFAULT_MAX_JOINT_DELTA,
    approach_teleop_joint_configuration,
    approach_teleop_pose,
    confirm_joint_approach,
    confirm_pose_approach,
    is_joint_action_type,
    joint_target_is_safe,
    resolve_action_type,
)
from robot_imitation_glue.base import BaseAgent, BaseDatasetRecorder, BaseEnv
from robot_imitation_glue.preprocessing import lerobot_tensor_to_image
from robot_imitation_glue.utils import precise_wait

# create type for callable that takes obs and returns action


logger = loguru.logger


class State:
    rollout_active = False
    is_stopped = False


class Event:
    start_rollout = False
    stop_rollout = False
    quit = False

    def clear(self):
        for attr in self.__dict__:
            setattr(self, attr, False)


def init_keyboard_listener(event: Event, state: State):
    # Allow to exit early while recording an episode or resetting the environment,
    # by tapping the right arrow key '->'. This might require a sudo permission
    # to allow your terminal to monitor keyboard events.

    # Only import pynput if not in a headless environment
    from pynput import keyboard

    def on_press(key):
        try:
            # "space bar"
            if key == keyboard.Key.enter and not state.rollout_active:
                event.start_rollout = True

            elif key == keyboard.Key.enter and state.rollout_active:
                event.stop_rollout = True

            elif hasattr(key, "char") and key.char == "q":
                event.quit = True
        except Exception as e:
            print(f"Error handling key press: {e}")

    listener = keyboard.Listener(on_press=on_press)
    listener.start()

    return listener


def eval(  # noqa: C901
    env: BaseEnv,
    teleop_agent: BaseAgent,
    policy_agent: BaseAgent,
    recorder: BaseDatasetRecorder,
    policy_to_pose_converter,
    teleop_to_pose_converter,
    fps=10,
    eval_dataset: LeRobotDataset = None,
    eval_dataset_image_key: str = "scene",
    env_observation_image_key: str = "scene",
    policy_to_joints_converter=None,
    teleop_to_joints_converter=None,
    max_joint_delta: float = DEFAULT_MAX_JOINT_DELTA,
    confirm_joint_approach=confirm_joint_approach,
    confirm_pose_approach=confirm_pose_approach,
):
    """
    Evalulate a (policy) agent on a robot environment.

    You should also specify a teleop agent which allows to move the robot arm between policy rollouts to set the initial state.

    Rollouts are recorded using the provided dataset recorder.

    Controls: Enter starts/stops a rollout, q quits. During a rollout, q stops and saves it before quitting, without
    moving the robot back to the teleop device.

    You can provide a dataset to load the initial scene image from. This is useful to evaluate the policy on a specific scene.

    Args:
        env: robot environment
        teleop_agent: teleop agent
        policy_agent: policy agent
        recorder: dataset recorder
        policy_to_pose_converter: function to convert policy action to robot pose
        teleop_to_pose_converter: function to convert teleop action to robot pose
        fps: frames per second for the dataset recorder
        eval_dataset: dataset to load initial scene image from
        eval_dataset_image_key: key in the dataset to load the image from
        policy_to_joints_converter: function to convert policy action to an absolute joint configuration
        teleop_to_joints_converter: function to convert teleop action to an absolute joint configuration
        max_joint_delta: (joint actions) joint targets further than this (rad, per joint) from the measured
            configuration are not sent to the robot, None disables the check
        confirm_joint_approach: (joint actions) called as confirm(current_joints, target_joints) before the robot
            is moved slowly to the teleop configuration, should raise to abort. None skips the confirmation.
        confirm_pose_approach: (EEF actions) same, called as confirm(current_pose, target_pose) before the robot is
            moved slowly to the teleop pose. Not called if the robot is already at that pose.

    The action space of the env/agent pair (env.ACTION_SPEC.action_type) determines which converters are
    used: the *_to_pose_converters with `env.act` for EEF actions, the *_to_joints_converters with
    `env.act_joints` for joint actions. The joint converters receive the measured joint configuration of
    the robot, joint targets are not integrated over time. Before each teleop phase, the robot is moved slowly
    (moveJ) to the configuration of the teleop device, as is done with a moveL for EEF actions.

    See `action_spaces.resolve_action_type` for how the ACTION_SPECs of env and agents are checked.
    """
    action_type = resolve_action_type(env, teleop_agent, policy_agent)
    is_joint_action = is_joint_action_type(action_type)

    if is_joint_action:
        assert (
            policy_to_joints_converter is not None and teleop_to_joints_converter is not None
        ), f"env/agents use {action_type.value} actions, so the joint converters have to be provided."

    state = State()
    event = Event()
    listener = init_keyboard_listener(event, state)

    rr.init("robot_imitation_glue", spawn=True)

    control_period = 1 / fps
    num_rollouts = recorder.n_recorded_episodes

    while not state.is_stopped:

        initial_scene_image = None
        instruction = None

        # load initial image from the dataset if provided. display it on top of the current scene image,
        # this allows to set the initial state of the scene.
        if eval_dataset is not None:
            n_dataset_episodes = eval_dataset.num_episodes
            if num_rollouts < n_dataset_episodes:
                eval_dataset_episode = num_rollouts
            else:
                eval_dataset_episode = -1

            if eval_dataset_episode > -1:
                # get initial scene image
                step_idx = eval_dataset.meta.episodes[eval_dataset_episode]["dataset_from_index"]
                initial_scene_image = eval_dataset[step_idx][eval_dataset_image_key]

                # convert to numpy array of uint8 values
                initial_scene_image = lerobot_tensor_to_image(initial_scene_image)

                instruction = eval_dataset[step_idx]["task"]
                logger.info(
                    f"Loading initial state of episode {eval_dataset_episode} from eval dataset with instruction: {instruction}."
                )

            if initial_scene_image is not None:
                # show initial scene image
                rr.log("initial_scene_image", rr.Image(initial_scene_image))

        target_pose = env.get_robot_pose_se3()
        target_gripper_state = env.get_gripper_opening()

        logger.info("Start teleop")
        # teleop agents that hold a target (e.g. the phone) restart from the measured robot state, not from where
        # they were before the rollout: the robot is moved to their first action below.
        teleop_agent.reset()
        if is_joint_action:
            # first move slowly to the configuration of the teleop device
            approach_teleop_joint_configuration(env, teleop_agent, teleop_to_joints_converter, confirm_joint_approach)
        else:
            # first move slowly to the initial pose of the teleop device
            approach_teleop_pose(env, teleop_agent, teleop_to_pose_converter, confirm_pose_approach)
        # an Enter from before or during the approach (e.g. the one that confirmed it) must not start the policy
        event.start_rollout = False

        while not state.rollout_active:
            cycle_end_time = time.time() + control_period

            observations = env.get_observations()

            vis_image = observations[env_observation_image_key]

            rr.log("scene", rr.Image(vis_image))
            if initial_scene_image is not None:
                # blend initial scene image with current scene image
                blended_image = cv2.addWeighted(initial_scene_image, 0.5, vis_image, 0.5, 0)
                rr.log("initial_scene_image", rr.Image(blended_image))

            action = teleop_agent.get_action(observations)
            logger.debug(f"teleop action: {action}")

            # convert teleop action to env action
            if is_joint_action:
                current_joints = env.get_joint_configuration()
                target_joints, target_gripper_state = teleop_to_joints_converter(
                    current_joints, env.get_gripper_opening(), action
                )
                logger.debug(f"robot_target_joints: {target_joints}")

                if joint_target_is_safe(current_joints, target_joints, max_joint_delta):
                    env.act_joints(
                        robot_joints=target_joints,
                        gripper_pose=target_gripper_state,
                        timestamp=time.time() + control_period,
                    )
            else:
                target_pose, target_gripper_state = teleop_to_pose_converter(target_pose, target_gripper_state, action)
                logger.debug(f"robot_target_pose: {target_pose}")

                executed = env.act(
                    robot_pose_se3=target_pose,
                    gripper_pose=target_gripper_state,
                    timestamp=time.time() + control_period,
                )
                if executed is False:
                    # refused by the env, continue from the robot pose instead of drifting away from it
                    target_pose = env.get_robot_pose_se3()

            if cycle_end_time > time.time():
                precise_wait(cycle_end_time)

            if event.quit:
                state.is_stopped = True
                listener.stop()
                recorder.finish_recording()
                logger.info("Stop evaluation")
                return

            if event.start_rollout:
                state.rollout_active = True
            event.clear()

        logger.info("Start rollout")
        recorder.start_episode()

        # reset to clear action buffers for chunking agents
        policy_agent.reset()

        while not state.is_stopped and state.rollout_active:
            cycle_end_time = time.time() + control_period

            observations = env.get_observations()

            vis_image = observations[env_observation_image_key].copy()

            ## print number of episodes to image
            cv2.putText(
                vis_image,
                f"Episode: {recorder.n_recorded_episodes}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 0, 0),
                1,
            )
            rr.log("scene", rr.Image(vis_image))

            action = policy_agent.get_action(observations)
            logger.debug(f"policy action: {action}")

            # convert  action to env action
            if is_joint_action:
                current_joints = env.get_joint_configuration()
                new_robot_target_joints, new_target_gripper_state = policy_to_joints_converter(
                    current_joints, env.get_gripper_opening(), action
                )
                logger.debug(f"new_robot_target_joints: {new_robot_target_joints}")
                logger.debug(f"current robot joints: {current_joints}")

                # a refused target is not executed, the robot holds its configuration. The policy action is
                # still recorded, as the eval dataset logs what the policy predicted.
                if joint_target_is_safe(current_joints, new_robot_target_joints, max_joint_delta):
                    env.act_joints(
                        robot_joints=new_robot_target_joints,
                        gripper_pose=new_target_gripper_state,
                        timestamp=time.time() + control_period,
                    )
            else:
                new_robot_target_pose, new_target_gripper_state = policy_to_pose_converter(
                    target_pose, target_gripper_state, action
                )
                logger.debug(f"new_robot_target_pose: {new_robot_target_pose}")
                logger.debug(f"current robot pose: {env.get_robot_pose_se3()}")

                # a refused pose is still recorded, as the eval dataset logs what the policy predicted
                executed = env.act(
                    robot_pose_se3=new_robot_target_pose,
                    gripper_pose=new_target_gripper_state,
                    timestamp=time.time() + control_period,
                )
                if executed is False:
                    # continue from the robot pose instead of drifting away from it
                    new_robot_target_pose = env.get_robot_pose_se3()

            recorder.record_step(observations, action)

            if not is_joint_action:
                target_pose = new_robot_target_pose
            target_gripper_state = new_target_gripper_state

            if cycle_end_time > time.time():
                precise_wait(cycle_end_time)

            if event.stop_rollout or event.quit:
                state.rollout_active = False
                num_rollouts += 1
                logger.info(f"Stop rollout {num_rollouts}")
                recorder.save_episode()
                logger.info(f"Saved episode {recorder.n_recorded_episodes}")
                # not event.clear(): a q pressed while the episode was being saved also has to quit
                event.stop_rollout = False
                if event.quit:
                    listener.stop()
                    recorder.finish_recording()
                    logger.info("Stop evaluation")
                    return


if __name__ == "__main__":
    """example of how to use the eval function"""
    import os
    import shutil

    from robot_imitation_glue.dataset_recorder import LeRobotDatasetRecorder
    from robot_imitation_glue.mock import MockAgent, MockEnv, mock_agent_to_pose_converter

    env = MockEnv()
    env.reset()
    teleop_agent = MockAgent()
    policy_agent = MockAgent()

    if os.path.exists("datasets/demo"):
        dataset = LeRobotDataset(repo_id="mock", root="datasets/demo")
    else:
        dataset = None
    # create a dataset recorder

    dataset_name = "mock_eval"  # replaced on every run
    if os.path.exists(f"datasets/{dataset_name}"):
        shutil.rmtree(f"datasets/{dataset_name}")
    dataset_recorder = LeRobotDatasetRecorder(
        example_obs_dict=env.get_observations(),
        example_action=np.zeros((7,), dtype=np.float32),
        root_dataset_dir=f"datasets/{dataset_name}",
        dataset_name=dataset_name,
        fps=10,
        use_videos=True,
    )

    eval(
        env,
        teleop_agent,
        policy_agent,
        dataset_recorder,
        mock_agent_to_pose_converter,
        mock_agent_to_pose_converter,
        fps=2,
        eval_dataset=dataset,
    )
