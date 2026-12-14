"""Inference agent for the DiT flow-matching policy."""

from __future__ import annotations

import time

import numpy as np
import torch
from loguru import logger

from robot_imitation_glue.base import BaseAgent
from robot_imitation_glue.baseline.agent import preprocess_image
from robot_imitation_glue.baseline.dit_policy import make_dit_policy
from robot_imitation_glue.baseline.policy import load_checkpoint, to_chw_float_image


class DiTAgent(BaseAgent):
    """Agent for inference with a policy trained by `robot_imitation_glue.baseline.train_dit`.

    The policy predicts a chunk of `prediction_horizon` actions at once. We execute only the first
    `action_chunk_size` of them and then replan from the new observation (receding horizon): the actions at the
    end of the horizon are the least accurate ones, and replanning keeps the policy reactive.

    `camera_key_mapping` maps the keys of the environment observation dict to the camera keys of the policy,
    `state_key` is the key of the proprioception vector in the environment observation dict.

    A policy trained with `train_dit --relative-actions` predicts targets relative to the observed pose; they are
    converted back to absolute [xyz, rot6d, ...] targets here, with the pose of the observation the chunk was
    predicted from. That pose is the observation's `reference_key` [xyz, rot6d] if the policy was trained with
    `--reference-key`, otherwise the [xyz, extrinsic xyz euler] start of the state.
    """

    def __init__(
        self,
        checkpoint_path,
        camera_key_mapping: dict[str, str],
        state_key: str,
        device: str = "cpu",
        action_chunk_size: int | None = None,
        n_sampling_steps: int = 10,
        reference_key: str | None = None,
    ):
        super().__init__()
        self.device = device
        self.policy, self.proprio_normalizer, self.action_normalizer, self.image_size, self.crop_ratio = (
            load_checkpoint(checkpoint_path, device, policy_class=make_dit_policy)
        )
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        self.relative_actions = bool(checkpoint.get("relative_actions", False))
        if self.relative_actions and checkpoint.get("reference_key") is not None and reference_key is None:
            raise ValueError(
                f"the policy was trained with the reference pose {checkpoint['reference_key']!r}: pass the observation "
                "key that holds it ([xyz, rot6d]) as reference_key"
            )
        self.reference_key = reference_key if checkpoint.get("reference_key") is not None else None
        del checkpoint
        self.camera_key_mapping = camera_key_mapping
        self.state_key = state_key
        self.n_sampling_steps = n_sampling_steps
        # execute half of the predicted horizon by default, as in the pusht-slim reference (16 predicted, 8 executed)
        self.action_chunk_size = action_chunk_size or self.policy.prediction_horizon // 2
        assert 0 < self.action_chunk_size <= self.policy.prediction_horizon

        missing = set(self.policy.camera_keys) - set(camera_key_mapping.values())
        assert not missing, f"no observation key mapped to the policy camera keys {missing}"

        self.reset()

    def _preprocess(self, policy_key, image):
        """as training: crop + resize, except the spectrograms of an audio encoder (AST), which go in as they are."""
        config = self.policy.config
        if config.get("audio_encoder") == "ast" and policy_key in config.get("audio_keys", []):
            return to_chw_float_image(torch.as_tensor(np.ascontiguousarray(image))).unsqueeze(0)
        return preprocess_image(image, self.image_size, self.crop_ratio)

    def reset(self) -> None:
        """Drop the cached action chunk. Must be called between episodes, otherwise the first actions of a new
        episode are the leftovers of the previous one."""
        self._action_chunk = None
        self._chunk_index = 0

    def _predict_chunk(self, observation: dict) -> np.ndarray:
        images = {
            policy_key: self._preprocess(policy_key, observation[obs_key]).to(self.device)
            for obs_key, policy_key in self.camera_key_mapping.items()
        }
        state = torch.from_numpy(np.asarray(observation[self.state_key], dtype=np.float32)).unsqueeze(0)
        state = state.to(self.device)
        proprio = self.proprio_normalizer.normalize(state)

        start_time = time.time()
        actions = self.policy.sample(images, proprio, n_steps=self.n_sampling_steps)
        logger.info(f"DiT agent inference took {((time.time() - start_time)*1000):.2f} ms")

        actions = self.action_normalizer.unnormalize(actions)
        if self.relative_actions:
            from lerobot.processor.se3_relative_action_processor import relative_to_absolute_pose_actions

            if self.reference_key is None:
                reference, layout = state, "euler"
            else:
                reference = torch.as_tensor(np.asarray(observation[self.reference_key], dtype=np.float32))
                reference, layout = reference.unsqueeze(0).to(self.device), "rot6d"
            actions = relative_to_absolute_pose_actions(actions, reference, layout)
        return actions.squeeze(0).cpu().numpy()

    def get_action(self, observation: dict) -> np.ndarray:
        if self._action_chunk is None or self._chunk_index >= self.action_chunk_size:
            self._action_chunk = self._predict_chunk(observation)
            self._chunk_index = 0
        action = self._action_chunk[self._chunk_index]
        self._chunk_index += 1
        return action
