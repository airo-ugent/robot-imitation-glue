import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")

from robot_imitation_glue.baseline.dit_agent import DiTAgent  # noqa: E402
from robot_imitation_glue.baseline.dit_policy import DiTPolicy  # noqa: E402
from robot_imitation_glue.baseline.policy import Normalizer, load_checkpoint, save_checkpoint  # noqa: E402

CAMERA_KEYS = ["observation.images.scene_image", "observation.images.wrist_image"]
PROPRIO_DIM = 7
ACTION_DIM = 7
IMAGE_SIZE = 64
HORIZON = 4


def make_policy():
    # tiny model so the tests run on cpu in seconds
    return DiTPolicy(
        camera_keys=CAMERA_KEYS,
        proprio_dim=PROPRIO_DIM,
        action_dim=ACTION_DIM,
        prediction_horizon=HORIZON,
        hidden_dim=32,
        n_layers=2,
        n_heads=2,
    )


def make_batch(batch_size=2):
    images = {key: torch.rand(batch_size, 3, IMAGE_SIZE, IMAGE_SIZE) for key in CAMERA_KEYS}
    proprio = torch.randn(batch_size, PROPRIO_DIM)
    actions = torch.randn(batch_size, HORIZON, ACTION_DIM)
    return images, proprio, actions


def make_observation():
    return {
        # images are HWC uint8 and of a different resolution than the policy input, as in the real environments
        "img1": np.random.randint(0, 255, (96, 128, 3), dtype=np.uint8),
        "img2": np.random.randint(0, 255, (96, 128, 3), dtype=np.uint8),
        "state": np.random.randn(PROPRIO_DIM).astype(np.float32),
    }


def make_agent(tmp_path, **kwargs):
    checkpoint_path = tmp_path / "policy.ckpt"
    save_checkpoint(
        checkpoint_path,
        make_policy(),
        Normalizer(torch.zeros(PROPRIO_DIM), torch.ones(PROPRIO_DIM)),
        Normalizer(torch.zeros(ACTION_DIM), torch.ones(ACTION_DIM)),
        IMAGE_SIZE,
    )
    loaded_policy, _, _, image_size, _ = load_checkpoint(checkpoint_path, policy_class=DiTPolicy)
    assert image_size == IMAGE_SIZE
    assert loaded_policy.camera_keys == CAMERA_KEYS
    return DiTAgent(
        checkpoint_path,
        camera_key_mapping={"img1": CAMERA_KEYS[0], "img2": CAMERA_KEYS[1]},
        state_key="state",
        n_sampling_steps=2,
        **kwargs,
    )


def test_policy_forward_pass():
    policy = make_policy()
    images, proprio, actions = make_batch()
    t = torch.rand(actions.shape[0])

    velocity = policy(actions, t, images, proprio)
    assert velocity.shape == actions.shape
    assert torch.all(torch.isfinite(velocity))


def test_adaln_zero_initialization_makes_the_blocks_identity():
    """the zero-initialized modulation projections are what makes it adaLN-*Zero*."""
    policy = make_policy()
    for block in policy.blocks:
        modulation = block.adaln_modulation[1]
        assert torch.all(modulation.weight == 0) and torch.all(modulation.bias == 0)
        hidden_dim = policy.config["hidden_dim"]
        x = torch.randn(2, HORIZON, hidden_dim)
        assert torch.allclose(block(x, torch.randn(2, hidden_dim)), x)
    # the output head is zero-initialized as well, so the predicted velocity starts at zero
    images, proprio, actions = make_batch()
    assert torch.all(policy(actions, torch.rand(2), images, proprio) == 0)


def test_flow_matching_loss_is_a_finite_scalar_with_gradients():
    policy = make_policy()
    images, proprio, actions = make_batch()

    loss = policy.compute_loss(images, proprio, actions)
    assert loss.ndim == 0 and torch.isfinite(loss) and loss.item() >= 0.0

    loss.backward()
    gradients = [p.grad for p in policy.parameters() if p.grad is not None]
    assert gradients, "the loss did not produce any gradient"
    assert any(torch.any(g != 0) for g in gradients)
    assert all(torch.all(torch.isfinite(g)) for g in gradients)


def test_loss_only_averages_over_the_in_episode_timesteps():
    policy = make_policy()
    images, proprio, actions = make_batch(batch_size=2)
    mask = torch.tensor([[1.0, 1.0, 0.0, 0.0], [1.0, 1.0, 1.0, 1.0]])

    torch.manual_seed(0)
    masked_loss = policy.compute_loss(images, proprio, actions, mask)

    # replay the same flow time and noise and check the masked mean by hand
    torch.manual_seed(0)
    t = torch.rand(actions.shape[0])
    noise = torch.randn_like(actions)
    x_t = (1 - t[:, None, None]) * noise + t[:, None, None] * actions
    error = (policy(x_t, t, images, proprio) - (actions - noise)) ** 2
    expected = error[mask.bool()].mean()
    assert torch.allclose(masked_loss, expected, atol=1e-6)

    # an all-ones mask must be identical to no mask at all (same scale, not summed over the horizon)
    torch.manual_seed(0)
    unmasked_loss = policy.compute_loss(images, proprio, actions)
    torch.manual_seed(0)
    assert torch.allclose(unmasked_loss, policy.compute_loss(images, proprio, actions, torch.ones_like(mask)))


def test_sampler_returns_an_action_chunk():
    policy = make_policy()
    images, proprio, _ = make_batch(batch_size=3)

    actions = policy.sample(images, proprio, n_steps=3)
    assert actions.shape == (3, HORIZON, ACTION_DIM)
    assert torch.all(torch.isfinite(actions))


def test_agent_returns_one_action_per_call_and_replans(tmp_path):
    chunk_size = 2
    agent = make_agent(tmp_path, action_chunk_size=chunk_size)

    actions = [agent.get_action(make_observation()) for _ in range(chunk_size)]
    for action in actions:
        assert isinstance(action, np.ndarray)
        assert action.shape == (ACTION_DIM,)
        assert np.all(np.isfinite(action))

    # the whole chunk was consumed, so the next call has to sample a new one
    first_chunk = agent._action_chunk
    agent.get_action(make_observation())
    assert agent._action_chunk is not first_chunk
    assert agent._chunk_index == 1


def test_agent_caches_the_chunk_and_reset_clears_it(tmp_path):
    agent = make_agent(tmp_path, action_chunk_size=3)

    first_action = agent.get_action(make_observation())
    cached_chunk = agent._action_chunk
    second_action = agent.get_action(make_observation())
    # the second action comes from the cached chunk, not from a new sample
    assert agent._action_chunk is cached_chunk
    assert np.allclose(first_action, cached_chunk[0]) and np.allclose(second_action, cached_chunk[1])

    agent.reset()
    assert agent._action_chunk is None and agent._chunk_index == 0
    agent.get_action(make_observation())
    assert agent._action_chunk is not cached_chunk


def test_agent_defaults_to_executing_half_of_the_horizon(tmp_path):
    assert make_agent(tmp_path).action_chunk_size == HORIZON // 2


def _pose_state_and_relative_chunk():
    """a state [xyz, euler, gripper] and a relative [xyz, rot6d, gripper] chunk: identity, then 1 cm along tool z."""
    state = np.array([0.3, -0.2, 0.25, np.pi, 0.2, -0.4, 0.05], dtype=np.float32)
    identity = [0, 0, 0, 1, 0, 0, 0, 1, 0, 0.04]
    forward = [0, 0, 0.01, 1, 0, 0, 0, 1, 0, 0.0]
    return state, torch.tensor([identity, forward] * (HORIZON // 2), dtype=torch.float32)


def test_relative_dit_dataset_and_agent_round_trip(tmp_path, monkeypatch):
    pytest.importorskip("lerobot.processor.se3_relative_action_processor")
    from scipy.spatial.transform import Rotation

    from robot_imitation_glue.baseline.train_dit import DiTDataset

    state, relative = _pose_state_and_relative_chunk()
    rotation = Rotation.from_euler("xyz", state[3:6]).as_matrix()
    absolute = relative.clone().numpy()
    absolute[:, :3] = state[:3] + (rotation @ relative[:, :3].numpy().T).T
    absolute[:, 3:6], absolute[:, 6:9] = rotation[:, 0], rotation[:, 1]

    class FakeLeRobotDataset:
        features = {"img": None, "observation.state": None, "action": None}

        def __getitem__(self, idx):
            return {
                "img": torch.rand(3, 16, 16),
                "observation.state": torch.from_numpy(state),
                "action": torch.from_numpy(absolute),
                "action_is_pad": torch.zeros(HORIZON, dtype=torch.bool),
            }

    dataset = DiTDataset(FakeLeRobotDataset(), ["img"], "observation.state", "action", 8, HORIZON, 1.0, True)
    _, _, actions, _ = dataset[0]
    np.testing.assert_allclose(actions.numpy(), relative.numpy(), atol=1e-5)

    policy = DiTPolicy(["img"], len(state), relative.shape[1], HORIZON, hidden_dim=32, n_layers=2, n_heads=2)
    checkpoint_path = tmp_path / "policy.ckpt"
    save_checkpoint(
        checkpoint_path,
        policy,
        Normalizer(torch.zeros(len(state)), torch.ones(len(state))),
        Normalizer(torch.zeros(relative.shape[1]), torch.ones(relative.shape[1])),
        8,
        extra={"relative_actions": True},
    )
    agent = DiTAgent(checkpoint_path, camera_key_mapping={"img": "img"}, state_key="state")
    assert agent.relative_actions
    monkeypatch.setattr(agent.policy, "sample", lambda *args, **kwargs: relative.unsqueeze(0))
    observation = {"img": np.zeros((16, 16, 3), dtype=np.uint8), "state": state}
    np.testing.assert_allclose(agent._predict_chunk(observation), absolute, atol=1e-5)


def test_absolute_checkpoints_stay_absolute(tmp_path):
    assert not make_agent(tmp_path).relative_actions


def test_relative_dit_with_a_rot6d_reference_key(tmp_path, monkeypatch):
    pytest.importorskip("lerobot.processor.se3_relative_action_processor")
    from robot_imitation_glue.baseline.train_dit import DiTDataset
    from robot_imitation_glue.preprocessing import euler_state_to_rot6d_pose, rot6d_pose_to_se3

    state, relative = _pose_state_and_relative_chunk()
    pose = euler_state_to_rot6d_pose(state)
    se3 = rot6d_pose_to_se3(pose)
    absolute = relative.clone().numpy()
    absolute[:, :3] = se3[:3, 3] + (se3[:3, :3] @ relative[:, :3].numpy().T).T
    absolute[:, 3:6], absolute[:, 6:9] = se3[:3, 0], se3[:3, 1]

    class FakeLeRobotDataset:
        features = {"img": None, "observation.state": None, "action": None, "observation.eef_pose": None}

        def __getitem__(self, idx):
            return {
                "img": torch.rand(3, 16, 16),
                "observation.state": torch.zeros(10),  # relative proprioception: no pose in it
                "observation.eef_pose": torch.from_numpy(pose),
                "action": torch.from_numpy(absolute),
                "action_is_pad": torch.zeros(HORIZON, dtype=torch.bool),
            }

    dataset = DiTDataset(
        FakeLeRobotDataset(), ["img"], "observation.state", "action", 8, HORIZON, 1.0, True, "observation.eef_pose"
    )
    np.testing.assert_allclose(dataset[0][2].numpy(), relative.numpy(), atol=1e-5)

    policy = DiTPolicy(["img"], 10, relative.shape[1], HORIZON, hidden_dim=32, n_layers=2, n_heads=2)
    checkpoint_path = tmp_path / "policy.ckpt"
    save_checkpoint(
        checkpoint_path,
        policy,
        Normalizer(torch.zeros(10), torch.ones(10)),
        Normalizer(torch.zeros(relative.shape[1]), torch.ones(relative.shape[1])),
        8,
        extra={"relative_actions": True, "reference_key": "observation.eef_pose"},
    )
    with pytest.raises(ValueError, match="reference_key"):
        DiTAgent(checkpoint_path, camera_key_mapping={"img": "img"}, state_key="state")
    agent = DiTAgent(checkpoint_path, camera_key_mapping={"img": "img"}, state_key="state", reference_key="eef_pose")
    monkeypatch.setattr(agent.policy, "sample", lambda *args, **kwargs: relative.unsqueeze(0))
    observation = {"img": np.zeros((16, 16, 3), dtype=np.uint8), "state": np.zeros(10, np.float32), "eef_pose": pose}
    np.testing.assert_allclose(agent._predict_chunk(observation), absolute, atol=1e-5)


def _token_policy(camera_keys=("wrist", "audio"), **kwargs):
    from robot_imitation_glue.baseline.dit_policy import make_dit_policy

    return make_dit_policy(
        architecture="tokens", camera_keys=list(camera_keys), proprio_dim=PROPRIO_DIM, action_dim=ACTION_DIM,
        prediction_horizon=HORIZON, hidden_dim=32, n_layers=2, n_heads=2, ff_dim=64, dropout=0.0, **kwargs,
    )  # fmt: skip


def _token_batch(batch_size=2):
    # a 16:9 camera and a spectrogram-shaped input: images of different sizes, each at its own resolution
    images = {"wrist": torch.rand(batch_size, 3, 90, 160), "audio": torch.rand(batch_size, 3, 149, 64)}
    return images, torch.randn(batch_size, PROPRIO_DIM), torch.randn(batch_size, HORIZON, ACTION_DIM)


def test_token_policy_encodes_spatial_tokens_and_samples():
    policy = _token_policy()
    images, proprio, actions = _token_batch()
    tokens = policy.encoders[0](images["wrist"])
    assert tokens.shape == (2, 3 * 5, 512)  # ceil(90/32) x ceil(160/32) spatial tokens of the resnet
    encoded = policy.encode_observation(images, proprio)
    assert len(encoded) == 2 and encoded[0].shape == (2, 32)  # one conditioning vector per encoder layer
    velocity = policy(actions, torch.rand(2), images, proprio)
    assert velocity.shape == actions.shape
    loss = policy.compute_loss(images, proprio, actions)
    loss.backward()
    assert torch.isfinite(loss) and policy.encoders[0].trunk[0].weight.grad is not None
    assert policy.sample(images, proprio, n_steps=2).shape == (2, HORIZON, ACTION_DIM)


def test_token_policy_starts_as_zero_velocity_and_uses_groupnorm():
    policy = _token_policy().eval()
    images, proprio, actions = _token_batch()
    # adaLN-Zero: the final layer is zero-initialised, so the untrained network predicts zero velocity
    assert torch.allclose(policy(actions, torch.rand(2), images, proprio), torch.zeros_like(actions))
    norms = [m for m in policy.encoders[0].modules() if isinstance(m, torch.nn.GroupNorm)]
    assert norms and not any(isinstance(m, torch.nn.BatchNorm2d) for m in policy.encoders[0].modules())


def test_token_checkpoint_round_trip_and_old_pooled_checkpoints(tmp_path):
    from robot_imitation_glue.baseline.dit_policy import DiTTokenPolicy, make_dit_policy

    policy = _token_policy()
    save_checkpoint(
        tmp_path / "tokens.ckpt", policy, Normalizer(torch.zeros(PROPRIO_DIM), torch.ones(PROPRIO_DIM)),
        Normalizer(torch.zeros(ACTION_DIM), torch.ones(ACTION_DIM)), 0, 0.9,
    )  # fmt: skip
    loaded, _, _, image_size, crop_ratio = load_checkpoint(tmp_path / "tokens.ckpt", policy_class=make_dit_policy)
    assert isinstance(loaded, DiTTokenPolicy) and image_size == 0 and crop_ratio == 0.9
    for a, b in zip(policy.state_dict().values(), loaded.state_dict().values()):
        assert torch.equal(a, b)
    # a checkpoint saved before the architecture key existed is the pooled DiT
    old = make_policy()
    old.config.pop("architecture")
    save_checkpoint(tmp_path / "old.ckpt", old, Normalizer(torch.zeros(PROPRIO_DIM), torch.ones(PROPRIO_DIM)),
                    Normalizer(torch.zeros(ACTION_DIM), torch.ones(ACTION_DIM)), IMAGE_SIZE)  # fmt: skip
    assert isinstance(load_checkpoint(tmp_path / "old.ckpt", policy_class=make_dit_policy)[0], DiTPolicy)


def test_native_resolution_keeps_the_aspect_ratio():
    from robot_imitation_glue.baseline.agent import preprocess_image

    image = np.random.randint(0, 255, (180, 320, 3), dtype=np.uint8)
    assert preprocess_image(image, 0, crop_ratio=0.9).shape == (1, 3, 162, 288)
    assert preprocess_image(image, 64).shape == (1, 3, 64, 64)


def _tiny_backbones():
    pytest.importorskip("transformers")
    from transformers import ASTConfig, DINOv3ViTConfig

    dino = DINOv3ViTConfig(hidden_size=32, num_hidden_layers=1, num_attention_heads=2, intermediate_size=64,
                           patch_size=16, num_register_tokens=2).to_dict()  # fmt: skip
    ast = ASTConfig(hidden_size=32, num_hidden_layers=1, num_attention_heads=2, intermediate_size=64, max_length=60,
                    num_mel_bins=128).to_dict()  # fmt: skip
    return dino, ast


def _modern_policy(**kwargs):
    from robot_imitation_glue.baseline.dit_policy import make_dit_policy

    dino, ast = _tiny_backbones()
    return make_dit_policy(
        architecture="tokens", camera_keys=["wrist", "audio"], proprio_dim=PROPRIO_DIM, action_dim=ACTION_DIM,
        prediction_horizon=HORIZON, hidden_dim=32, n_layers=2, n_heads=2, ff_dim=64, dropout=0.0,
        vision_encoder="dinov3", audio_encoder="ast", audio_keys=["audio"], audio_time_dim=60, audio_norm_mean=0.6,
        audio_norm_std=0.06, vision_backbone_config=dino, audio_backbone_config=ast, time_sampling="logit_normal",
        **kwargs,
    )  # fmt: skip


def test_dinov3_and_ast_encoders_give_tokens_and_reload_without_the_hub(tmp_path):
    from robot_imitation_glue.baseline.dit_policy import ASTEncoder, DinoV3Encoder, make_dit_policy

    policy = _modern_policy()
    assert isinstance(policy.encoders[0], DinoV3Encoder) and isinstance(policy.encoders[1], ASTEncoder)
    wrist = torch.rand(2, 3, 162, 288)
    # CLS + 2 registers + (162 // 16) x (288 // 16) patches, at the backbone's width
    assert policy.encoders[0](wrist).shape == (2, 1 + 2 + 10 * 18, 32)
    images = {"wrist": wrist, "audio": torch.rand(2, 3, 60, 128)}  # the raw spectrogram: all 128 mel bins
    assert policy.encoders[1](images["audio"]).shape == (2, 1, 32)
    proprio, actions = torch.randn(2, PROPRIO_DIM), torch.randn(2, HORIZON, ACTION_DIM)
    loss = policy.compute_loss(images, proprio, actions)
    loss.backward()
    assert torch.isfinite(loss)
    # the checkpoint carries the backbone configs: rebuilt with the same weights, no download
    save_checkpoint(tmp_path / "p.ckpt", policy, Normalizer(torch.zeros(PROPRIO_DIM), torch.ones(PROPRIO_DIM)),
                    Normalizer(torch.zeros(ACTION_DIM), torch.ones(ACTION_DIM)), 0, 0.9)  # fmt: skip
    loaded = load_checkpoint(tmp_path / "p.ckpt", policy_class=make_dit_policy)[0]
    assert loaded.config["vision_encoder"] == "dinov3" and loaded.config["time_sampling"] == "logit_normal"
    policy.eval()
    torch.manual_seed(0)
    expected = policy.sample(images, proprio, n_steps=2)
    torch.manual_seed(0)
    torch.testing.assert_close(loaded.sample(images, proprio, n_steps=2), expected)


def test_flow_time_sampling():
    from robot_imitation_glue.baseline.dit_policy import sample_flow_time

    uniform, logit_normal = sample_flow_time(20000, "uniform", "cpu"), sample_flow_time(20000, "logit_normal", "cpu")
    assert 0 < uniform.min() and uniform.max() < 1 and 0 < logit_normal.min() and logit_normal.max() < 1
    # logit-normal concentrates on the middle times
    assert ((logit_normal - 0.5).abs() < 0.25).float().mean() > ((uniform - 0.5).abs() < 0.25).float().mean() + 0.1
    with pytest.raises(ValueError):
        sample_flow_time(2, "beta", "cpu")


def test_ema_follows_the_weights_with_a_warmup():
    from robot_imitation_glue.baseline.train_dit import EMA

    model = torch.nn.Linear(2, 1)
    ema = EMA(model, max_decay=0.9)
    with torch.no_grad():
        model.weight.fill_(1.0)
    ema.update(model)  # step 1: decay 1 - 2^-0.75 = 0.405
    assert not ema.model.weight.requires_grad
    first = ema.model.weight.clone()
    assert torch.all(first != 1.0)
    for _ in range(200):
        ema.update(model)
    torch.testing.assert_close(ema.model.weight, torch.ones_like(first), atol=1e-6, rtol=0)  # converged to the weights


def test_agent_passes_the_spectrogram_raw_to_ast(tmp_path):
    policy = _modern_policy()
    save_checkpoint(tmp_path / "p.ckpt", policy, Normalizer(torch.zeros(PROPRIO_DIM), torch.ones(PROPRIO_DIM)),
                    Normalizer(torch.zeros(ACTION_DIM), torch.ones(ACTION_DIM)), 0, 0.9)  # fmt: skip
    agent = DiTAgent(tmp_path / "p.ckpt", camera_key_mapping={"wrist": "wrist", "audio": "audio"}, state_key="state")
    assert agent._preprocess("audio", np.random.rand(60, 128, 3).astype(np.float32)).shape == (1, 3, 60, 128)
    assert agent._preprocess("wrist", np.zeros((180, 320, 3), np.uint8)).shape == (1, 3, 162, 288)
    observation = {"wrist": np.zeros((180, 320, 3), np.uint8), "audio": np.random.rand(60, 128, 3).astype(np.float32),
                   "state": np.zeros(PROPRIO_DIM, np.float32)}  # fmt: skip
    assert agent.get_action(observation).shape == (ACTION_DIM,)


def test_new_encoders_refuse_random_weights_and_bad_widths():
    from robot_imitation_glue.baseline.dit_policy import ASTEncoder, DinoV3Encoder

    with pytest.raises(ValueError, match="DINOv3"):
        DinoV3Encoder(None, pretrained=False)
    with pytest.raises(ValueError, match="AST"):
        ASTEncoder(None, False, 298, 0.0, 1.0)
    with pytest.raises(ValueError, match="multiple"):
        from robot_imitation_glue.baseline.dit_policy import make_dit_policy

        make_dit_policy(architecture="tokens", camera_keys=["wrist"], proprio_dim=3, action_dim=3, hidden_dim=32,
                        n_layers=1, n_heads=2, ff_dim=40)  # fmt: skip


def test_image_transforms_augment_the_cameras_not_the_spectrogram():
    pytest.importorskip("lerobot")
    from robot_imitation_glue.baseline.train_dit import DiTDataset, make_image_transforms

    camera, spectrogram = torch.rand(3, 16, 16), torch.rand(3, 16, 16)

    class FakeLeRobotDataset:
        features = {"cam": None, "audio": None, "observation.state": None, "action": None}

        def __getitem__(self, idx):
            return {
                "cam": camera.clone(),
                "audio": spectrogram.clone(),
                "observation.state": torch.zeros(4),
                "action": torch.zeros(HORIZON, 3),
                "action_is_pad": torch.zeros(HORIZON, dtype=torch.bool),
            }

    def images(transforms):
        dataset = DiTDataset(FakeLeRobotDataset(), ["cam", "audio"], "observation.state", "action", 0, HORIZON,
                             image_transforms=transforms, transform_keys=("cam",))  # fmt: skip
        return dataset[0][0]

    torch.manual_seed(0)
    plain = images(None)
    augmented = [images(make_image_transforms()) for _ in range(5)]
    torch.testing.assert_close(plain["cam"], camera)
    assert all(a["cam"].shape == camera.shape for a in augmented)
    assert all(0.0 <= a["cam"].min() and a["cam"].max() <= 1.0 for a in augmented)
    assert any(not torch.allclose(a["cam"], camera) for a in augmented)  # colours change
    assert all(torch.equal(a["audio"], spectrogram) for a in augmented)  # the spectrogram never


@pytest.mark.parametrize("pool_layers", ["all", "last"])
def test_attention_pooling_trains_and_samples(pool_layers):
    policy = _token_policy(pooling="attention", pool_queries=4, pool_layers=pool_layers)
    assert len(policy.pools) == (2 if pool_layers == "all" else 1)
    images, proprio, actions = _token_batch()
    encoded = policy.encode_observation(images, proprio)
    assert len(encoded) == 2 and all(e.shape == (2, 32) for e in encoded)
    assert policy(actions, torch.rand(2), images, proprio).shape == actions.shape
    loss = policy.compute_loss(images, proprio, actions)
    loss.backward()
    assert torch.isfinite(loss)
    assert policy.sample(images, proprio, n_steps=2).shape == (2, HORIZON, ACTION_DIM)
    # "last": the first layer keeps the plain token mean
    if pool_layers == "last":
        assert policy.pooled_layers == [1]


def test_mean_pooling_stays_the_default_for_old_configs():
    policy = _token_policy()
    config = {k: v for k, v in policy.config.items() if k not in ("pooling", "pool_queries", "pool_layers")}
    from robot_imitation_glue.baseline.dit_policy import make_dit_policy

    rebuilt = make_dit_policy(**config)
    assert rebuilt.pooled_layers == [] and len(rebuilt.pools) == 0
    rebuilt.load_state_dict(policy.state_dict(), strict=True)
    images, proprio, _ = _token_batch()
    policy.eval(), rebuilt.eval()
    for a, b in zip(policy.encode_observation(images, proprio), rebuilt.encode_observation(images, proprio)):
        torch.testing.assert_close(a, b)


def test_attention_pooling_checkpoint_round_trip(tmp_path):
    from robot_imitation_glue.baseline.dit_policy import make_dit_policy

    policy = _token_policy(pooling="attention", pool_queries=4).eval()
    save_checkpoint(
        tmp_path / "apool.ckpt", policy, Normalizer(torch.zeros(PROPRIO_DIM), torch.ones(PROPRIO_DIM)),
        Normalizer(torch.zeros(ACTION_DIM), torch.ones(ACTION_DIM)), 0, 0.9,
    )  # fmt: skip
    loaded = load_checkpoint(tmp_path / "apool.ckpt", policy_class=make_dit_policy)[0]
    assert loaded.config["pooling"] == "attention" and len(loaded.pools) == 2
    images, proprio, _ = _token_batch()
    torch.manual_seed(0)
    a = policy.sample(images, proprio, n_steps=2)
    torch.manual_seed(0)
    torch.testing.assert_close(a, loaded.sample(images, proprio, n_steps=2))


def test_attention_pooling_starts_near_uniform_and_reports_its_maps():
    policy = _token_policy(pooling="attention", pool_queries=4).eval()
    images, proprio, _ = _token_batch()
    maps, layout = policy.attention_maps(images, proprio)
    # wrist 3x5 resnet tokens, audio ceil(149/32) x ceil(64/32) = 5x2, then the proprio token
    assert layout == [("wrist", 0, 15), ("audio", 15, 25), ("proprio", 25, 26)]
    assert len(maps) == 2 and maps[0].shape == (2, 2, 4, 26)  # (B, heads, queries, tokens)
    torch.testing.assert_close(maps[0].sum(-1), torch.ones(2, 2, 4))
    assert (maps[0] * 26 - 1).abs().max() < 0.2  # ~uniform at init: every weight within 20 % of 1/N


def test_attention_pooling_needs_the_token_dit():
    from robot_imitation_glue.baseline.dit_policy import make_dit_policy

    with pytest.raises(ValueError, match="pooling"):
        _token_policy(pooling="max")
    with pytest.raises(TypeError):
        make_dit_policy(architecture="pooled", camera_keys=["wrist"], proprio_dim=3, action_dim=3, pooling="attention")
