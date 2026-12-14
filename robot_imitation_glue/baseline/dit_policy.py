"""Diffusion Transformer (DiT) policies with flow matching, next to the behavior-cloning baseline.

Two architectures (`make_dit_policy(architecture=...)`, train_dit --architecture):

- "pooled" (`DiTPolicy`, small): a separate resnet18 per camera, each globally average-pooled to ONE feature vector;
  all features + proprioception + flow time are fused into a single vector that conditions every block of a
  decoder-only transformer through adaLN-Zero (see `AdaLNBlock`).
- "tokens" (`DiTTokenPolicy`, closer to DiT-Block Policy, "The Ingredients for Robotic Diffusion Transformers",
  Dasari et al., https://dit-policy.github.io, github.com/sudeepdasari/dit-policy): a separate GroupNorm resnet18 per
  camera WITHOUT pooling, so every image gives a grid of spatial tokens (stride 32), plus a proprioception token;
  a transformer encoder over these tokens; decoder block i is conditioned (adaLN-Zero) on the mean of encoder layer
  i's output plus the flow time. Their sizes: hidden 512, 6 + 6 blocks, 8 heads, feed-forward 2048, dropout 0.1.

Instead of DDPM (as DiT-Block Policy) both train with flow matching (as in https://github.com/Robot-Learning-Collective/pusht-slim):
the network predicts the constant velocity `action - noise` of the straight path between the noise and the
action chunk, and inference is a handful of Euler steps. This removes the noise schedule and the separate
scheduler object, and gives usable samples in ~10 network evaluations.

Unlike the BC baseline, the policy predicts a *chunk* of `prediction_horizon` future actions at once.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn

from robot_imitation_glue.baseline.policy import ImageEncoder


class TimestepEncoder(nn.Module):
    """Maps the scalar flow time t in [0,1] to an embedding: sinusoidal features followed by an MLP."""

    def __init__(self, hidden_dim: int):
        super().__init__()
        assert hidden_dim % 2 == 0, "the sinusoidal embedding needs an even dimension"
        half = hidden_dim // 2
        self.register_buffer("freqs", torch.exp(-math.log(10000.0) * torch.arange(half).float() / half))
        self.mlp = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, hidden_dim))

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        # the frequencies are the usual diffusion ones, which assume timesteps in [0, 1000]; our flow time lives
        # in [0,1] so we rescale it, otherwise all but the highest frequency channels are constant.
        x = (1000.0 * t)[:, None] * self.freqs[None, :]
        return self.mlp(torch.cat([torch.sin(x), torch.cos(x)], dim=-1))


class AdaLNBlock(nn.Module):
    """Transformer block with adaLN-Zero conditioning (Peebles & Xie, DiT).

    The conditioning vector is projected to 6 modulation parameters: a (shift, scale) pair for the layer norm of
    each sublayer and a gate that scales the output of each residual branch. The projection is zero-initialized,
    which is the "Zero" of adaLN-Zero: at initialization scale=shift=gate=0, so every block is exactly the
    identity and the network starts as a well-behaved shallow model that grows depth as the gates open. This is
    the stability ingredient of the DiT-Policy paper.
    """

    def __init__(self, hidden_dim: int, n_heads: int, mlp_ratio: int = 4, dropout: float = 0.0):
        super().__init__()
        # affine parameters are disabled, the (shift, scale) below take their role
        self.norm1 = nn.LayerNorm(hidden_dim, elementwise_affine=False, eps=1e-6)
        self.attention = nn.MultiheadAttention(hidden_dim, n_heads, dropout=dropout, batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(hidden_dim, elementwise_affine=False, eps=1e-6)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, mlp_ratio * hidden_dim),
            nn.GELU(approximate="tanh"),
            nn.Linear(mlp_ratio * hidden_dim, hidden_dim),
        )
        self.adaln_modulation = nn.Sequential(nn.SiLU(), nn.Linear(hidden_dim, 6 * hidden_dim))
        nn.init.zeros_(self.adaln_modulation[1].weight)
        nn.init.zeros_(self.adaln_modulation[1].bias)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        """x: (B, T, hidden_dim) action tokens, cond: (B, hidden_dim) conditioning vector."""
        # (B, 1, hidden_dim) each, so they broadcast over the action tokens
        shift1, scale1, gate1, shift2, scale2, gate2 = self.adaln_modulation(cond).unsqueeze(1).chunk(6, dim=-1)

        h = self.norm1(x) * (1 + scale1) + shift1
        h, _ = self.attention(h, h, h, need_weights=False)
        x = x + gate1 * self.dropout(h)

        h = self.norm2(x) * (1 + scale2) + shift2
        return x + gate2 * self.dropout(self.mlp(h))


class FinalLayer(nn.Module):
    """adaLN-Zero output head: modulated layer norm + a zero-initialized linear to the action dimension."""

    def __init__(self, hidden_dim: int, action_dim: int):
        super().__init__()
        self.norm = nn.LayerNorm(hidden_dim, elementwise_affine=False, eps=1e-6)
        self.adaln_modulation = nn.Sequential(nn.SiLU(), nn.Linear(hidden_dim, 2 * hidden_dim))
        self.linear = nn.Linear(hidden_dim, action_dim)
        for layer in (self.adaln_modulation[1], self.linear):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        shift, scale = self.adaln_modulation(cond).unsqueeze(1).chunk(2, dim=-1)
        return self.linear(self.norm(x) * (1 + scale) + shift)


TIME_SAMPLINGS = ("uniform", "logit_normal")


def sample_flow_time(batch_size: int, time_sampling: str, device) -> torch.Tensor:
    """Flow times in (0, 1) for training: "uniform", or "logit_normal" = sigmoid(N(0, 1)) (Esser et al. 2024,
    "Scaling Rectified Flow Transformers", SD3: more weight on the intermediate times, where the velocity is hardest
    to predict; pi0 samples a similar beta distribution)."""
    if time_sampling == "uniform":
        return torch.rand(batch_size, device=device)
    if time_sampling == "logit_normal":
        return torch.sigmoid(torch.randn(batch_size, device=device))
    raise ValueError(f"time_sampling must be one of {TIME_SAMPLINGS}, got {time_sampling!r}")


class FlowMatchingPolicy(nn.Module):
    """The flow-matching loss and sampler, shared by the DiT architectures. Subclasses implement
    `encode_observation(images, proprio)` (whatever does not depend on the flow time, computed once per sample)
    and `predict_velocity(noisy_actions, t, encoded)`, and set `prediction_horizon` and `action_dim`."""

    def forward(
        self, noisy_actions: torch.Tensor, t: torch.Tensor, images: dict[str, torch.Tensor], proprio: torch.Tensor
    ) -> torch.Tensor:
        """noisy_actions: (B, horizon, action_dim), t: (B,), images: dict of (B,3,H,W) tensors in [0,1],
        proprio: (B, proprio_dim) normalized. Returns the predicted velocity, shaped like `noisy_actions`."""
        return self.predict_velocity(noisy_actions, t, self.encode_observation(images, proprio))

    def compute_loss(
        self,
        images: dict[str, torch.Tensor],
        proprio: torch.Tensor,
        actions: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Flow matching loss on normalized action chunks.

        We sample a flow time t (U(0,1), or logit-normal: `time_sampling`) and a Gaussian noise chunk, interpolate linearly between them
        (`x_t = (1-t) * noise + t * actions`) and regress the velocity of that straight path, which is the
        constant `actions - noise`.

        `mask` is a (B, horizon) float tensor that is 0 for timesteps beyond the end of the episode. The loss is
        the *mean* over the valid entries, so it stays on the same scale as an unmasked mean.
        """
        t = sample_flow_time(actions.shape[0], getattr(self, "time_sampling", "uniform"), actions.device)
        noise = torch.randn_like(actions)
        x_t = (1 - t[:, None, None]) * noise + t[:, None, None] * actions
        velocity = self.forward(x_t, t, images, proprio)

        error = nn.functional.mse_loss(velocity, actions - noise, reduction="none")
        if mask is None:
            return error.mean()
        mask = mask[..., None]
        return (error * mask).sum() / (mask.expand_as(error).sum().clamp(min=1.0))

    @torch.no_grad()
    def sample(self, images: dict[str, torch.Tensor], proprio: torch.Tensor, n_steps: int = 10) -> torch.Tensor:
        """Integrate the flow from noise to an action chunk with `n_steps` Euler steps of size 1/n_steps.

        Returns a (B, prediction_horizon, action_dim) tensor of normalized actions.
        """
        batch_size = proprio.shape[0]
        encoded = self.encode_observation(images, proprio)
        x = torch.randn(batch_size, self.prediction_horizon, self.action_dim, device=proprio.device)
        dt = 1.0 / n_steps
        for step in range(n_steps):
            t = torch.full((batch_size,), step * dt, device=proprio.device)
            x = x + dt * self.predict_velocity(x, t, encoded)
        return x


class DiTPolicy(FlowMatchingPolicy):
    """The "pooled" DiT: predicts a chunk of `prediction_horizon` normalized actions with a flow-matching diffusion
    transformer conditioned on one fused observation vector.

    The network is the velocity field of the flow: it maps (noisy action chunk, flow time, observation) to the
    velocity that transports the noise to the action chunk.
    """

    def __init__(
        self,
        camera_keys: list[str],
        proprio_dim: int,
        action_dim: int,
        prediction_horizon: int = 16,
        hidden_dim: int = 256,
        n_layers: int = 4,
        n_heads: int = 4,
        pretrained_backbone: bool = False,
        architecture: str = "pooled",
        time_sampling: str = "uniform",
    ):
        super().__init__()
        assert architecture == "pooled", architecture
        self.time_sampling = time_sampling
        assert len(camera_keys) > 0, "the policy needs at least one camera"
        # keep the config around so that a checkpoint can be loaded without knowing the hyperparameters
        self.config = {
            "architecture": "pooled",
            "time_sampling": time_sampling,
            "camera_keys": list(camera_keys),
            "proprio_dim": proprio_dim,
            "action_dim": action_dim,
            "prediction_horizon": prediction_horizon,
            "hidden_dim": hidden_dim,
            "n_layers": n_layers,
            "n_heads": n_heads,
        }
        self.camera_keys = list(camera_keys)
        self.action_dim = action_dim
        self.prediction_horizon = prediction_horizon

        # one resnet18 per camera, as in the DiT-Policy paper. A ModuleList instead of a ModuleDict, because the
        # lerobot camera keys contain dots.
        self.encoders = nn.ModuleList([ImageEncoder(hidden_dim, pretrained_backbone) for _ in self.camera_keys])
        self.state_encoder = nn.Sequential(
            nn.Linear(proprio_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, hidden_dim)
        )
        self.timestep_encoder = TimestepEncoder(hidden_dim)
        # all cameras + proprioception + flow time are fused into the single adaLN conditioning vector
        self.cond_proj = nn.Sequential(
            nn.Linear((len(self.camera_keys) + 2) * hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

        self.action_proj = nn.Linear(action_dim, hidden_dim)
        self.action_pos_emb = nn.Parameter(torch.zeros(1, prediction_horizon, hidden_dim))
        nn.init.normal_(self.action_pos_emb, std=0.02)
        self.blocks = nn.ModuleList([AdaLNBlock(hidden_dim, n_heads) for _ in range(n_layers)])
        self.final_layer = FinalLayer(hidden_dim, action_dim)

    def encode_observation(self, images: dict[str, torch.Tensor], proprio: torch.Tensor) -> torch.Tensor:
        """The camera and proprioception features. They do not depend on the flow time, so the sampler encodes
        the observation once and reuses it for every Euler step (the resnets dominate the inference cost)."""
        features = [encoder(images[key]) for key, encoder in zip(self.camera_keys, self.encoders)]
        features.append(self.state_encoder(proprio))
        return torch.cat(features, dim=-1)

    def predict_velocity(self, noisy_actions: torch.Tensor, t: torch.Tensor, obs_features: torch.Tensor):
        """noisy_actions: (B, horizon, action_dim), t: (B,), obs_features from `encode_observation`."""
        cond = self.cond_proj(torch.cat([obs_features, self.timestep_encoder(t)], dim=-1))
        x = self.action_proj(noisy_actions) + self.action_pos_emb
        for block in self.blocks:
            x = block(x, cond)
        return self.final_layer(x, cond)


def _groupnorm_resnet18(pretrained: bool) -> nn.Module:
    """resnet18 with GroupNorm (16 groups), as DiT-Block Policy's `resnet_gn_nopool`: ImageNet conv weights and the
    BatchNorm affine parameters as GroupNorm affine parameters (the running statistics are dropped)."""
    from torchvision.models import ResNet18_Weights, resnet18

    model = resnet18(norm_layer=lambda channels: nn.GroupNorm(16, channels))
    if pretrained:
        state = ResNet18_Weights.IMAGENET1K_V1.get_state_dict(progress=True)
        drop = ("running_mean", "running_var", "num_batches_tracked")
        model.load_state_dict({k: v for k, v in state.items() if not k.endswith(drop)}, strict=False)
    return model


class SpatialImageEncoder(nn.Module):
    """(B,3,H,W) image in [0,1] -> (B, ceil(H/32) * ceil(W/32), 512) spatial tokens: a resnet18 without its average
    pool and classifier. Also used for a spectrogram image if no audio encoder is chosen."""

    TOKEN_DIM = 512

    def __init__(self, pretrained_backbone: bool = False):
        super().__init__()
        from robot_imitation_glue.baseline.policy import IMAGENET_MEAN, IMAGENET_STD

        backbone = _groupnorm_resnet18(pretrained_backbone)
        self.trunk = nn.Sequential(*list(backbone.children())[:-2])  # up to layer4
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        features = self.trunk((image - self.mean) / self.std)  # (B, 512, h, w)
        return features.flatten(2).transpose(1, 2)


DINOV3_BACKBONE = "facebook/dinov3-vits16-pretrain-lvd1689m"  # gated: accept the DINOv3 License on Hugging Face
AST_BACKBONE = "MIT/ast-finetuned-audioset-10-10-0.4593"  # the AudioSet AST of the diffusion_audio policy


class DinoV3Encoder(nn.Module):
    """(B,3,H,W) image in [0,1] -> (B, 1 + registers + (H//16)*(W//16), hidden) tokens of a DINOv3 ViT (Simeoni et
    al. 2025): the CLS token, its register tokens and one token per 16x16 patch. Any H, W (rotary position
    embeddings); ImageNet normalization, as the LVD-1689M models. `backbone_config` (the transformers config as a
    dict) rebuilds the architecture without the hub; None fetches it (with the pretrained weights)."""

    TOKEN_DIM = None  # the backbone's hidden size, set per instance

    def __init__(self, backbone_config: dict | None = None, pretrained: bool = False, name: str = DINOV3_BACKBONE):
        super().__init__()
        from transformers import DINOv3ViTConfig, DINOv3ViTModel

        from robot_imitation_glue.baseline.policy import IMAGENET_MEAN, IMAGENET_STD

        if pretrained:
            # fp32 parameters whatever dtype the hub weights are stored in (the optimizer and --bf16 autocast expect
            # fp32); no RoPE coordinate rescaling: DINOv3's pretraining augmentation would only be active in train
            # mode, a train / inference gap for a fine-tuned policy
            self.model = DINOv3ViTModel.from_pretrained(name, dtype=torch.float32, pos_embed_rescale=None)
        else:
            if backbone_config is None:
                raise ValueError(
                    "a DINOv3 encoder is built from a checkpoint's stored config or pretrained (--use-imagenet-pretrained)"
                )
            self.model = DINOv3ViTModel(DINOv3ViTConfig(**backbone_config))
        self.backbone_config = self.model.config.to_dict()
        self.TOKEN_DIM = self.model.config.hidden_size
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        return self.model(pixel_values=(image - self.mean) / self.std).last_hidden_state


class ASTEncoder(nn.Module):
    """(B, C, time, mel) spectrogram (channel 0 used, e.g. the stored 3-channel [0,1] image) -> (B, 1, 768): the
    pooled output of an Audio Spectrogram Transformer, as the diffusion_audio policy's audio encoder (normalized
    (x - mean) / (2 std), AudioSet weights, position embeddings resized to `time_dim`)."""

    TOKEN_DIM = None

    def __init__(self, backbone_config: dict | None, pretrained: bool, time_dim: int | None, norm_mean: float,
                 norm_std: float, name: str = AST_BACKBONE):  # fmt: skip
        super().__init__()
        from transformers import ASTConfig, ASTModel, AutoConfig

        if backbone_config is None and not pretrained:
            raise ValueError(
                "an AST encoder is built from a checkpoint's stored config or pretrained (--use-imagenet-pretrained)"
            )
        if backbone_config is None:
            if time_dim is None:
                raise ValueError("the AST audio encoder needs the spectrogram's time dimension (audio_time_dim)")
            config = AutoConfig.from_pretrained(name)
            config.max_length = time_dim
            backbone_config = config.to_dict()
        config = ASTConfig(**backbone_config)
        if pretrained:
            from lerobot.policies.diffusion_audio.modeling_diffusion_audio import _load_pretrained_ast

            self.model = _load_pretrained_ast(ASTModel, name, config, "embeddings.position_embeddings")
        else:
            self.model = ASTModel(config)
        self.backbone_config = backbone_config
        self.TOKEN_DIM = config.hidden_size
        self.norm_mean, self.norm_std = float(norm_mean), float(norm_std)

    def forward(self, spectrogram: torch.Tensor) -> torch.Tensor:
        x = spectrogram[:, 0] if spectrogram.ndim == 4 else spectrogram
        x = (x - self.norm_mean) / (2.0 * self.norm_std)
        return self.model(input_values=x).pooler_output[:, None]


def _sinusoidal_positions(n_tokens: int, dim: int, device) -> torch.Tensor:
    """(1, n_tokens, dim) fixed sinusoidal encoding of the token index (as DiT-Block Policy's encoder)."""
    position = torch.arange(n_tokens, device=device, dtype=torch.float32)[:, None]
    freqs = torch.exp(torch.arange(0, dim, 2, device=device, dtype=torch.float32) * (-math.log(10000.0) / dim))
    encoding = torch.zeros(n_tokens, dim, device=device)
    encoding[:, 0::2] = torch.sin(position * freqs)
    encoding[:, 1::2] = torch.cos(position * freqs)
    return encoding[None]


class AttentionPool(nn.Module):
    """(B, N, d) tokens -> (B, K, d): K learned queries cross-attend to the tokens (Set Transformer PMA / SigLIP MAP
    head). The queries start small, so the attention is ~uniform at init (about a mean of the value projections)
    and learns where to look."""

    def __init__(self, dim: int, n_queries: int = 8, n_heads: int = 8, dropout: float = 0.0):
        super().__init__()
        self.queries = nn.Parameter(torch.randn(1, n_queries, dim) * 0.02)
        self.norm = nn.LayerNorm(dim)
        self.attention = nn.MultiheadAttention(dim, n_heads, dropout=dropout, batch_first=True)

    def forward(self, x: torch.Tensor, return_weights: bool = False):
        queries = self.queries.expand(x.shape[0], -1, -1)
        tokens = self.norm(x)
        pooled, weights = self.attention(
            queries, tokens, tokens, need_weights=return_weights, average_attn_weights=False
        )
        return (pooled, weights) if return_weights else pooled  # weights: (B, heads, K, N)


POOLINGS = ("mean", "attention")
POOL_LAYERS = ("all", "last")


class DiTTokenPolicy(FlowMatchingPolicy):
    """The "tokens" DiT, closer to DiT-Block Policy (see the module docstring), trained with flow matching.

    Observation tokens: every camera's spatial resnet tokens (+ a learned per-camera embedding) and one
    proprioception token, with a sinusoidal position encoding; a transformer encoder (post-norm, as theirs) over
    them. Decoder: `n_layers` adaLN-Zero blocks over the action tokens; block i is conditioned on
    mean(encoder layer i output) + time embedding, the output layer on the last encoder layer. The encoder does not
    depend on the flow time, so the sampler runs it once per chunk.

    `pooling="attention"` replaces that mean by an `AttentionPool` (`pool_queries` learned queries, flattened and
    projected back to hidden_dim) on every encoder layer (`pool_layers="all"`) or only on the last one ("last": the
    decoder's last block and the output layer; the other layers keep the mean). A plain mean weighs every token
    equally, so the few tokens of the plug and the hole are diluted among ~185 DINOv3 tokens per camera."""

    def __init__(
        self,
        camera_keys: list[str],
        proprio_dim: int,
        action_dim: int,
        prediction_horizon: int = 16,
        hidden_dim: int = 512,
        n_layers: int = 6,
        n_heads: int = 8,
        ff_dim: int = 2048,
        dropout: float = 0.1,
        pretrained_backbone: bool = False,
        architecture: str = "tokens",
        time_sampling: str = "uniform",
        vision_encoder: str = "resnet",
        audio_encoder: str = "resnet",
        audio_keys: list[str] | None = None,
        audio_time_dim: int | None = None,
        audio_norm_mean: float = 0.0,
        audio_norm_std: float = 1.0,
        vision_backbone_config: dict | None = None,
        audio_backbone_config: dict | None = None,
        pooling: str = "mean",
        pool_queries: int = 8,
        pool_layers: str = "all",
    ):
        super().__init__()
        assert architecture == "tokens", architecture
        if pooling not in POOLINGS or pool_layers not in POOL_LAYERS:
            raise ValueError(
                f"pooling {'|'.join(POOLINGS)}, pool_layers {'|'.join(POOL_LAYERS)}: {pooling}, {pool_layers}"
            )
        if ff_dim % hidden_dim:
            raise ValueError(f"ff_dim ({ff_dim}) must be a multiple of hidden_dim ({hidden_dim})")
        if vision_encoder not in ("resnet", "dinov3") or audio_encoder not in ("resnet", "ast"):
            raise ValueError(
                f"vision_encoder resnet|dinov3, audio_encoder resnet|ast: {vision_encoder}, {audio_encoder}"
            )
        audio_keys = [key for key in (audio_keys or []) if key in camera_keys]
        self.time_sampling = time_sampling
        assert len(camera_keys) > 0, "the policy needs at least one camera"
        self.config = {
            "architecture": "tokens",
            "camera_keys": list(camera_keys),
            "proprio_dim": proprio_dim,
            "action_dim": action_dim,
            "prediction_horizon": prediction_horizon,
            "hidden_dim": hidden_dim,
            "n_layers": n_layers,
            "n_heads": n_heads,
            "ff_dim": ff_dim,
            "dropout": dropout,
            "time_sampling": time_sampling,
            "vision_encoder": vision_encoder,
            "audio_encoder": audio_encoder,
            "audio_keys": audio_keys,
            "audio_time_dim": audio_time_dim,
            "audio_norm_mean": audio_norm_mean,
            "audio_norm_std": audio_norm_std,
            "pooling": pooling,
            "pool_queries": pool_queries,
            "pool_layers": pool_layers,
        }
        self.camera_keys = list(camera_keys)
        self.action_dim = action_dim
        self.prediction_horizon = prediction_horizon

        # one encoder per input: the vision encoder for cameras, the audio encoder for `audio_keys` (spectrograms)
        encoders = []
        for key in self.camera_keys:
            if key in audio_keys and audio_encoder == "ast":
                encoder = ASTEncoder(audio_backbone_config, pretrained_backbone, audio_time_dim, audio_norm_mean,
                                     audio_norm_std)  # fmt: skip
                audio_backbone_config = encoder.backbone_config
            elif key not in audio_keys and vision_encoder == "dinov3":
                encoder = DinoV3Encoder(vision_backbone_config, pretrained_backbone)
                vision_backbone_config = encoder.backbone_config
            else:
                encoder = SpatialImageEncoder(pretrained_backbone)
            encoders.append(encoder)
        self.encoders = nn.ModuleList(encoders)
        # the backbone architectures, so a saved policy is rebuilt without the Hugging Face Hub
        self.config["vision_backbone_config"] = vision_backbone_config
        self.config["audio_backbone_config"] = audio_backbone_config
        self.image_proj = nn.ModuleList(
            [nn.Identity() if e.TOKEN_DIM == hidden_dim else nn.Linear(e.TOKEN_DIM, hidden_dim) for e in encoders]
        )
        self.camera_emb = nn.Parameter(torch.zeros(len(self.camera_keys), hidden_dim))
        nn.init.normal_(self.camera_emb, std=0.02)
        self.proprio_proj = nn.Sequential(
            nn.Linear(proprio_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, hidden_dim)
        )
        self.encoder_layers = nn.ModuleList(
            [
                nn.TransformerEncoderLayer(
                    hidden_dim, n_heads, ff_dim, dropout, activation="gelu", batch_first=True, norm_first=False
                )
                for _ in range(n_layers)
            ]
        )

        # the encoder layers whose output is attention-pooled (the others: the mean of their tokens)
        if pooling == "attention":
            self.pooled_layers = list(range(n_layers)) if pool_layers == "all" else [n_layers - 1]
        else:
            self.pooled_layers = []
        self.pools = nn.ModuleList(
            [AttentionPool(hidden_dim, pool_queries, n_heads, dropout) for _ in self.pooled_layers]
        )
        self.pool_proj = nn.ModuleList([nn.Linear(pool_queries * hidden_dim, hidden_dim) for _ in self.pooled_layers])

        self.timestep_encoder = TimestepEncoder(hidden_dim)
        self.action_proj = nn.Sequential(
            nn.Linear(action_dim, action_dim), nn.GELU(approximate="tanh"), nn.Linear(action_dim, hidden_dim)
        )
        self.action_pos_emb = nn.Parameter(torch.zeros(1, prediction_horizon, hidden_dim))
        nn.init.normal_(self.action_pos_emb, std=0.02)
        self.blocks = nn.ModuleList(
            [AdaLNBlock(hidden_dim, n_heads, mlp_ratio=ff_dim // hidden_dim, dropout=dropout) for _ in range(n_layers)]
        )
        self.final_layer = FinalLayer(hidden_dim, action_dim)

    def _encoder_inputs(self, images: dict[str, torch.Tensor], proprio: torch.Tensor):
        """(the encoder's input tokens (B, N, hidden_dim), [(input key, first token, end token)], proprio last)."""
        tokens = [
            self.image_proj[i](encoder(images[key])) + self.camera_emb[i]
            for i, (key, encoder) in enumerate(zip(self.camera_keys, self.encoders))
        ]
        tokens.append(self.proprio_proj(proprio)[:, None])
        layout, start = [], 0
        for key, t in zip(self.camera_keys + ["proprio"], tokens):
            layout.append((key, start, start + t.shape[1]))
            start += t.shape[1]
        x = torch.cat(tokens, dim=1)
        return x + _sinusoidal_positions(x.shape[1], x.shape[2], x.device), layout

    def _pool(self, layer_index: int, x: torch.Tensor, return_weights: bool = False):
        if layer_index not in self.pooled_layers:
            return (x.mean(dim=1), None) if return_weights else x.mean(dim=1)
        i = self.pooled_layers.index(layer_index)
        pooled, weights = self.pools[i](x, return_weights=True) if return_weights else (self.pools[i](x), None)
        pooled = self.pool_proj[i](pooled.flatten(1))
        return (pooled, weights) if return_weights else pooled

    def encode_observation(self, images: dict[str, torch.Tensor], proprio: torch.Tensor) -> list[torch.Tensor]:
        """Every encoder layer's output tokens pooled (mean, or attention pooling): (B, hidden_dim) per layer."""
        x, _ = self._encoder_inputs(images, proprio)
        pooled = []
        for i, layer in enumerate(self.encoder_layers):
            x = layer(x)
            pooled.append(self._pool(i, x))
        return pooled

    @torch.no_grad()
    def attention_maps(self, images: dict[str, torch.Tensor], proprio: torch.Tensor):
        """(attention weights (B, heads, K, N) of every attention-pooled encoder layer (in `pooled_layers` order),
        token layout [(input key, first token, end token)]). Per camera: DINOv3 gives CLS + 4 registers, then its
        (H/16)x(W/16) patch grid row-major; the GroupNorm resnet a ceil(H/32)xceil(W/32) grid; the proprio token is
        last."""
        x, layout = self._encoder_inputs(images, proprio)
        maps = []
        for i, layer in enumerate(self.encoder_layers):
            x = layer(x)
            if i in self.pooled_layers:
                maps.append(self._pool(i, x, return_weights=True)[1])
        return maps, layout

    def predict_velocity(self, noisy_actions: torch.Tensor, t: torch.Tensor, encoded: list[torch.Tensor]):
        time = self.timestep_encoder(t)
        x = self.action_proj(noisy_actions) + self.action_pos_emb
        for block, layer_mean in zip(self.blocks, encoded):
            x = block(x, layer_mean + time)
        return self.final_layer(x, encoded[-1] + time)


ARCHITECTURES = {"pooled": DiTPolicy, "tokens": DiTTokenPolicy}


def make_dit_policy(architecture: str = "pooled", **config) -> FlowMatchingPolicy:
    """The DiT of `architecture` ("pooled" or "tokens"); also the policy_class for loading a checkpoint (its config
    holds the architecture; checkpoints from before the "tokens" DiT are "pooled")."""
    return ARCHITECTURES[architecture](architecture=architecture, **config)
