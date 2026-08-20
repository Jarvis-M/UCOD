"""Geometry-controlled RGB-D UCOD model.

Frozen DINO keeps global semantics stable.  Trainable depth geometry controls
feature fusion, local token propagation and prior correction before the decoder.
There is deliberately no post-decoder residual plugin.
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def _group_count(channels: int, max_groups: int = 8) -> int:
    for groups in range(min(max_groups, channels), 0, -1):
        if channels % groups == 0:
            return groups
    return 1


class ConvGNAct(nn.Module):
    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        kernel_size: int = 3,
        stride: int = 1,
        dilation: int = 1,
        groups: int = 8,
        act: bool = True,
        depthwise: bool = False,
    ) -> None:
        super().__init__()
        padding = dilation * (kernel_size // 2)
        conv_groups = in_ch if depthwise else 1
        if depthwise and in_ch != out_ch:
            raise ValueError("Depthwise convolution requires in_ch == out_ch.")
        self.conv = nn.Conv2d(
            in_ch,
            out_ch,
            kernel_size,
            stride,
            padding,
            dilation=dilation,
            groups=conv_groups,
            bias=False,
        )
        self.norm = nn.GroupNorm(_group_count(out_ch, groups), out_ch)
        self.act = nn.SiLU(inplace=True) if act else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.norm(self.conv(x)))


class ResidualDWBlock(nn.Module):
    def __init__(self, channels: int, dilation: int = 1) -> None:
        super().__init__()
        self.block = nn.Sequential(
            ConvGNAct(
                channels,
                channels,
                kernel_size=3,
                dilation=dilation,
                depthwise=True,
            ),
            ConvGNAct(channels, channels, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


class GaussianEntropySoftFusion(nn.Module):
    """Fuse DINO attention heads using coverage, concentration and entropy."""

    def __init__(self, temperature: float = 0.5, entropy_weight: float = 0.2) -> None:
        super().__init__()
        self.temperature = temperature
        self.entropy_weight = entropy_weight

    def forward(self, attn_maps: torch.Tensor) -> torch.Tensor:
        batch, heads, height, width = attn_maps.shape
        eps = 1e-8

        attn_prob = attn_maps / (attn_maps.sum(dim=(2, 3), keepdim=True) + eps)
        entropy = -(attn_prob * torch.log(attn_prob + eps)).sum(dim=(2, 3))
        entropy = entropy / max(math.log(height * width), eps)

        thresholds = attn_maps.mean(dim=(2, 3), keepdim=True)
        binary = (attn_maps > thresholds).float()
        coverage = binary.mean(dim=(2, 3))

        yy, xx = torch.meshgrid(
            torch.arange(height, device=attn_maps.device, dtype=attn_maps.dtype),
            torch.arange(width, device=attn_maps.device, dtype=attn_maps.dtype),
            indexing="ij",
        )
        xx = xx.view(1, 1, height, width)
        yy = yy.view(1, 1, height, width)

        mass = binary.sum(dim=(2, 3)) + eps
        mu_x = (binary * xx).sum(dim=(2, 3)) / mass
        mu_y = (binary * yy).sum(dim=(2, 3)) / mass
        var_x = (binary * (xx - mu_x[..., None, None]).square()).sum(dim=(2, 3)) / mass
        var_y = (binary * (yy - mu_y[..., None, None]).square()).sum(dim=(2, 3)) / mass
        concentration = 1.0 / (var_x.sqrt() + var_y.sqrt() + eps)

        score = (
            F.normalize(coverage, dim=1)
            + F.normalize(concentration, dim=1)
            - self.entropy_weight * entropy
        )
        weights = F.softmax(score / self.temperature, dim=1)
        fused = (attn_maps * weights[..., None, None]).sum(dim=1, keepdim=True)

        # A soft Gaussian suppresses isolated attention without hard polarity inversion.
        best_idx = weights.argmax(dim=1)
        bidx = torch.arange(batch, device=attn_maps.device)
        cx = mu_x[bidx, best_idx][:, None, None, None]
        cy = mu_y[bidx, best_idx][:, None, None, None]
        vx = (4.0 * var_x[bidx, best_idx] + eps)[:, None, None, None]
        vy = (4.0 * var_y[bidx, best_idx] + eps)[:, None, None, None]
        gaussian = torch.exp(-((xx - cx).square() / (2.0 * vx) + (yy - cy).square() / (2.0 * vy)))
        fused = fused * (0.5 + 0.5 * gaussian)
        min_v = fused.amin(dim=(2, 3), keepdim=True)
        max_v = fused.amax(dim=(2, 3), keepdim=True)
        return (fused - min_v) / (max_v - min_v + eps)


@torch.no_grad()
def local_affinity_refine(
    seed: torch.Tensor,
    features: torch.Tensor,
    temperature: float = 0.07,
    iterations: int = 2,
    residual: float = 0.35,
) -> torch.Tensor:
    """Linear-complexity 3x3 feature-affinity propagation."""
    if seed.shape[-2:] != features.shape[-2:]:
        seed = F.interpolate(seed, size=features.shape[-2:], mode="bilinear", align_corners=False)

    feat = F.normalize(features.float(), dim=1)
    batch, channels, height, width = feat.shape
    neigh = F.unfold(feat, kernel_size=3, padding=1)
    neigh = neigh.view(batch, channels, 9, height, width)
    similarity = (neigh * feat.unsqueeze(2)).sum(dim=1)

    spatial = torch.tensor(
        [-2.0, -1.0, -2.0, -1.0, 0.0, -1.0, -2.0, -1.0, -2.0],
        device=feat.device,
        dtype=feat.dtype,
    ).view(1, 9, 1, 1)
    weights = F.softmax(similarity / temperature + spatial, dim=1)

    refined = seed.float().clamp(0.0, 1.0)
    original = refined
    for _ in range(max(iterations, 0)):
        neigh_prior = F.unfold(refined, kernel_size=3, padding=1)
        neigh_prior = neigh_prior.view(batch, 1, 9, height, width)
        propagated = (weights.unsqueeze(1) * neigh_prior).sum(dim=2)
        refined = residual * original + (1.0 - residual) * propagated
    return refined.to(seed.dtype).clamp(0.0, 1.0)


class FrozenDINOBackbone(nn.Module):
    """A single frozen DINO instance that can be shared by student and teacher."""

    def __init__(
        self,
        repo: str,
        model_name: str = "dino_vits8",
        source: str = "local",
        patch_size: int = 8,
        layer_ids: Sequence[int] = (2, 5, 8, 11),
    ) -> None:
        super().__init__()
        self.repo = repo
        self.model_name = model_name
        self.source = source
        self.patch_size = patch_size
        self.layer_ids = tuple(layer_ids)
        self.vit = torch.hub.load(repo, model_name, source=source)
        self.embed_dim = int(getattr(self.vit, "embed_dim", 384))
        for parameter in self.vit.parameters():
            parameter.requires_grad_(False)
        self.vit.eval()

    def train(self, mode: bool = True) -> "FrozenDINOBackbone":
        # The frozen backbone must never switch on stochastic train-time behavior.
        super().train(False)
        self.vit.eval()
        return self

    @staticmethod
    def _unwrap_tokens(value: torch.Tensor | Tuple[torch.Tensor, ...]) -> torch.Tensor:
        if isinstance(value, (tuple, list)):
            return value[0]
        return value

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> Tuple[List[torch.Tensor], torch.Tensor]:
        self.vit.eval()
        batch, _, height, width = x.shape
        if height % self.patch_size or width % self.patch_size:
            raise ValueError(
                f"Input size {(height, width)} must be divisible by patch size {self.patch_size}."
            )
        feat_h, feat_w = height // self.patch_size, width // self.patch_size
        token_count = feat_h * feat_w

        layers = self.vit.get_intermediate_layers(x, n=max(self.layer_ids) + 1)
        selected: List[torch.Tensor] = []
        for idx in self.layer_ids:
            tokens = self._unwrap_tokens(layers[idx])
            patch_tokens = tokens[:, -token_count:, :]
            selected.append(
                patch_tokens.transpose(1, 2).reshape(batch, self.embed_dim, feat_h, feat_w)
            )

        attentions = self.vit.get_last_selfattention(x)
        cls_to_patch = attentions[:, :, 0, -token_count:]
        cls_to_patch = cls_to_patch.reshape(batch, attentions.size(1), feat_h, feat_w)
        return selected, cls_to_patch


class DINOFeatureEncoder(nn.Module):
    def __init__(
        self,
        embed_dim: int = 384,
        shallow_channels: int = 128,
        deep_channels: int = 256,
    ) -> None:
        super().__init__()
        self.shallow_weights = nn.Parameter(torch.zeros(2))
        self.deep_weights = nn.Parameter(torch.zeros(2))
        self.attn_fusion = GaussianEntropySoftFusion()
        self.shallow_proj = nn.Sequential(
            ConvGNAct(embed_dim, shallow_channels, kernel_size=1),
            ResidualDWBlock(shallow_channels),
        )
        self.deep_proj = nn.Sequential(
            ConvGNAct(embed_dim, deep_channels, kernel_size=1),
            ResidualDWBlock(deep_channels),
        )

    def forward(
        self,
        raw_features: Sequence[torch.Tensor],
        attention_heads: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if len(raw_features) != 4:
            raise ValueError(f"Expected four DINO feature maps, got {len(raw_features)}.")

        sw = F.softmax(self.shallow_weights, dim=0)
        dw = F.softmax(self.deep_weights, dim=0)
        shallow_raw = sw[0] * raw_features[0] + sw[1] * raw_features[1]
        deep_raw = dw[0] * raw_features[2] + dw[1] * raw_features[3]

        prior_seed = self.attn_fusion(attention_heads)
        prior = local_affinity_refine(prior_seed, deep_raw.detach(), iterations=2)
        shallow = self.shallow_proj(shallow_raw)
        deep = self.deep_proj(deep_raw)
        return shallow, deep, prior, deep_raw.detach()


class NativeCueExtractor(nn.Module):
    """Parameter-free texture cues aligned with the original RGB image.

    Gradient magnitude, difference-of-Gaussians, local deviation and chroma
    deviation expose weak native discontinuities that are often suppressed by
    semantic ViT features in camouflage scenes.
    """

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer(
            "mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1), persistent=False
        )
        self.register_buffer(
            "std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1), persistent=False
        )
        sobel_x = torch.tensor(
            [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]
        ).view(1, 1, 3, 3) / 8.0
        sobel_y = sobel_x.transpose(2, 3).contiguous()
        self.register_buffer("sobel_x", sobel_x, persistent=False)
        self.register_buffer("sobel_y", sobel_y, persistent=False)

    @staticmethod
    def _normalize(cue: torch.Tensor) -> torch.Tensor:
        scale = cue.amax(dim=(2, 3), keepdim=True).clamp_min(1e-6)
        return (cue / scale).clamp(0.0, 1.0)

    def forward(self, normalized_rgb: torch.Tensor) -> torch.Tensor:
        mean = self.mean.to(dtype=normalized_rgb.dtype)
        std = self.std.to(dtype=normalized_rgb.dtype)
        rgb = (normalized_rgb * std + mean).clamp(0.0, 1.0)
        gray = (
            0.2989 * rgb[:, 0:1]
            + 0.5870 * rgb[:, 1:2]
            + 0.1140 * rgb[:, 2:3]
        )
        gx = F.conv2d(gray, self.sobel_x.to(dtype=gray.dtype), padding=1)
        gy = F.conv2d(gray, self.sobel_y.to(dtype=gray.dtype), padding=1)
        gradient = torch.sqrt(gx.square() + gy.square() + 1e-8)
        dog = torch.abs(
            F.avg_pool2d(gray, kernel_size=3, stride=1, padding=1)
            - F.avg_pool2d(gray, kernel_size=9, stride=1, padding=4)
        )
        local_mean = F.avg_pool2d(gray, kernel_size=7, stride=1, padding=3)
        local_second = F.avg_pool2d(gray.square(), kernel_size=7, stride=1, padding=3)
        local_deviation = torch.sqrt((local_second - local_mean.square()).clamp_min(0.0) + 1e-8)
        chroma_deviation = torch.mean(torch.abs(rgb - gray), dim=1, keepdim=True)
        return torch.cat(
            [
                self._normalize(gradient),
                self._normalize(dog),
                self._normalize(local_deviation),
                self._normalize(chroma_deviation),
            ],
            dim=1,
        )


class DetailEncoder(nn.Module):
    """Trainable RGB/native-cue branch for sub-token boundary recovery."""

    def __init__(self) -> None:
        super().__init__()
        self.native_cues = NativeCueExtractor()
        self.stage2 = nn.Sequential(
            ConvGNAct(7, 32, kernel_size=3, stride=2),
            ResidualDWBlock(32),
        )
        self.stage4 = nn.Sequential(
            ConvGNAct(32, 48, kernel_size=3, stride=2),
            ResidualDWBlock(48),
        )
        self.stage8 = nn.Sequential(
            ConvGNAct(48, 64, kernel_size=3, stride=2),
            ResidualDWBlock(64),
        )

    def forward(
        self, x: torch.Tensor
    ) -> Tuple[Tuple[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]:
        cues = self.native_cues(x)
        d2 = self.stage2(torch.cat([x, cues], dim=1))
        d4 = self.stage4(d2)
        d8 = self.stage8(d4)
        return (d2, d4, d8), cues


class SlotAttention(nn.Module):
    def __init__(
        self,
        num_slots: int = 4,
        dim: int = 256,
        iters: int = 3,
        hidden_dim: int = 256,
    ) -> None:
        super().__init__()
        self.num_slots = num_slots
        self.iters = iters
        self.scale = dim ** -0.5

        # Distinct learnable means avoid identical slots at evaluation.
        self.slots_mu = nn.Parameter(torch.randn(1, num_slots, dim) * 0.02)
        self.slots_logsigma = nn.Parameter(torch.full((1, num_slots, dim), -2.0))
        self.to_q = nn.Linear(dim, dim, bias=False)
        self.to_k = nn.Linear(dim, dim, bias=False)
        self.to_v = nn.Linear(dim, dim, bias=False)
        self.gru = nn.GRUCell(dim, dim)
        self.norm_inputs = nn.LayerNorm(dim)
        self.norm_slots = nn.LayerNorm(dim)
        self.norm_pre_ff = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, dim),
        )

    def forward(self, inputs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        batch, _, dim = inputs.shape
        inputs = self.norm_inputs(inputs)
        keys = self.to_k(inputs)
        values = self.to_v(inputs)

        mu = self.slots_mu.expand(batch, -1, -1)
        if self.training:
            sigma = F.softplus(self.slots_logsigma).expand(batch, -1, -1)
            slots = mu + sigma * torch.randn_like(mu)
        else:
            slots = mu

        attention = None
        for _ in range(self.iters):
            previous = slots
            queries = self.to_q(self.norm_slots(slots))
            logits = torch.bmm(queries, keys.transpose(1, 2)) * self.scale
            attention = F.softmax(logits, dim=1) + 1e-8
            normalized = attention / attention.sum(dim=-1, keepdim=True)
            updates = torch.bmm(normalized, values)
            slots = self.gru(updates.reshape(-1, dim), previous.reshape(-1, dim))
            slots = slots.view(batch, self.num_slots, dim)
            slots = slots + self.mlp(self.norm_pre_ff(slots))

        assert attention is not None
        return slots, attention


class MultiScaleContext(nn.Module):
    def __init__(self, in_channels: int = 259, out_channels: int = 192) -> None:
        super().__init__()
        branch = out_channels // 4
        self.reduce = ConvGNAct(in_channels, out_channels, kernel_size=1)
        self.b1 = ConvGNAct(out_channels, branch, kernel_size=1)
        self.b2 = ConvGNAct(out_channels, branch, kernel_size=3, dilation=2)
        self.b3 = ConvGNAct(out_channels, branch, kernel_size=3, dilation=4)
        self.bg = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            ConvGNAct(out_channels, branch, kernel_size=1),
        )
        self.project = nn.Sequential(
            ConvGNAct(branch * 4, out_channels, kernel_size=1),
            ResidualDWBlock(out_channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.reduce(x)
        global_feat = F.interpolate(
            self.bg(x), size=x.shape[-2:], mode="bilinear", align_corners=False
        )
        return x + self.project(torch.cat([self.b1(x), self.b2(x), self.b3(x), global_feat], dim=1))


class PriorPrototypeBank(nn.Module):
    def __init__(self, hidden_dim: int = 96, slot_dim: int = 256, num_heads: int = 4) -> None:
        super().__init__()
        self.slot_proj = nn.Linear(slot_dim, hidden_dim)
        self.fg_bias = nn.Parameter(torch.randn(1, 1, hidden_dim) * 0.02)
        self.bg_bias = nn.Parameter(torch.randn(1, 1, hidden_dim) * 0.02)
        self.attn = nn.MultiheadAttention(hidden_dim, num_heads, batch_first=True)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 4),
            nn.GELU(),
            nn.Linear(hidden_dim * 4, hidden_dim),
        )
        self.norm2 = nn.LayerNorm(hidden_dim)

    @staticmethod
    def _weighted_pool(feat: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        pixels = feat.flatten(2).transpose(1, 2)
        weights = weight.flatten(2).transpose(1, 2)
        return (pixels * weights).sum(dim=1, keepdim=True) / (weights.sum(dim=1, keepdim=True) + 1e-6)

    def forward(
        self,
        feat: torch.Tensor,
        slots: torch.Tensor,
        prior: torch.Tensor,
    ) -> torch.Tensor:
        batch = feat.size(0)
        prior = prior.clamp(0.0, 1.0)
        fg = self._weighted_pool(feat, prior) + self.fg_bias.expand(batch, -1, -1)
        bg = self._weighted_pool(feat, 1.0 - prior) + self.bg_bias.expand(batch, -1, -1)
        tokens = torch.cat([fg, bg, self.slot_proj(slots)], dim=1)
        update, _ = self.attn(tokens, tokens, tokens, need_weights=False)
        tokens = self.norm1(tokens + update)
        return self.norm2(tokens + self.ffn(tokens))


class PrototypePixelDiffusionBlock(nn.Module):
    def __init__(self, hidden_dim: int = 96, num_heads: int = 4) -> None:
        super().__init__()
        if hidden_dim % num_heads:
            raise ValueError("hidden_dim must be divisible by num_heads.")
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.scale = (hidden_dim // num_heads) ** -0.5

        self.pix_q = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.pix_k = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.pix_v = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.tok_q = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.tok_k = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.tok_v = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.token_norm1 = nn.LayerNorm(hidden_dim)
        self.token_norm2 = nn.LayerNorm(hidden_dim)
        self.token_ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 4),
            nn.GELU(),
            nn.Linear(hidden_dim * 4, hidden_dim),
        )
        self.pixel_update = nn.Sequential(
            ConvGNAct(hidden_dim * 2, hidden_dim, kernel_size=1),
            ResidualDWBlock(hidden_dim),
        )

    def _split(self, x: torch.Tensor) -> torch.Tensor:
        batch, count, channels = x.shape
        return x.view(batch, count, self.num_heads, channels // self.num_heads).transpose(1, 2)

    @staticmethod
    def _merge(x: torch.Tensor) -> torch.Tensor:
        batch, heads, count, dim = x.shape
        return x.transpose(1, 2).contiguous().view(batch, count, heads * dim)

    def forward(
        self,
        feat: torch.Tensor,
        tokens: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        batch, channels, height, width = feat.shape
        pixels = feat.flatten(2).transpose(1, 2)

        token_query = self._split(self.tok_q(tokens))
        pixel_key = self._split(self.pix_k(pixels))
        pixel_value = self._split(self.pix_v(pixels))
        token_attn = (token_query @ pixel_key.transpose(-2, -1)) * self.scale
        token_message = self._merge(token_attn.softmax(dim=-1) @ pixel_value)
        tokens = self.token_norm1(tokens + token_message)
        tokens = self.token_norm2(tokens + self.token_ffn(tokens))

        pixel_query = self._split(self.pix_q(pixels))
        token_key = self._split(self.tok_k(tokens))
        token_value = self._split(self.tok_v(tokens))
        logits = (pixel_query @ token_key.transpose(-2, -1)) * self.scale
        assignment = logits.mean(dim=1).softmax(dim=-1)
        pixel_message = self._merge(logits.softmax(dim=-1) @ token_value)
        pixel_message = pixel_message.transpose(1, 2).reshape(batch, channels, height, width)
        feat = feat + self.pixel_update(torch.cat([feat, pixel_message], dim=1))
        assignment = assignment.transpose(1, 2).reshape(batch, tokens.size(1), height, width)
        return feat, tokens, assignment


class BoundaryFrequencyRefiner(nn.Module):
    def __init__(self, hidden_dim: int = 96) -> None:
        super().__init__()
        self.edge_head = nn.Sequential(
            ConvGNAct(hidden_dim * 2, hidden_dim, kernel_size=3),
            nn.Conv2d(hidden_dim, 1, 1),
        )
        self.gate = nn.Sequential(
            ConvGNAct(hidden_dim + 3, hidden_dim, kernel_size=1),
            nn.Conv2d(hidden_dim, hidden_dim, 1),
            nn.Sigmoid(),
        )
        self.high_filter = nn.Sequential(
            ConvGNAct(hidden_dim, hidden_dim, kernel_size=3, depthwise=True),
            ConvGNAct(hidden_dim, hidden_dim, kernel_size=1),
        )
        self.fuse = nn.Sequential(
            ConvGNAct(hidden_dim * 2, hidden_dim, kernel_size=3),
            ResidualDWBlock(hidden_dim),
        )

    def forward(
        self,
        feat: torch.Tensor,
        shallow: torch.Tensor,
        prior: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        uncertainty = 1.0 - 2.0 * torch.abs(prior.clamp(0.0, 1.0) - 0.5)
        edge_logits = self.edge_head(torch.cat([feat, shallow], dim=1))
        edge_prob = torch.sigmoid(edge_logits)
        high = feat - F.avg_pool2d(feat, kernel_size=3, stride=1, padding=1)
        gate = self.gate(torch.cat([feat, prior, uncertainty, edge_prob], dim=1))
        feat = self.fuse(torch.cat([feat + self.high_filter(high) * gate, shallow], dim=1))
        return feat, edge_logits, uncertainty


class PriorResidualMaskHead(nn.Module):
    def __init__(self, hidden_dim: int = 96) -> None:
        super().__init__()
        self.residual = nn.Sequential(
            ConvGNAct(hidden_dim, hidden_dim // 2, kernel_size=3),
            nn.Conv2d(hidden_dim // 2, 1, 1),
        )
        # Keep the trust head in logit space. The probability is only used
        # internally as a gate; exposing logits lets the loss use the
        # autocast-safe BCEWithLogits formulation.
        self.trust_head = nn.Sequential(
            ConvGNAct(hidden_dim + 2, hidden_dim // 2, kernel_size=3),
            nn.Conv2d(hidden_dim // 2, 1, 1),
        )
        self.proto_scale = nn.Parameter(torch.tensor(4.0))
        self.prior_scale = nn.Parameter(torch.tensor(0.5))

    @staticmethod
    def _logit(x: torch.Tensor, eps: float = 1e-4) -> torch.Tensor:
        x = x.clamp(eps, 1.0 - eps)
        return torch.log(x) - torch.log1p(-x)

    def forward(
        self,
        feat: torch.Tensor,
        tokens: torch.Tensor,
        prior: torch.Tensor,
        uncertainty: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        batch, channels, height, width = feat.shape
        pixels = F.normalize(feat.flatten(2).transpose(1, 2), dim=-1)
        fg = F.normalize(tokens[:, 0:1], dim=-1)
        bg = F.normalize(tokens[:, 1:2], dim=-1)
        prototype = pixels @ fg.transpose(1, 2) - pixels @ bg.transpose(1, 2)
        prototype = prototype.transpose(1, 2).reshape(batch, 1, height, width)
        trust_logits = self.trust_head(torch.cat([feat, prior, uncertainty], dim=1))
        trust_prob = torch.sigmoid(trust_logits)
        logits = (
            self.residual(feat)
            + self.proto_scale.clamp(0.5, 10.0) * prototype
            + self.prior_scale.clamp(0.0, 2.0) * trust_prob * self._logit(prior)
        )
        return logits, trust_logits, trust_prob


class QualityPredictionHead(nn.Module):
    """Learn pixel-wise reliability and image-level pseudo-label grades.

    The targets are generated online from multi-candidate agreement and structural
    mask statistics. The head is deliberately lightweight and is only used as a
    reliability estimator; it does not alter the segmentation prediction directly.
    """

    def __init__(self, hidden_dim: int = 96, num_grades: int = 3) -> None:
        super().__init__()
        quality_in = hidden_dim + 3  # feature + prior + uncertainty + edge probability
        mid = max(hidden_dim // 2, 16)
        self.pixel_head = nn.Sequential(
            ConvGNAct(quality_in, mid, kernel_size=3),
            ResidualDWBlock(mid),
            nn.Conv2d(mid, 1, kernel_size=1),
        )
        self.image_encoder = nn.Sequential(
            ConvGNAct(quality_in, hidden_dim, kernel_size=1),
            ResidualDWBlock(hidden_dim),
            nn.AdaptiveAvgPool2d(1),
        )
        self.image_classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(hidden_dim, mid),
            nn.GELU(),
            nn.Dropout(p=0.10),
            nn.Linear(mid, num_grades),
        )

    def forward(
        self,
        feat: torch.Tensor,
        prior: torch.Tensor,
        uncertainty: torch.Tensor,
        edge_logits: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        edge_probability = torch.sigmoid(edge_logits)
        quality_input = torch.cat(
            [feat, prior, uncertainty, edge_probability], dim=1
        )
        pixel_logits = self.pixel_head(quality_input)
        image_logits = self.image_classifier(self.image_encoder(quality_input))
        return pixel_logits, image_logits









class CamoPrototypeDecoder(nn.Module):
    """Compact geometry-aware decoder without post-decoder residual plugins.

    The decoder ends at the original full-resolution mask.  Geometry is injected
    upstream, where it can shape semantic tokens and native details, rather than
    being allowed to add a late unconstrained logit residual.
    """

    def __init__(
        self,
        context_channels: int = 192,
        dino_shallow_channels: int = 128,
        slot_dim: int = 256,
        hidden_dim: int = 96,
        num_layers: int = 2,
        num_heads: int = 4,
    ) -> None:
        super().__init__()
        self.deep_align = ConvGNAct(context_channels, hidden_dim, kernel_size=1)
        self.shallow_align = nn.Sequential(
            ConvGNAct(dino_shallow_channels + 64, hidden_dim, kernel_size=1),
            ResidualDWBlock(hidden_dim),
        )
        self.prototype_bank = PriorPrototypeBank(hidden_dim, slot_dim, num_heads)
        self.diffusion = nn.ModuleList(
            [PrototypePixelDiffusionBlock(hidden_dim, num_heads) for _ in range(num_layers)]
        )
        self.refiner = BoundaryFrequencyRefiner(hidden_dim)
        self.mask_head = PriorResidualMaskHead(hidden_dim)
        self.quality_head = QualityPredictionHead(hidden_dim, num_grades=3)

        self.detail4_proj = ConvGNAct(48, hidden_dim // 2, kernel_size=1)
        self.up4 = nn.Sequential(
            ConvGNAct(hidden_dim + hidden_dim // 2, hidden_dim // 2, kernel_size=3),
            ResidualDWBlock(hidden_dim // 2),
        )
        self.side4 = nn.Conv2d(hidden_dim // 2, 1, 1)

        self.detail2_proj = ConvGNAct(32, hidden_dim // 4, kernel_size=1)
        self.up2 = nn.Sequential(
            ConvGNAct(hidden_dim // 2 + hidden_dim // 4, hidden_dim // 4, kernel_size=3),
            ResidualDWBlock(hidden_dim // 4),
        )
        self.side2 = nn.Conv2d(hidden_dim // 4, 1, 1)
        self.edge_fine = nn.Sequential(
            ConvGNAct(hidden_dim // 4, hidden_dim // 4, kernel_size=3),
            nn.Conv2d(hidden_dim // 4, 1, 1),
        )
        self.full_refine = nn.Sequential(
            ConvGNAct(hidden_dim // 4, hidden_dim // 4, kernel_size=3),
            ResidualDWBlock(hidden_dim // 4),
            nn.Conv2d(hidden_dim // 4, 1, 1),
        )

    def forward(
        self,
        context: torch.Tensor,
        dino_shallow: torch.Tensor,
        details: Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        slots: torch.Tensor,
        prior: torch.Tensor,
        target_size: Tuple[int, int],
    ) -> Dict[str, torch.Tensor | List[torch.Tensor]]:
        d2, d4, d8 = details
        low_size = context.shape[-2:]
        prior_low = F.interpolate(prior, size=low_size, mode="bilinear", align_corners=False)
        d8 = F.interpolate(d8, size=low_size, mode="bilinear", align_corners=False)

        feat = self.deep_align(context)
        shallow = self.shallow_align(torch.cat([dino_shallow, d8], dim=1))
        tokens = self.prototype_bank(feat, slots, prior_low)
        assignment = None
        for block in self.diffusion:
            feat, tokens, assignment = block(feat, tokens)

        feat, edge_low, uncertainty = self.refiner(feat, shallow, prior_low)
        coarse, trust_logits, trust_prob = self.mask_head(feat, tokens, prior_low, uncertainty)
        pixel_quality_low, image_quality_logits = self.quality_head(
            feat, prior_low, uncertainty, edge_low
        )
        pixel_quality_logits = F.interpolate(
            pixel_quality_low, size=target_size, mode="bilinear", align_corners=False
        )

        x4 = F.interpolate(feat, size=d4.shape[-2:], mode="bilinear", align_corners=False)
        x4 = self.up4(torch.cat([x4, self.detail4_proj(d4)], dim=1))
        side4 = self.side4(x4)
        x2 = F.interpolate(x4, size=d2.shape[-2:], mode="bilinear", align_corners=False)
        x2 = self.up2(torch.cat([x2, self.detail2_proj(d2)], dim=1))
        side2 = self.side2(x2)
        edge_fine = self.edge_fine(x2)

        full_feat = F.interpolate(x2, size=target_size, mode="bilinear", align_corners=False)
        residual_full = self.full_refine(full_feat)
        mask = (
            residual_full
            + F.interpolate(side2, size=target_size, mode="bilinear", align_corners=False)
            + F.interpolate(coarse, size=target_size, mode="bilinear", align_corners=False)
        )
        return {
            "mask": mask,
            "aux_masks": [coarse, side4, side2],
            "dense_features": feat,
            "edge_logits": F.interpolate(
                edge_fine, size=target_size, mode="bilinear", align_corners=False
            ),
            "edge_low": edge_low,
            "uncertainty": uncertainty,
            "prototype_assign": assignment,
            "prior_trust_logits": trust_logits,
            "prior_trust": trust_prob,
            "pixel_quality_logits": pixel_quality_logits,
            "pixel_quality": torch.sigmoid(pixel_quality_logits),
            "image_quality_logits": image_quality_logits,
            "query_tokens": tokens,
        }


class ReliabilityGatedResidual(nn.Module):
    """Inject geometry only where depth is reliable and useful for the RGB feature."""

    def __init__(self, rgb_channels: int, depth_channels: int, gate_channels: int = 16) -> None:
        super().__init__()
        self.delta = nn.Conv2d(depth_channels, rgb_channels, 1)
        self.rgb_gate = nn.Conv2d(rgb_channels, gate_channels, 1, bias=False)
        self.depth_gate = nn.Conv2d(depth_channels, gate_channels, 1, bias=False)
        self.spatial_gate = nn.Sequential(
            ConvGNAct(2 * gate_channels + 1, gate_channels, kernel_size=3),
            nn.Conv2d(gate_channels, 1, 1),
        )
        hidden = max(rgb_channels // 8, 8)
        self.channel_gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(2 * gate_channels, hidden, 1),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden, rgb_channels, 1),
        )
        nn.init.normal_(self.delta.weight, mean=0.0, std=0.01)
        if self.delta.bias is not None:
            nn.init.zeros_(self.delta.bias)
        nn.init.constant_(self.spatial_gate[-1].bias, -1.0)
        nn.init.constant_(self.channel_gate[-1].bias, -0.5)

    def forward(
        self,
        rgb: torch.Tensor,
        geometry: torch.Tensor,
        reliability: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if geometry.shape[-2:] != rgb.shape[-2:]:
            geometry = F.interpolate(
                geometry, size=rgb.shape[-2:], mode="bilinear", align_corners=False
            )
        if reliability.shape[-2:] != rgb.shape[-2:]:
            reliability = F.interpolate(
                reliability.float(), size=rgb.shape[-2:], mode="bilinear", align_corners=False
            )
        reliability = reliability.to(dtype=rgb.dtype).clamp(0.0, 1.0)
        geometry = geometry.to(dtype=rgb.dtype)
        rg = self.rgb_gate(rgb)
        dg = self.depth_gate(geometry)
        spatial = torch.sigmoid(self.spatial_gate(torch.cat([rg, dg, reliability], dim=1)))
        channel = torch.sigmoid(self.channel_gate(torch.cat([rg, dg], dim=1)))
        gate = reliability * spatial * channel
        delta = self.delta(geometry)
        fused = rgb + gate * delta
        return fused, gate, delta


class DepthGeometryEncoder(nn.Module):
    """Geometry-first depth branch with normals, curvature and adaptive fusion.

    The branch deliberately keeps RGB-DINO untouched.  Depth is represented by
    signed derivatives, multi-scale edges, surface normals, curvature, local
    rank/deviation and validity/reliability.  Residual feature injections are
    zero-initialized, preserving old RGB initialization while allowing the depth
    branch to become spatially dominant where it is reliable.
    """

    cue_channels = 14

    def __init__(self) -> None:
        super().__init__()
        self.stage2 = nn.Sequential(
            ConvGNAct(self.cue_channels, 32, kernel_size=3, stride=2),
            ResidualDWBlock(32),
        )
        self.stage4 = nn.Sequential(
            ConvGNAct(32, 48, kernel_size=3, stride=2),
            ResidualDWBlock(48),
        )
        self.stage8 = nn.Sequential(
            ConvGNAct(48, 64, kernel_size=3, stride=2),
            ResidualDWBlock(64),
        )
        self.detail2_fusion = ReliabilityGatedResidual(32, 32)
        self.detail4_fusion = ReliabilityGatedResidual(48, 48)
        self.detail8_fusion = ReliabilityGatedResidual(64, 64)
        self.shallow_fusion = ReliabilityGatedResidual(128, 64)
        self.deep_fusion = ReliabilityGatedResidual(256, 64)
        self.native_fusion = ReliabilityGatedResidual(4, self.cue_channels)
        self.reconstruction = nn.Sequential(
            ConvGNAct(64, 64, kernel_size=3),
            ResidualDWBlock(64),
            nn.Conv2d(64, 1, 1),
        )

    @staticmethod
    def _split_depth(depth: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if depth.ndim != 4 or depth.size(1) not in (1, 2):
            raise ValueError("depth must be Bx1xHxW or Bx2xHxW (value + validity).")
        raw = depth[:, :1].float()
        if depth.size(1) == 2:
            valid = (depth[:, 1:2] > 0.5).to(raw.dtype)
        else:
            valid = torch.isfinite(raw).to(raw.dtype)
        value = torch.nan_to_num(raw, nan=0.0, posinf=0.0, neginf=0.0).clamp(0.0, 1.0)
        return value * valid, valid

    @staticmethod
    def _masked_resize(
        value: torch.Tensor, valid: torch.Tensor, size: Tuple[int, int]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        weighted = F.interpolate(value * valid, size=size, mode="bilinear", align_corners=False)
        mass = F.interpolate(valid, size=size, mode="bilinear", align_corners=False)
        value = weighted / mass.clamp_min(1e-6)
        out_valid = (mass >= 0.50).to(value.dtype)
        return value * out_valid, out_valid

    @staticmethod
    def _geometry_cues(
        value: torch.Tensor, valid: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        dx = F.pad(value[..., 1:] - value[..., :-1], (0, 1, 0, 0))
        dy = F.pad(value[..., 1:, :] - value[..., :-1, :], (0, 0, 0, 1))
        valid_x = F.pad(valid[..., 1:] * valid[..., :-1], (0, 1, 0, 0))
        valid_y = F.pad(valid[..., 1:, :] * valid[..., :-1, :], (0, 0, 0, 1))
        dx = dx * valid_x
        dy = dy * valid_y
        gradient = torch.sqrt(dx.square() + dy.square() + 1e-8)

        smooth = F.avg_pool2d(value * valid, 5, stride=1, padding=2)
        smooth_mass = F.avg_pool2d(valid, 5, stride=1, padding=2).clamp_min(1e-4)
        smooth = smooth / smooth_mass
        sdx = F.pad(smooth[..., 1:] - smooth[..., :-1], (0, 1, 0, 0))
        sdy = F.pad(smooth[..., 1:, :] - smooth[..., :-1, :], (0, 0, 0, 1))
        multi_gradient = torch.sqrt(sdx.square() + sdy.square() + 1e-8) * valid

        laplacian = (
            -4.0 * value
            + F.pad(value[..., 1:], (0, 1, 0, 0))
            + F.pad(value[..., :-1], (1, 0, 0, 0))
            + F.pad(value[..., 1:, :], (0, 0, 0, 1))
            + F.pad(value[..., :-1, :], (0, 0, 1, 0))
        ) * valid
        lap_abs = laplacian.abs()

        local_mean = F.avg_pool2d(value * valid, 7, stride=1, padding=3)
        local_mass = F.avg_pool2d(valid, 7, stride=1, padding=3).clamp_min(1e-4)
        local_mean = local_mean / local_mass
        local_second = F.avg_pool2d(value.square() * valid, 7, stride=1, padding=3) / local_mass
        local_dev = torch.sqrt((local_second - local_mean.square()).clamp_min(0.0) + 1e-8)
        local_rank = torch.tanh(4.0 * (value - local_mean)) * valid

        normal = torch.cat([-2.0 * dx, -2.0 * dy, torch.ones_like(value)], dim=1)
        normal = F.normalize(normal, dim=1) * valid
        support = F.avg_pool2d(valid, 5, stride=1, padding=2).clamp(0.0, 1.0)
        # Second derivatives are a better noise cue than first derivatives: true
        # object boundaries may have large gradients and should remain reliable.
        reliability = valid * support * (0.55 + 0.45 * torch.exp(-6.0 * lap_abs))
        cues = torch.cat(
            [
                value,
                valid,
                dx,
                dy,
                gradient,
                multi_gradient,
                laplacian,
                local_dev,
                local_rank,
                normal,
                support,
                reliability,
            ],
            dim=1,
        )
        return cues, normal, reliability.clamp(0.0, 1.0)

    def forward(
        self,
        depth: Optional[torch.Tensor],
        shallow: torch.Tensor,
        deep: torch.Tensor,
        details: Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        native_cues: torch.Tensor,
        target_size: Tuple[int, int],
    ) -> Dict[str, torch.Tensor | Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        batch = shallow.size(0)
        if depth is None:
            full = shallow.new_zeros((batch, 1, *target_size))
            valid = torch.zeros_like(full)
            return {
                "shallow": shallow, "deep": deep, "details": details,
                "native_cues": native_cues,
                "depth_value": full, "depth_valid": valid, "depth_edge": full,
                "depth_normal": shallow.new_zeros((batch, 3, *target_size)),
                "depth_reliability": full,
                "depth_token_reliability": deep.new_zeros((batch, 1, *deep.shape[-2:])),
                "depth_token_features": deep.new_zeros((batch, 64, *deep.shape[-2:])),
                "depth_reconstruction": full,
                "depth_fusion_energy": full.new_zeros((batch,)),
                "depth_gate_mean": full.new_zeros((batch,)),
            }

        value, valid = self._split_depth(depth)
        if value.shape[-2:] != target_size:
            value, valid = self._masked_resize(value, valid, target_size)
        cues, normal, reliability = self._geometry_cues(value, valid)
        g2 = self.stage2(cues)
        g4 = self.stage4(g2)
        g8 = self.stage8(g4)

        d2, d4, d8 = details
        d2, gate2, delta2 = self.detail2_fusion(d2, g2, reliability)
        d4, gate4, delta4 = self.detail4_fusion(d4, g4, reliability)
        d8, gate8, delta8 = self.detail8_fusion(d8, g8, reliability)
        token_geo = F.interpolate(g8, size=deep.shape[-2:], mode="bilinear", align_corners=False)
        fused_shallow, gate_shallow, delta_shallow = self.shallow_fusion(
            shallow, token_geo, reliability
        )
        fused_deep, gate_deep, delta_deep = self.deep_fusion(deep, token_geo, reliability)
        fused_native, gate_native, delta_native = self.native_fusion(
            native_cues, cues.to(dtype=native_cues.dtype), reliability
        )

        depth_reconstruction = torch.sigmoid(self.reconstruction(token_geo))
        depth_reconstruction = F.interpolate(
            depth_reconstruction, size=target_size, mode="bilinear", align_corners=False
        )
        depth_edge = cues[:, 4:5]
        token_reliability = F.interpolate(
            reliability, size=deep.shape[-2:], mode="bilinear", align_corners=False
        )
        fusion_energy = (
            (gate_shallow * delta_shallow).abs().mean(dim=(1, 2, 3))
            + (gate_deep * delta_deep).abs().mean(dim=(1, 2, 3))
            + (gate2 * delta2).abs().mean(dim=(1, 2, 3))
            + (gate4 * delta4).abs().mean(dim=(1, 2, 3))
            + (gate8 * delta8).abs().mean(dim=(1, 2, 3))
            + (gate_native * delta_native).abs().mean(dim=(1, 2, 3))
        )
        gate_mean = torch.stack(
            [
                gate_shallow.mean(dim=(1, 2, 3)), gate_deep.mean(dim=(1, 2, 3)),
                gate2.mean(dim=(1, 2, 3)), gate4.mean(dim=(1, 2, 3)),
                gate8.mean(dim=(1, 2, 3)), gate_native.mean(dim=(1, 2, 3)),
            ], dim=1
        ).mean(dim=1)
        return {
            "shallow": fused_shallow,
            "deep": fused_deep,
            "details": (d2, d4, d8),
            "native_cues": fused_native,
            "depth_value": value.to(dtype=deep.dtype),
            "depth_valid": valid.to(dtype=deep.dtype),
            "depth_edge": depth_edge.to(dtype=deep.dtype),
            "depth_normal": normal.to(dtype=deep.dtype),
            "depth_reliability": reliability.to(dtype=deep.dtype),
            "depth_token_reliability": token_reliability.to(dtype=deep.dtype),
            "depth_token_features": F.normalize(token_geo, dim=1),
            "depth_reconstruction": depth_reconstruction,
            "depth_fusion_energy": fusion_energy,
            "depth_gate_mean": gate_mean,
        }


class GeometryConditionedTokenMixer(nn.Module):
    """Learn local semantic propagation whose edges are controlled by geometry.

    This is deliberately local (3x3) rather than a second global Transformer.
    DINO keeps global semantics; depth decides which neighbouring tokens may
    exchange information.  Invalid/noisy depth is suppressed by reliability.
    """

    def __init__(
        self,
        semantic_channels: int = 256,
        geometry_channels: int = 64,
        hidden_channels: int = 64,
        semantic_temperature: float = 0.16,
        geometry_temperature: float = 0.12,
    ) -> None:
        super().__init__()
        self.semantic_temperature = semantic_temperature
        self.geometry_temperature = geometry_temperature
        self.semantic_q = nn.Conv2d(semantic_channels, hidden_channels, 1, bias=False)
        self.semantic_k = nn.Conv2d(semantic_channels, hidden_channels, 1, bias=False)
        self.geometry_q = nn.Conv2d(geometry_channels, hidden_channels, 1, bias=False)
        self.geometry_k = nn.Conv2d(geometry_channels, hidden_channels, 1, bias=False)
        self.value = nn.Conv2d(semantic_channels, semantic_channels, 1, bias=False)
        self.geometry_gate_proj = nn.Conv2d(geometry_channels, 24, 1, bias=False)
        self.semantic_gate_proj = nn.Conv2d(semantic_channels, 24, 1, bias=False)
        self.gate = nn.Sequential(
            ConvGNAct(49, 24, kernel_size=3),
            nn.Conv2d(24, 1, 1),
        )
        self.out = nn.Conv2d(semantic_channels, semantic_channels, 1)
        # Prefer the centre and direct neighbours at initialization.
        self.spatial_bias = nn.Parameter(
            torch.tensor([-1.5, -0.7, -1.5, -0.7, 0.0, -0.7, -1.5, -0.7, -1.5])
            .view(1, 9, 1, 1)
        )
        nn.init.normal_(self.out.weight, mean=0.0, std=0.01)
        nn.init.zeros_(self.out.bias)
        nn.init.constant_(self.gate[-1].bias, -1.0)

    def forward(
        self,
        semantic: torch.Tensor,
        geometry: torch.Tensor,
        reliability: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if geometry.shape[-2:] != semantic.shape[-2:]:
            geometry = F.interpolate(
                geometry, size=semantic.shape[-2:], mode="bilinear", align_corners=False
            )
        if reliability.shape[-2:] != semantic.shape[-2:]:
            reliability = F.interpolate(
                reliability.float(), size=semantic.shape[-2:], mode="bilinear", align_corners=False
            )
        geometry = geometry.to(dtype=semantic.dtype)
        reliability = reliability.to(dtype=semantic.dtype).clamp(0.0, 1.0)
        batch, _, height, width = semantic.shape

        sq = F.normalize(self.semantic_q(semantic), dim=1)
        sk = F.normalize(self.semantic_k(semantic), dim=1)
        gq = F.normalize(self.geometry_q(geometry), dim=1)
        gk = F.normalize(self.geometry_k(geometry), dim=1)
        sk_neigh = F.unfold(sk, kernel_size=3, padding=1).view(
            batch, sk.size(1), 9, height, width
        )
        gk_neigh = F.unfold(gk, kernel_size=3, padding=1).view(
            batch, gk.size(1), 9, height, width
        )
        rel_neigh = F.unfold(reliability, kernel_size=3, padding=1).view(
            batch, 1, 9, height, width
        )
        pair_reliability = reliability.unsqueeze(2) * rel_neigh
        semantic_score = (sq.unsqueeze(2) * sk_neigh).sum(dim=1)
        geometry_score = (gq.unsqueeze(2) * gk_neigh).sum(dim=1)
        logits = (
            semantic_score / max(self.semantic_temperature, 1e-4)
            + pair_reliability.squeeze(1)
            * geometry_score / max(self.geometry_temperature, 1e-4)
            + self.spatial_bias.to(dtype=semantic.dtype)
        )
        weights = F.softmax(logits, dim=1)

        value = self.value(semantic)
        value_neigh = F.unfold(value, kernel_size=3, padding=1).view(
            batch, value.size(1), 9, height, width
        )
        propagated = (weights.unsqueeze(1) * value_neigh).sum(dim=2)
        delta = self.out(propagated - value)
        gate_input = torch.cat(
            [self.semantic_gate_proj(semantic), self.geometry_gate_proj(geometry), reliability],
            dim=1,
        )
        gate = reliability * torch.sigmoid(self.gate(gate_input))
        fused = semantic + gate * delta
        entropy = -(weights * torch.log(weights.clamp_min(1e-8))).sum(dim=1, keepdim=True)
        entropy = entropy / math.log(9.0)
        return fused, gate, entropy


class DepthCorrectionPrior(nn.Module):
    """Let depth correct an RGB seed without assigning foreground polarity alone."""

    def __init__(self, semantic_channels: int, geometry_channels: int = 64) -> None:
        super().__init__()
        hidden = 64
        self.semantic = ConvGNAct(semantic_channels, hidden, kernel_size=1)
        self.geometry = ConvGNAct(geometry_channels, hidden, kernel_size=1)
        self.fuse = nn.Sequential(
            ConvGNAct(2 * hidden + 2, hidden, kernel_size=3),
            ResidualDWBlock(hidden),
        )
        self.residual_head = nn.Conv2d(hidden, 1, 1)
        self.reliability_head = nn.Conv2d(hidden, 1, 1)
        # Identity at initialization: the RGB seed is unchanged until geometry
        # learns a useful correction from the segmentation objective.
        nn.init.normal_(self.residual_head.weight, mean=0.0, std=0.001)
        nn.init.zeros_(self.residual_head.bias)

    def forward(
        self,
        rgb_prior: torch.Tensor,
        semantic: torch.Tensor,
        geometry: torch.Tensor,
        depth_reliability: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        size = rgb_prior.shape[-2:]
        semantic = F.interpolate(semantic, size=size, mode="bilinear", align_corners=False)
        geometry = F.interpolate(geometry, size=size, mode="bilinear", align_corners=False)
        depth_reliability = F.interpolate(
            depth_reliability.float(), size=size, mode="bilinear", align_corners=False
        ).to(dtype=rgb_prior.dtype).clamp(0.0, 1.0)
        s = self.semantic(semantic)
        g = self.geometry(geometry)
        uncertainty = (1.0 - 2.0 * torch.abs(rgb_prior - 0.5)).clamp(0.0, 1.0)
        hidden = self.fuse(torch.cat([s, g, rgb_prior, uncertainty], dim=1))
        learned_reliability = torch.sigmoid(self.reliability_head(hidden))
        reliability = depth_reliability * learned_reliability
        residual = torch.tanh(self.residual_head(hidden)) * reliability * (0.25 + 0.75 * uncertainty)
        prior = rgb_prior.clamp(1e-4, 1.0 - 1e-4)
        logit = torch.log(prior) - torch.log1p(-prior)
        corrected = torch.sigmoid(logit + 2.0 * residual)
        return corrected.clamp(0.0, 1.0), reliability, residual


class UCODSegmentationNet(nn.Module):
    """Geometry-controlled RGB-D UCOD network for training from scratch.

    Frozen DINO supplies stable global semantics.  The trainable depth branch
    controls local feature transport, detail fusion and prior correction.  No
    post-decoder residual plugin is used: the reported mask is the decoder mask.
    """

    def __init__(
        self,
        dino_repo: str = "/home/dell2/LZM/dino",
        dino_model: str = "dino_vits8",
        dino_source: str = "local",
        patch_size: int = 8,
        backbone: Optional[FrozenDINOBackbone] = None,
        decoder_dim: int = 96,
        num_slots: int = 4,
    ) -> None:
        super().__init__()
        self.backbone = backbone or FrozenDINOBackbone(
            repo=dino_repo,
            model_name=dino_model,
            source=dino_source,
            patch_size=patch_size,
        )
        self.encoder = DINOFeatureEncoder(embed_dim=self.backbone.embed_dim)
        self.detail_encoder = DetailEncoder()
        self.depth_geometry = DepthGeometryEncoder()
        self.geometry_mixer = GeometryConditionedTokenMixer(
            semantic_channels=256, geometry_channels=64
        )
        self.depth_correction = DepthCorrectionPrior(self.backbone.embed_dim)
        self.slot_attention = SlotAttention(num_slots=num_slots, dim=256, iters=3)
        self.slot_gamma = nn.Parameter(torch.tensor(0.0))
        self.context = MultiScaleContext(in_channels=256 + 2 + 1, out_channels=192)
        self.decoder = CamoPrototypeDecoder(
            context_channels=192,
            dino_shallow_channels=128,
            slot_dim=256,
            hidden_dim=decoder_dim,
            num_layers=2,
            num_heads=4,
        )

    def forward(
        self, x: torch.Tensor, depth: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor | List[torch.Tensor]]:
        batch, _, height, width = x.shape
        raw_features, attention_heads = self.backbone(x)
        shallow, deep, prior, frozen_deep = self.encoder(raw_features, attention_heads)
        details, native_cues = self.detail_encoder(x)

        geometry = self.depth_geometry(
            depth,
            shallow=shallow,
            deep=deep,
            details=details,
            native_cues=native_cues,
            target_size=(height, width),
        )
        shallow = geometry["shallow"]
        deep = geometry["deep"]
        details = geometry["details"]
        native_cues = geometry["native_cues"]
        depth_tokens = geometry["depth_token_features"]
        depth_token_reliability = geometry["depth_token_reliability"]
        assert isinstance(shallow, torch.Tensor)
        assert isinstance(deep, torch.Tensor)
        assert isinstance(details, tuple)
        assert isinstance(native_cues, torch.Tensor)
        assert isinstance(depth_tokens, torch.Tensor)
        assert isinstance(depth_token_reliability, torch.Tensor)

        deep, geometry_mixer_gate, geometry_mixer_entropy = self.geometry_mixer(
            deep, depth_tokens, depth_token_reliability
        )
        depth_corrected_prior, depth_prior_reliability, depth_prior_residual = (
            self.depth_correction(
                prior, frozen_deep, depth_tokens, depth_token_reliability
            )
        )
        fusion_prior = depth_corrected_prior

        feat_tokens = deep.flatten(2).transpose(1, 2)
        slots, slot_attention = self.slot_attention(feat_tokens)
        object_feat = torch.bmm(slot_attention.transpose(1, 2), slots)
        object_feat = object_feat.transpose(1, 2).reshape_as(deep)
        deep = deep + torch.tanh(self.slot_gamma) * object_feat

        grid_y = torch.linspace(-1, 1, deep.shape[-2], device=x.device, dtype=x.dtype)
        grid_x = torch.linspace(-1, 1, deep.shape[-1], device=x.device, dtype=x.dtype)
        yy, xx = torch.meshgrid(grid_y, grid_x, indexing="ij")
        coords = torch.stack([xx, yy], dim=0).unsqueeze(0).expand(batch, -1, -1, -1)
        context = self.context(torch.cat([deep, coords, fusion_prior], dim=1))

        output = self.decoder(
            context=context,
            dino_shallow=shallow,
            details=details,
            slots=slots,
            prior=fusion_prior,
            target_size=(height, width),
        )
        output.update(
            {
                "attn_prior": prior,
                "fusion_prior": fusion_prior,
                "dino_deep_feat": frozen_deep,
                "dino_layer_features": list(raw_features),
                "slots": slots,
                "slot_attention": slot_attention,
                "native_cues": native_cues,
                "attention_heads": attention_heads,
                "depth_value": geometry["depth_value"],
                "depth_valid": geometry["depth_valid"],
                "depth_edge": geometry["depth_edge"],
                "depth_normal": geometry["depth_normal"],
                "depth_reliability": geometry["depth_reliability"],
                "depth_token_reliability": depth_token_reliability,
                "depth_token_features": depth_tokens,
                "depth_reconstruction": geometry["depth_reconstruction"],
                "depth_fusion_energy": geometry["depth_fusion_energy"],
                "depth_gate_mean": geometry["depth_gate_mean"],
                "geometry_mixer_gate": geometry_mixer_gate.mean(dim=(1, 2, 3)),
                "geometry_mixer_entropy": geometry_mixer_entropy.mean(dim=(1, 2, 3)),
                "depth_corrected_prior": depth_corrected_prior,
                "depth_prior_reliability": depth_prior_reliability,
                "depth_prior_residual": depth_prior_residual,
            }
        )
        return output

