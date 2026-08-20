"""
Quality-graded losses for UCOD.

The objective follows the transferable part of graded knowledge distillation:
- low-quality images use augmentation/teacher consistency instead of noisy masks;
- normal-quality images use confidence-weighted segmentation supervision;
- high-quality images receive full deep, boundary and regression supervision;
- pixel/image quality heads learn the online reliability estimates.

No bounding-box/background-region supervision is used.
"""
from __future__ import annotations

from typing import Dict, List, Mapping, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class UCODCrossLoss(nn.Module):
    def __init__(
        self,
        smooth_weight: float = 0.05,
        edge_weight: float = 0.25,
        aux_weight: float = 0.35,
        contrast_weight: float = 0.15,
        slot_ortho_weight: float = 0.05,
        trust_weight: float = 0.05,
        pixel_quality_weight: float = 0.10,
        image_quality_weight: float = 0.08,
        low_consistency_weight: float = 0.75,
        high_regression_weight: float = 0.25,
        confidence_floor: float = 0.15,
        depth_reconstruction_weight: float = 0.06,
        depth_smooth_weight: float = 0.04,
        depth_boundary_weight: float = 0.08,
        depth_relation_weight: float = 0.08,
        depth_correction_weight: float = 0.02,
    ) -> None:
        super().__init__()
        self.smooth_weight = smooth_weight
        self.edge_weight = edge_weight
        self.aux_weight = aux_weight
        self.contrast_weight = contrast_weight
        self.slot_ortho_weight = slot_ortho_weight
        self.trust_weight = trust_weight
        self.pixel_quality_weight = pixel_quality_weight
        self.image_quality_weight = image_quality_weight
        self.low_consistency_weight = low_consistency_weight
        self.high_regression_weight = high_regression_weight
        self.confidence_floor = confidence_floor
        self.depth_reconstruction_weight = depth_reconstruction_weight
        self.depth_smooth_weight = depth_smooth_weight
        self.depth_boundary_weight = depth_boundary_weight
        self.depth_relation_weight = depth_relation_weight
        self.depth_correction_weight = depth_correction_weight

    @staticmethod
    def _resize_like(x: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
        if x.shape[-2:] == ref.shape[-2:]:
            return x
        return F.interpolate(x, size=ref.shape[-2:], mode="bilinear", align_corners=False)

    @staticmethod
    def _boundary_target(mask: torch.Tensor, kernel_size: int = 5) -> torch.Tensor:
        pad = kernel_size // 2
        dilation = F.max_pool2d(mask, kernel_size, stride=1, padding=pad)
        erosion = -F.max_pool2d(-mask, kernel_size, stride=1, padding=pad)
        return (dilation - erosion).clamp(0.0, 1.0)

    @staticmethod
    def _masked_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        mask = mask.to(dtype=values.dtype)
        return (values * mask).sum() / mask.sum().clamp_min(1.0)

    @staticmethod
    def _weighted_spatial_mean(
        values: torch.Tensor, weight: torch.Tensor
    ) -> torch.Tensor:
        return (values * weight).sum(dim=(1, 2, 3)) / (
            weight.sum(dim=(1, 2, 3)) + 1e-6
        )

    @staticmethod
    def _balanced_bce_per_sample(
        logits: torch.Tensor,
        target: torch.Tensor,
        weight: torch.Tensor,
    ) -> torch.Tensor:
        target = target.clamp(0.0, 1.0)
        weight = weight.clamp_min(0.0)
        reduce_dims = (2, 3)
        fg = (target * weight).sum(dim=reduce_dims, keepdim=True)
        bg = ((1.0 - target) * weight).sum(dim=reduce_dims, keepdim=True)
        total = fg + bg + 1e-6
        pos_scale = (bg / total).detach()
        neg_scale = (fg / total).detach()
        loss = -(
            pos_scale * target * F.logsigmoid(logits)
            + neg_scale * (1.0 - target) * F.logsigmoid(-logits)
        )
        return UCODCrossLoss._weighted_spatial_mean(loss, weight)

    @staticmethod
    def _soft_dice_per_sample(
        logits: torch.Tensor,
        target: torch.Tensor,
        weight: torch.Tensor,
    ) -> torch.Tensor:
        pred = torch.sigmoid(logits)
        inter = (pred * target * weight).sum(dim=(2, 3))
        denom = ((pred + target) * weight).sum(dim=(2, 3))
        return (1.0 - (2.0 * inter + 1.0) / (denom + 1.0)).mean(dim=1)

    @staticmethod
    def _soft_iou_per_sample(
        logits: torch.Tensor,
        target: torch.Tensor,
        weight: torch.Tensor,
    ) -> torch.Tensor:
        pred = torch.sigmoid(logits)
        inter = (pred * target * weight).sum(dim=(2, 3))
        union = ((pred + target - pred * target) * weight).sum(dim=(2, 3))
        return (1.0 - (inter + 1.0) / (union + 1.0)).mean(dim=1)

    def segmentation_loss_per_sample(
        self,
        logits: torch.Tensor,
        target: torch.Tensor,
        confidence: torch.Tensor,
    ) -> torch.Tensor:
        target = self._resize_like(target, logits).detach().clamp(0.0, 1.0)
        confidence = self._resize_like(confidence, logits).detach().clamp(0.0, 1.0)

        # Keep uncertain pixels at a small floor while emphasizing transition regions.
        local_mean = F.avg_pool2d(target, kernel_size=31, stride=1, padding=15)
        structure = 1.0 + 4.0 * torch.abs(local_mean - target)
        weight = (
            self.confidence_floor
            + (1.0 - self.confidence_floor) * confidence
        ) * structure

        bce = self._balanced_bce_per_sample(logits, target, weight)
        dice = self._soft_dice_per_sample(logits, target, weight)
        iou = self._soft_iou_per_sample(logits, target, weight)
        return bce + 0.6 * dice + 0.4 * iou

    @staticmethod
    def edge_aware_smooth_per_sample(
        logits: torch.Tensor, images: torch.Tensor
    ) -> torch.Tensor:
        pred = torch.sigmoid(logits)
        dx_pred = torch.abs(pred[..., 1:] - pred[..., :-1])
        dy_pred = torch.abs(pred[..., 1:, :] - pred[..., :-1, :])
        dx_img = torch.mean(
            torch.abs(images[..., 1:] - images[..., :-1]), dim=1, keepdim=True
        )
        dy_img = torch.mean(
            torch.abs(images[..., 1:, :] - images[..., :-1, :]), dim=1, keepdim=True
        )
        wx = torch.exp(-8.0 * dx_img)
        wy = torch.exp(-8.0 * dy_img)
        return (dx_pred * wx).mean(dim=(1, 2, 3)) + (
            dy_pred * wy
        ).mean(dim=(1, 2, 3))

    def edge_loss_per_sample(
        self,
        edge_logits: torch.Tensor,
        target_mask: torch.Tensor,
        confidence: torch.Tensor,
    ) -> torch.Tensor:
        target = self._resize_like(target_mask, edge_logits).detach()
        conf = self._resize_like(confidence, edge_logits).detach()
        edge = self._boundary_target(target)
        edge_conf = F.max_pool2d(conf, kernel_size=5, stride=1, padding=2)
        weight = 0.25 + 0.75 * edge_conf
        bce_map = F.binary_cross_entropy_with_logits(
            edge_logits, edge, reduction="none"
        )
        bce = self._weighted_spatial_mean(bce_map, weight)
        dice = self._soft_dice_per_sample(edge_logits, edge, weight)
        return bce + dice

    @staticmethod
    def prototype_contrastive_per_sample(
        features: torch.Tensor,
        pseudo_mask: torch.Tensor,
        confidence: torch.Tensor,
        margin: float = 0.2,
        temperature: float = 0.12,
    ) -> torch.Tensor:
        """Boundary-aware pixel-to-prototype contrast on reliable regions.

        The baseline only pushed the foreground and background means apart.  This
        version also classifies reliable pixels against both prototypes, with extra
        emphasis near the pseudo boundary where camouflage confusion is strongest.
        """
        target = F.interpolate(
            pseudo_mask.detach(),
            size=features.shape[-2:],
            mode="bilinear",
            align_corners=False,
        ).clamp(0.0, 1.0)
        conf = F.interpolate(
            confidence.detach(),
            size=features.shape[-2:],
            mode="bilinear",
            align_corners=False,
        ).clamp(0.0, 1.0)
        normalized = F.normalize(features, dim=1)

        fg_seed = (target >= 0.65).to(features.dtype) * conf
        bg_seed = (target <= 0.35).to(features.dtype) * conf
        fg_proto = F.normalize(
            (normalized * fg_seed).sum(dim=(2, 3))
            / (fg_seed.sum(dim=(2, 3)) + 1e-6),
            dim=1,
        )
        bg_proto = F.normalize(
            (normalized * bg_seed).sum(dim=(2, 3))
            / (bg_seed.sum(dim=(2, 3)) + 1e-6),
            dim=1,
        )

        fg_logit = (normalized * fg_proto[..., None, None]).sum(dim=1)
        bg_logit = (normalized * bg_proto[..., None, None]).sum(dim=1)
        class_logits = torch.stack([bg_logit, fg_logit], dim=1) / max(temperature, 1e-4)
        hard_target = (target[:, 0] >= 0.5).long()
        ce = F.cross_entropy(class_logits, hard_target, reduction="none").unsqueeze(1)

        reliable = ((target >= 0.65) | (target <= 0.35)).to(features.dtype)
        boundary = UCODCrossLoss._boundary_target((target >= 0.5).to(features.dtype), 3)
        weight = reliable * conf * (1.0 + 2.0 * boundary)
        pixel_loss = UCODCrossLoss._weighted_spatial_mean(ce, weight)

        prototype_similarity = F.cosine_similarity(fg_proto, bg_proto, dim=-1)
        separation = F.relu(prototype_similarity - margin)
        valid_proto = (fg_seed.sum(dim=(1, 2, 3)) > 1.0) & (
            bg_seed.sum(dim=(1, 2, 3)) > 1.0
        )
        return torch.where(valid_proto, pixel_loss + 0.25 * separation, separation)

    @staticmethod
    def slot_orthogonality_per_sample(slots: torch.Tensor) -> torch.Tensor:
        if slots.size(1) <= 1:
            return slots.new_zeros((slots.size(0),))
        normalized = F.normalize(slots, dim=-1)
        similarity = normalized @ normalized.transpose(1, 2)
        eye = torch.eye(
            slots.size(1), device=slots.device, dtype=slots.dtype
        ).unsqueeze(0)
        off_diag = similarity * (1.0 - eye)
        return off_diag.square().sum(dim=(1, 2)).div(
            slots.size(1) * (slots.size(1) - 1)
        )

    @staticmethod
    def prior_trust_per_sample(
        prior_trust_logits: torch.Tensor,
        prior: torch.Tensor,
        pseudo_mask: torch.Tensor,
    ) -> torch.Tensor:
        prior = F.interpolate(
            prior.detach(),
            size=prior_trust_logits.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        pseudo = F.interpolate(
            pseudo_mask.detach(),
            size=prior_trust_logits.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        trust_target = (1.0 - torch.abs(prior - pseudo)).clamp(0.0, 1.0)
        loss = F.binary_cross_entropy_with_logits(
            prior_trust_logits, trust_target, reduction="none"
        )
        return loss.mean(dim=(1, 2, 3))

    @staticmethod
    def consistency_per_sample(
        student_logits: torch.Tensor,
        teacher_probability: torch.Tensor,
        teacher_certainty: torch.Tensor,
    ) -> torch.Tensor:
        teacher_probability = F.interpolate(
            teacher_probability.detach(),
            size=student_logits.shape[-2:],
            mode="bilinear",
            align_corners=False,
        ).clamp(0.0, 1.0)
        teacher_certainty = F.interpolate(
            teacher_certainty.detach(),
            size=student_logits.shape[-2:],
            mode="bilinear",
            align_corners=False,
        ).clamp(0.0, 1.0)
        student_probability = torch.sigmoid(student_logits)
        weight = 0.10 + 0.90 * teacher_certainty
        l1 = torch.abs(student_probability - teacher_probability)
        mse = (student_probability - teacher_probability).square()
        return UCODCrossLoss._weighted_spatial_mean(l1 + mse, weight)

    @staticmethod
    def high_quality_regression_per_sample(
        logits: torch.Tensor,
        target: torch.Tensor,
        confidence: torch.Tensor,
    ) -> torch.Tensor:
        target = F.interpolate(
            target.detach(), size=logits.shape[-2:], mode="bilinear", align_corners=False
        ).clamp(0.0, 1.0)
        confidence = F.interpolate(
            confidence.detach(),
            size=logits.shape[-2:],
            mode="bilinear",
            align_corners=False,
        ).clamp(0.0, 1.0)
        probability = torch.sigmoid(logits)
        weight = 0.25 + 0.75 * confidence
        value = torch.abs(probability - target) + (probability - target).square()
        return UCODCrossLoss._weighted_spatial_mean(value, weight)

    @staticmethod
    def pixel_quality_per_sample(
        logits: torch.Tensor, target: torch.Tensor
    ) -> torch.Tensor:
        target = F.interpolate(
            target.detach(), size=logits.shape[-2:], mode="bilinear", align_corners=False
        ).clamp(0.0, 1.0)
        loss = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
        # Give more influence to decisive reliability targets without discarding middling pixels.
        weight = 0.5 + torch.abs(target - 0.5)
        return UCODCrossLoss._weighted_spatial_mean(loss, weight)

    @staticmethod
    def _split_depth(depths: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        target = depths[:, :1].float().clamp(0.0, 1.0)
        if depths.size(1) >= 2:
            valid = (depths[:, 1:2] > 0.5).to(target.dtype)
        else:
            valid = torch.isfinite(target).to(target.dtype)
        target = torch.nan_to_num(target, nan=0.0, posinf=0.0, neginf=0.0) * valid
        return target, valid

    @classmethod
    def depth_reconstruction_per_sample(
        cls, prediction: torch.Tensor, depths: torch.Tensor, geometry_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        target, valid = cls._split_depth(depths)
        if target.shape[-2:] != prediction.shape[-2:]:
            target = F.interpolate(target, size=prediction.shape[-2:], mode="bilinear", align_corners=False)
            valid = F.interpolate(valid, size=prediction.shape[-2:], mode="nearest")
        if isinstance(geometry_mask, torch.Tensor):
            mask = geometry_mask.float()
            if mask.shape[-2:] != prediction.shape[-2:]:
                mask = F.interpolate(mask, size=prediction.shape[-2:], mode="nearest")
            valid = valid * mask.clamp(0.0, 1.0)
        prediction = prediction.float().clamp(0.0, 1.0)
        error = F.smooth_l1_loss(prediction, target, reduction="none", beta=0.05)
        value_loss = cls._weighted_spatial_mean(error, valid)

        pred_dx = prediction[..., 1:] - prediction[..., :-1]
        pred_dy = prediction[..., 1:, :] - prediction[..., :-1, :]
        tgt_dx = target[..., 1:] - target[..., :-1]
        tgt_dy = target[..., 1:, :] - target[..., :-1, :]
        valid_x = valid[..., 1:] * valid[..., :-1]
        valid_y = valid[..., 1:, :] * valid[..., :-1, :]
        grad_x = F.smooth_l1_loss(pred_dx, tgt_dx, reduction="none", beta=0.03)
        grad_y = F.smooth_l1_loss(pred_dy, tgt_dy, reduction="none", beta=0.03)
        grad_x = (grad_x * valid_x).sum(dim=(1, 2, 3)) / valid_x.sum(dim=(1, 2, 3)).clamp_min(1.0)
        grad_y = (grad_y * valid_y).sum(dim=(1, 2, 3)) / valid_y.sum(dim=(1, 2, 3)).clamp_min(1.0)
        return value_loss + 0.5 * (grad_x + grad_y)

    @classmethod
    def depth_aware_smooth_per_sample(
        cls, logits: torch.Tensor, depths: torch.Tensor, geometry_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        depth, valid = cls._split_depth(depths)
        if depth.shape[-2:] != logits.shape[-2:]:
            depth = F.interpolate(depth, size=logits.shape[-2:], mode="bilinear", align_corners=False)
            valid = F.interpolate(valid, size=logits.shape[-2:], mode="nearest")
        if isinstance(geometry_mask, torch.Tensor):
            mask = geometry_mask.float()
            if mask.shape[-2:] != logits.shape[-2:]:
                mask = F.interpolate(mask, size=logits.shape[-2:], mode="nearest")
            valid = valid * mask.clamp(0.0, 1.0)
        pred = torch.sigmoid(logits)
        dx_pred = torch.abs(pred[..., 1:] - pred[..., :-1])
        dy_pred = torch.abs(pred[..., 1:, :] - pred[..., :-1, :])
        dx_depth = torch.abs(depth[..., 1:] - depth[..., :-1])
        dy_depth = torch.abs(depth[..., 1:, :] - depth[..., :-1, :])
        valid_x = valid[..., 1:] * valid[..., :-1]
        valid_y = valid[..., 1:, :] * valid[..., :-1, :]
        wx = torch.exp(-12.0 * dx_depth) * valid_x
        wy = torch.exp(-12.0 * dy_depth) * valid_y
        loss_x = (dx_pred * wx).sum(dim=(1, 2, 3)) / wx.sum(dim=(1, 2, 3)).clamp_min(1.0)
        loss_y = (dy_pred * wy).sum(dim=(1, 2, 3)) / wy.sum(dim=(1, 2, 3)).clamp_min(1.0)
        return loss_x + loss_y

    @classmethod
    def depth_boundary_alignment_per_sample(
        cls,
        logits: torch.Tensor,
        target_mask: torch.Tensor,
        confidence: torch.Tensor,
        depths: torch.Tensor,
        geometry_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Use reliable depth discontinuities as *candidate* boundaries.

        Depth edges are never treated as unconditional object boundaries. They
        are activated near pseudo boundaries or where the pseudo label is
        uncertain, which reduces false positives from background geometry.
        """
        depth, valid = cls._split_depth(depths)
        size = logits.shape[-2:]
        if depth.shape[-2:] != size:
            weighted = F.interpolate(depth * valid, size=size, mode="bilinear", align_corners=False)
            mass = F.interpolate(valid, size=size, mode="bilinear", align_corners=False)
            depth = weighted / mass.clamp_min(1e-6)
            valid = (mass >= 0.50).to(depth.dtype)
            depth = depth * valid
        target = cls._resize_like(target_mask, logits).detach().clamp(0.0, 1.0)
        conf = cls._resize_like(confidence, logits).detach().clamp(0.0, 1.0)
        if isinstance(geometry_mask, torch.Tensor):
            mask = geometry_mask.float()
            if mask.shape[-2:] != size:
                mask = F.interpolate(mask, size=size, mode="nearest")
            valid = valid * mask.clamp(0.0, 1.0)
        pred = torch.sigmoid(logits)

        pred_dx = F.pad((pred[..., 1:] - pred[..., :-1]).abs(), (0, 1, 0, 0))
        pred_dy = F.pad((pred[..., 1:, :] - pred[..., :-1, :]).abs(), (0, 0, 0, 1))
        pred_edge = torch.sqrt(pred_dx.square() + pred_dy.square() + 1e-8).clamp(0.0, 1.0)
        depth_dx = F.pad((depth[..., 1:] - depth[..., :-1]).abs(), (0, 1, 0, 0))
        depth_dy = F.pad((depth[..., 1:, :] - depth[..., :-1, :]).abs(), (0, 0, 0, 1))
        depth_edge = torch.sqrt(depth_dx.square() + depth_dy.square() + 1e-8) * valid
        scale = torch.quantile(depth_edge.flatten(1), 0.90, dim=1).view(-1, 1, 1, 1).clamp_min(0.03)
        depth_edge = (depth_edge / scale).clamp(0.0, 1.0)

        pseudo_edge = cls._boundary_target((target >= 0.5).to(target.dtype), 3)
        uncertainty = (1.0 - conf).clamp(0.0, 1.0)
        candidate = torch.maximum(pseudo_edge, 0.75 * depth_edge * uncertainty)
        support = valid * (0.25 + 0.75 * torch.maximum(pseudo_edge, uncertainty))
        error = F.smooth_l1_loss(pred_edge, candidate, reduction="none", beta=0.05)
        return cls._weighted_spatial_mean(error, support)

    @classmethod
    def depth_relation_per_sample(
        cls,
        features: torch.Tensor,
        depths: torch.Tensor,
        reliability: Optional[torch.Tensor] = None,
        temperature: float = 0.08,
    ) -> torch.Tensor:
        """Match local feature affinity to local surface continuity.

        This teaches the geometry encoder relations rather than just pointwise
        depth values.  Only valid/reliable neighbouring pairs contribute.
        """
        depth, valid = cls._split_depth(depths)
        size = features.shape[-2:]
        if depth.shape[-2:] != size:
            weighted = F.interpolate(depth * valid, size=size, mode="bilinear", align_corners=False)
            mass = F.interpolate(valid, size=size, mode="bilinear", align_corners=False)
            depth = weighted / mass.clamp_min(1e-6)
            valid = (mass >= 0.50).to(depth.dtype)
            depth = depth * valid
        if isinstance(reliability, torch.Tensor):
            rel = reliability.float()
            if rel.shape[-2:] != size:
                rel = F.interpolate(rel, size=size, mode="bilinear", align_corners=False)
            valid = valid * rel.clamp(0.0, 1.0)

        feat = F.normalize(features.float(), dim=1)
        sim_x = (feat[..., 1:] * feat[..., :-1]).sum(dim=1, keepdim=True)
        sim_y = (feat[..., 1:, :] * feat[..., :-1, :]).sum(dim=1, keepdim=True)
        prob_x = (0.5 + 0.5 * sim_x).clamp(0.0, 1.0)
        prob_y = (0.5 + 0.5 * sim_y).clamp(0.0, 1.0)
        dz_x = torch.abs(depth[..., 1:] - depth[..., :-1])
        dz_y = torch.abs(depth[..., 1:, :] - depth[..., :-1, :])
        target_x = torch.exp(-dz_x / max(float(temperature), 1e-4))
        target_y = torch.exp(-dz_y / max(float(temperature), 1e-4))
        weight_x = valid[..., 1:] * valid[..., :-1]
        weight_y = valid[..., 1:, :] * valid[..., :-1, :]
        loss_x = F.smooth_l1_loss(prob_x, target_x, reduction="none", beta=0.05)
        loss_y = F.smooth_l1_loss(prob_y, target_y, reduction="none", beta=0.05)
        loss_x = (loss_x * weight_x).sum(dim=(1, 2, 3)) / weight_x.sum(dim=(1, 2, 3)).clamp_min(1.0)
        loss_y = (loss_y * weight_y).sum(dim=(1, 2, 3)) / weight_y.sum(dim=(1, 2, 3)).clamp_min(1.0)
        return loss_x + loss_y

    @staticmethod
    def depth_correction_regularization_per_sample(
        residual: torch.Tensor, confidence: torch.Tensor
    ) -> torch.Tensor:
        conf = confidence.detach().float()
        if conf.shape[-2:] != residual.shape[-2:]:
            conf = F.interpolate(conf, size=residual.shape[-2:], mode="bilinear", align_corners=False)
        # Corrections are cheap in uncertain regions and expensive where the
        # pseudo label is already reliable.
        weight = 0.20 + 0.80 * conf.clamp(0.0, 1.0)
        return (residual.float().abs() * weight).mean(dim=(1, 2, 3))

    def forward(
        self,
        outputs: Mapping[str, torch.Tensor | List[torch.Tensor]],
        target_mask: torch.Tensor,
        confidence: torch.Tensor,
        quality_grades: torch.Tensor,
        image_quality_scores: torch.Tensor,
        pixel_quality_target: torch.Tensor,
        teacher_probability: torch.Tensor,
        teacher_certainty: torch.Tensor,
        images: torch.Tensor,
        depths: Optional[torch.Tensor] = None,
        advanced_weight: float = 0.0,
    ) -> Dict[str, torch.Tensor]:
        logits = outputs["mask"]
        assert isinstance(logits, torch.Tensor)
        batch = logits.size(0)

        quality_grades = quality_grades.detach().long().view(batch)
        image_quality_scores = image_quality_scores.detach().float().view(batch).clamp(0.0, 1.0)
        low_mask = (quality_grades == 0).to(logits.dtype)
        normal_mask = (quality_grades == 1).to(logits.dtype)
        high_mask = (quality_grades == 2).to(logits.dtype)
        supervised_mask = normal_mask + high_mask

        seg_ps = self.segmentation_loss_per_sample(logits, target_mask, confidence)

        aux_ps = logits.new_zeros((batch,))
        aux_masks = outputs.get("aux_masks", [])
        if isinstance(aux_masks, list) and aux_masks:
            aux_ps = torch.stack(
                [
                    self.segmentation_loss_per_sample(
                        aux_logit, target_mask, confidence
                    )
                    for aux_logit in aux_masks
                ],
                dim=0,
            ).mean(dim=0)

        edge_logits = outputs["edge_logits"]
        assert isinstance(edge_logits, torch.Tensor)
        edge_ps = self.edge_loss_per_sample(edge_logits, target_mask, confidence)
        smooth_ps = self.edge_aware_smooth_per_sample(logits, images)
        consistency_ps = self.consistency_per_sample(
            logits, teacher_probability, teacher_certainty
        )
        high_reg_ps = self.high_quality_regression_per_sample(
            logits, target_mask, confidence
        )

        # Graded image-level distillation. High-quality samples receive the
        # strongest objective, normal samples use standard pseudo supervision,
        # and low-quality samples avoid pseudo-mask supervision entirely.
        normal_loss_ps = (
            seg_ps
            + 0.50 * self.aux_weight * aux_ps
            + 0.50 * self.edge_weight * edge_ps
            + self.smooth_weight * smooth_ps
        )
        high_loss_ps = (
            seg_ps
            + self.aux_weight * aux_ps
            + self.edge_weight * edge_ps
            + self.smooth_weight * smooth_ps
            + self.high_regression_weight * high_reg_ps
        )
        low_loss_ps = (
            self.low_consistency_weight * consistency_ps
            + 0.50 * self.smooth_weight * smooth_ps
        )
        sample_strength = 0.75 + 0.50 * image_quality_scores
        graded_ps = (
            low_mask * low_loss_ps
            + normal_mask * normal_loss_ps * sample_strength
            + high_mask * high_loss_ps * sample_strength
        )
        graded = graded_ps.mean()

        contrast_ps = logits.new_zeros((batch,))
        slot_ps = logits.new_zeros((batch,))
        if advanced_weight > 0.0:
            dense_features = outputs.get("dense_features")
            if isinstance(dense_features, torch.Tensor):
                contrast_ps = self.prototype_contrastive_per_sample(
                    dense_features, target_mask, confidence
                )
            slots = outputs.get("slots")
            if isinstance(slots, torch.Tensor):
                slot_ps = self.slot_orthogonality_per_sample(slots)

        # Advanced losses are concentrated on high-quality examples, with a small
        # contribution from normal-quality examples.
        advanced_mask = high_mask + 0.25 * normal_mask
        contrast = self._masked_mean(contrast_ps, advanced_mask)
        slot = self._masked_mean(slot_ps, advanced_mask)

        trust_ps = logits.new_zeros((batch,))
        trust_logits = outputs.get("prior_trust_logits")
        attn_prior = outputs.get("attn_prior")
        if isinstance(trust_logits, torch.Tensor) and isinstance(attn_prior, torch.Tensor):
            trust_ps = self.prior_trust_per_sample(
                trust_logits, attn_prior, target_mask
            )
        trust = self._masked_mean(trust_ps, supervised_mask)

        pixel_quality = logits.new_zeros(())
        pixel_quality_logits = outputs.get("pixel_quality_logits")
        if isinstance(pixel_quality_logits, torch.Tensor):
            pixel_quality = self.pixel_quality_per_sample(
                pixel_quality_logits, pixel_quality_target
            ).mean()

        image_quality = logits.new_zeros(())
        image_quality_logits = outputs.get("image_quality_logits")
        if isinstance(image_quality_logits, torch.Tensor):
            image_quality = F.cross_entropy(
                image_quality_logits,
                quality_grades,
                label_smoothing=0.05,
            )

        depth_reconstruction = logits.new_zeros(())
        depth_smooth = logits.new_zeros(())
        depth_boundary = logits.new_zeros(())
        depth_relation = logits.new_zeros(())
        depth_correction = logits.new_zeros(())
        if isinstance(depths, torch.Tensor):
            depth_prediction = outputs.get("depth_reconstruction")
            if isinstance(depth_prediction, torch.Tensor):
                depth_reconstruction = self.depth_reconstruction_per_sample(
                    depth_prediction, depths, None
                ).mean()
            depth_smooth = self.depth_aware_smooth_per_sample(logits, depths, None).mean()
            depth_boundary = self.depth_boundary_alignment_per_sample(
                logits, target_mask, confidence, depths, None
            ).mean()
            depth_feature = outputs.get("depth_token_features")
            depth_reliability = outputs.get("depth_token_reliability")
            if isinstance(depth_feature, torch.Tensor):
                depth_relation = self.depth_relation_per_sample(
                    depth_feature,
                    depths,
                    depth_reliability if isinstance(depth_reliability, torch.Tensor) else None,
                ).mean()
        depth_residual = outputs.get("depth_prior_residual")
        if isinstance(depth_residual, torch.Tensor):
            depth_correction = self.depth_correction_regularization_per_sample(
                depth_residual, confidence
            ).mean()

        total = (
            graded
            + advanced_weight * self.contrast_weight * contrast
            + advanced_weight * self.slot_ortho_weight * slot
            + self.trust_weight * trust
            + self.pixel_quality_weight * pixel_quality
            + self.image_quality_weight * image_quality
            + self.depth_reconstruction_weight * depth_reconstruction
            + self.depth_smooth_weight * depth_smooth
            + self.depth_boundary_weight * depth_boundary
            + self.depth_relation_weight * depth_relation
            + self.depth_correction_weight * depth_correction
        )

        return {
            "total": total,
            "graded": graded,
            "seg": self._masked_mean(seg_ps, supervised_mask),
            "aux": self._masked_mean(aux_ps, supervised_mask),
            "edge": self._masked_mean(edge_ps, supervised_mask),
            "smooth": smooth_ps.mean(),
            "consistency": self._masked_mean(consistency_ps, low_mask),
            "high_reg": self._masked_mean(high_reg_ps, high_mask),
            "contrast": contrast,
            "slot": slot,
            "trust": trust,
            "pixel_quality": pixel_quality,
            "image_quality": image_quality,
            "depth_reconstruction": depth_reconstruction,
            "depth_smooth": depth_smooth,
            "depth_boundary": depth_boundary,
            "depth_relation": depth_relation,
            "depth_correction": depth_correction,
        }
