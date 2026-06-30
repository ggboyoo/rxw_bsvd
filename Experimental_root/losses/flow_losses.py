"""Flow-related losses for FWTS training."""

from __future__ import annotations

import torch
from torch import nn

from basicsr.utils.registry import LOSS_REGISTRY


@LOSS_REGISTRY.register()
class FlowTVLoss(nn.Module):
    """Spatial total variation on optical flow (no temporal TV)."""

    def __init__(self, loss_weight: float = 1.0, reduction: str = "mean") -> None:
        super().__init__()
        if reduction != "mean":
            raise ValueError(f"FlowTVLoss only supports reduction='mean', got {reduction!r}")
        self.loss_weight = float(loss_weight)
        self.reduction = reduction

    def forward(self, flow: torch.Tensor, **kwargs) -> torch.Tensor:
        if flow.dim() == 5:
            n, fm1, _, h, w = flow.shape
            flow = flow.reshape(n * fm1, 2, h, w)
        elif flow.dim() != 4 or flow.size(1) != 2:
            raise ValueError(f"FlowTVLoss expects [B,2,H,W] or [N,F-1,2,H,W], got {tuple(flow.shape)}")

        if flow.numel() == 0 or flow.size(-1) < 2 or flow.size(-2) < 2:
            return flow.new_tensor(0.0)

        loss_x = (flow[:, :, :, 1:] - flow[:, :, :, :-1]).abs().mean()
        loss_y = (flow[:, :, 1:, :] - flow[:, :, :-1, :]).abs().mean()
        return self.loss_weight * (loss_x + loss_y)


@LOSS_REGISTRY.register()
class FlowSupervisionLoss(nn.Module):
    """
    Supervise noisy-predicted flow with flow estimated on clean GT.

    ``pred_flow`` receives gradients (student); ``target_flow`` should be detached
    (teacher from clean patches).
    """

    def __init__(
        self,
        loss_weight: float = 1.0,
        loss_type: str = "l1",
        reduction: str = "mean",
    ) -> None:
        super().__init__()
        self.loss_weight = float(loss_weight)
        loss_type = str(loss_type).lower()
        if loss_type not in ("l1", "l2", "mse"):
            raise ValueError(f"FlowSupervisionLoss loss_type must be l1/l2/mse, got {loss_type!r}")
        self.loss_type = loss_type
        if reduction != "mean":
            raise ValueError(f"FlowSupervisionLoss only supports reduction='mean', got {reduction!r}")

    def forward(self, pred_flow: torch.Tensor, target_flow: torch.Tensor, **kwargs) -> torch.Tensor:
        if pred_flow.shape != target_flow.shape:
            raise ValueError(
                f"FlowSupervisionLoss shape mismatch: {tuple(pred_flow.shape)} vs "
                f"{tuple(target_flow.shape)}"
            )
        if pred_flow.numel() == 0:
            return pred_flow.new_tensor(0.0)

        if self.loss_type == "l1":
            loss = (pred_flow - target_flow).abs().mean()
        else:
            loss = ((pred_flow - target_flow) ** 2).mean()
        return self.loss_weight * loss
