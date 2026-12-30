"""SSDFNet loss and epoch-dependent weights used in the study."""

from .hybrid_loss import HybridPaperLoss

__all__ = ["HybridPaperLoss", "study_loss"]


def study_loss(epoch: int) -> HybridPaperLoss:
    """Build the joint loss for a one-based training epoch."""
    if isinstance(epoch, bool) or not isinstance(epoch, int) or epoch < 1:
        raise ValueError("epoch must be a positive integer, starting at 1")

    def ramp(start: int) -> float:
        return min(1.0, max(0.0, (epoch - start) / 5.0))

    return HybridPaperLoss(
        max_pos_weight=2.5,
        deep_supervision_weight=0.25 * ramp(20),
        uncertainty_weight=0.05 * ramp(30),
    )
