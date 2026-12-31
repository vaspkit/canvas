"""Checkpoint identity for the native electric-field interaction layers."""

from .models import ScaleShiftMACE


class MACEField(ScaleShiftMACE):
    """Field-conditioned network restored with learned equivariant couplings."""
