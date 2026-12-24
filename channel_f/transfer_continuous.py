"""Compatibility shim re-exporting ``vdwp.channel.transfer_continuous``."""

from vdwp.channel.transfer_continuous import (  # noqa: F401
    ContinuousTransferResult,
    _exact_geom_tail_factor,
    solve_continuous_transfer,
)

__all__ = [
    "ContinuousTransferResult",
    "solve_continuous_transfer",
]
