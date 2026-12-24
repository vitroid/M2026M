"""Compatibility shim re-exporting ``vdwp.channel.transfer_3d``."""

from vdwp.channel.transfer_3d import (  # noqa: F401
    Channel3DResult,
    solve_continuous_transfer_3d,
    solve_slab_transfer_3d,
)

__all__ = [
    "Channel3DResult",
    "solve_continuous_transfer_3d",
    "solve_slab_transfer_3d",
]
