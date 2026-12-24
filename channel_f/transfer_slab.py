"""Compatibility shim re-exporting ``vdwp.channel.transfer_slab``."""

from vdwp.channel.transfer_slab import (  # noqa: F401
    SlabTransferResult,
    solve_slab_transfer,
)

__all__ = [
    "SlabTransferResult",
    "solve_slab_transfer",
]
