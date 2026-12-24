"""Compatibility shim re-exporting ``vdwp.channel.gcmc_1d``."""

from vdwp.channel.gcmc_1d import (  # noqa: F401
    GCMCResult,
    GCMCTIResult,
    gcmc_ti_spreading_pressure,
    run_gcmc_1d,
)

__all__ = [
    "GCMCResult",
    "GCMCTIResult",
    "run_gcmc_1d",
    "gcmc_ti_spreading_pressure",
]
