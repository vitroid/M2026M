"""Compatibility shim re-exporting ``vdwp.channel.gcmc_3d``."""

from vdwp.channel.gcmc_3d import (  # noqa: F401
    GCMC3DResult,
    GCMC3DTIResult,
    gcmc_3d_ti_pressure,
    run_gcmc_3d,
)

__all__ = [
    "GCMC3DResult",
    "GCMC3DTIResult",
    "run_gcmc_3d",
    "gcmc_3d_ti_pressure",
]
