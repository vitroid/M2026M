"""Compatibility shim re-exporting ``vdwp.channel.potentials``."""

from vdwp.channel.potentials import (  # noqa: F401
    R_KJ_MOL_K,
    ConstantPotential,
    CosinePotential,
    ExternalPotential,
    HardRodPotential,
    IdealPairPotential,
    PairPotential,
    TruncatedShiftedLJ,
    WCAPotential,
    exact_ideal_gas_1d,
    exact_periodic_ideal_1d,
    exact_tonks_1d,
)

__all__ = [
    "R_KJ_MOL_K",
    "ExternalPotential",
    "ConstantPotential",
    "CosinePotential",
    "PairPotential",
    "IdealPairPotential",
    "HardRodPotential",
    "TruncatedShiftedLJ",
    "WCAPotential",
    "exact_ideal_gas_1d",
    "exact_tonks_1d",
    "exact_periodic_ideal_1d",
]
