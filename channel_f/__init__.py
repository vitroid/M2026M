"""channel_f: Classical 1D/quasi-1D channel occupancy free-energy solvers.

Provides two independent transfer-matrix formulations (Method A continuous
grand-isobaric transfer operator and Method B pruned micro-slice transfer
matrix) plus independent periodic 1D and 3D GCMC + TI references.
"""

from channel_f.gcmc_1d import (
    GCMCResult,
    GCMCTIResult,
    gcmc_ti_spreading_pressure,
    run_gcmc_1d,
)
from channel_f.gcmc_3d import (
    GCMC3DResult,
    GCMC3DTIResult,
    gcmc_3d_ti_pressure,
    run_gcmc_3d,
)
from channel_f.ice17_host import (
    H2_MICHELS_EPS_K,
    H2_MICHELS_EPS_KJ,
    H2_MICHELS_SIGMA,
    TIP4PICE_EPSILON_OO,
    TIP4PICE_SIGMA_OO,
    ChannelLattice,
    ChannelPotentialField,
    TransverseSlice,
    build_channel_potential_field,
    build_fine_transverse_slices,
    coarsen_transverse_slice,
    exact_henry_integral_per_pitch,
    fugacity_mpa_to_z3d,
    lb_water_guest,
    make_c0te_lattice,
    make_ice17_exp_lattice,
    scale_lattice,
    verify_screw_symmetry,
)
from channel_f.potentials import (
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
from channel_f.transfer_3d import (
    Channel3DResult,
    solve_continuous_transfer_3d,
    solve_slab_transfer_3d,
)
from channel_f.transfer_continuous import (
    ContinuousTransferResult,
    solve_continuous_transfer,
)
from channel_f.transfer_slab import (
    SlabTransferResult,
    solve_slab_transfer,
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
    "ContinuousTransferResult",
    "solve_continuous_transfer",
    "SlabTransferResult",
    "solve_slab_transfer",
    "GCMCResult",
    "GCMCTIResult",
    "run_gcmc_1d",
    "gcmc_ti_spreading_pressure",
    "TIP4PICE_SIGMA_OO",
    "TIP4PICE_EPSILON_OO",
    "H2_MICHELS_SIGMA",
    "H2_MICHELS_EPS_K",
    "H2_MICHELS_EPS_KJ",
    "ChannelLattice",
    "ChannelPotentialField",
    "TransverseSlice",
    "lb_water_guest",
    "fugacity_mpa_to_z3d",
    "make_c0te_lattice",
    "make_ice17_exp_lattice",
    "scale_lattice",
    "verify_screw_symmetry",
    "build_channel_potential_field",
    "build_fine_transverse_slices",
    "coarsen_transverse_slice",
    "exact_henry_integral_per_pitch",
    "Channel3DResult",
    "solve_continuous_transfer_3d",
    "solve_slab_transfer_3d",
    "GCMC3DResult",
    "GCMC3DTIResult",
    "run_gcmc_3d",
    "gcmc_3d_ti_pressure",
]
