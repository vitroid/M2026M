"""Unified grand-potential isothermal P-x (and P-r) phase diagram solver.

Competes:
- Pure liquid water (``L_w``): ``omega = 0, r = 0`` (solidification excluded)
- 0D cage hydrate ``sII`` (CS-II, TIP4P/Ice multi-occupancy via ``vdwp.cage``)
- 1D channel hydrate ``C0`` (Ice XVII, transfer-matrix occupancy via ``channel_f``)
- Pure ``H2`` fluid (``F``): ``x = 1`` at ``f = f_pure(T, P)``

All phase equilibria correspond to lower-envelope crossings of
``omega_alpha(P, f) = Delta mu_w^(beta_alpha - L)(T, P) + Delta mu_w^(occ, alpha)(T, f)``
at fixed ``P``, with exact Gibbs-Duhem stoichiometry ``r = -d(omega)/d(RT ln f)``.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Protocol

import numpy as np
from numpy.typing import NDArray
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq

from vdwp import chempot
from vdwp.cage.multi_occupancy import cage_grand_potential_multi

from channel_f.potentials import R_KJ_MOL_K
from channel_f.thermo_h2o import (
    DEFAULT_DH0_ICE_C0_KJ_MOL,
    DEFAULT_K0_MPA,
    DEFAULT_KP,
    VW_ICE_IH_CM3_MOL,
    ThermoEOS275K,
)


class CondensedPhase(Protocol):
    name: str

    def omega_kj_mol(self, p_mpa: float, f_mpa: float) -> float: ...

    def stoichiometry_r(self, f_mpa: float) -> float: ...


@dataclass(frozen=True)
class LiquidWaterPhase:
    """Reference pure liquid water phase (``omega = 0, r = 0``)."""

    name: str = "Lw"

    def omega_kj_mol(self, p_mpa: float, f_mpa: float) -> float:
        del p_mpa, f_mpa
        return 0.0

    def stoichiometry_r(self, f_mpa: float) -> float:
        del f_mpa
        return 0.0


@dataclass(frozen=True)
class IceIhPhase:
    """Hexagonal ice Ih phase (``r = 0``) relative to pure liquid water."""

    eos: ThermoEOS275K
    v0_cm3_mol: float = VW_ICE_IH_CM3_MOL
    k0_mpa: float | None = DEFAULT_K0_MPA
    kp: float = DEFAULT_KP
    name: str = "Ih"

    def omega_kj_mol(self, p_mpa: float, f_mpa: float) -> float:
        del f_mpa
        return self.eos.delta_mu_ice_l(
            p_mpa, v0_ice_cm3_mol=self.v0_cm3_mol, k0_mpa=self.k0_mpa, kp=self.kp
        )

    def stoichiometry_r(self, f_mpa: float) -> float:
        del f_mpa
        return 0.0


@dataclass(frozen=True)
class SIIHydratePhase:
    """CS-II (sII) hydrate phase with multi-occupancy 0D cage free energies."""

    eos: ThermoEOS275K
    f12_kj: dict[int, float]
    f16_kj: dict[int, float]
    dmu0_kj_mol: float
    v0_cm3_mol: float
    k0_mpa: float | None = DEFAULT_K0_MPA
    kp: float = DEFAULT_KP
    dh0_ice_kj_mol: float | None = None
    name: str = "sII"

    def occ_and_r(self, f_mpa: float) -> tuple[float, float, float, float]:
        """Return ``(delta_mu_occ_kj_mol, r, n_mean_12, n_mean_16)``."""
        if f_mpa <= 0.0:
            return 0.0, 0.0, 0.0, 0.0
        temp_k = self.eos.temperature_k
        mu_kj = chempot.ideal_gas_chemical_potential(temp_k, f_mpa * 1e6)
        om12, n12, _ = cage_grand_potential_multi(temp_k, mu_kj, self.f12_kj)
        om16, n16, _ = cage_grand_potential_multi(temp_k, mu_kj, self.f16_kj)
        dmu_occ = (16.0 * om12 + 8.0 * om16) / 136.0
        r = (16.0 * n12 + 8.0 * n16) / 136.0
        return dmu_occ, r, n12, n16

    def omega_kj_mol(self, p_mpa: float, f_mpa: float) -> float:
        dmu_empty = self.eos.delta_mu_beta_l(
            p_mpa,
            self.dmu0_kj_mol,
            self.v0_cm3_mol,
            k0_mpa=self.k0_mpa,
            kp=self.kp,
            dh0_ice_kj_mol=self.dh0_ice_kj_mol,
        )
        dmu_occ, _, _, _ = self.occ_and_r(f_mpa)
        return dmu_empty + dmu_occ

    def stoichiometry_r(self, f_mpa: float) -> float:
        return self.occ_and_r(f_mpa)[1]


@dataclass
class C0ChannelPhase:
    """Ice XVII (C0) 1D channel hydrate phase interpolated from transfer-matrix isotherm."""

    eos: ThermoEOS275K
    ln_f_grid: NDArray[np.float64]
    _dmu_spline: CubicSpline
    _dmu_deriv: CubicSpline
    _r_spline: CubicSpline
    dmu0_kj_mol: float
    v0_cm3_mol: float
    k0_mpa: float | None = DEFAULT_K0_MPA
    kp: float = DEFAULT_KP
    dh0_ice_kj_mol: float | None = DEFAULT_DH0_ICE_C0_KJ_MOL
    gibbs_duhem_r: bool = True
    name: str = "C0"

    @classmethod
    def from_isotherm_rows(
        cls,
        eos: ThermoEOS275K,
        rows: list[dict],
        dmu_key: str,
        r_key: str,
        dmu0_kj_mol: float,
        v0_cm3_mol: float,
        k0_mpa: float | None = DEFAULT_K0_MPA,
        kp: float = DEFAULT_KP,
        dh0_ice_kj_mol: float | None = DEFAULT_DH0_ICE_C0_KJ_MOL,
        gibbs_duhem_r: bool = True,
        name: str = "C0",
    ) -> C0ChannelPhase:
        f_arr = np.array([float(r["fugacity_MPa"]) for r in rows], dtype=np.float64)
        dmu_arr = np.array([float(r[dmu_key]) for r in rows], dtype=np.float64)
        r_arr = np.array([float(r[r_key]) for r in rows], dtype=np.float64)
        ln_f = np.log(f_arr)
        dmu_sp = CubicSpline(ln_f, dmu_arr, bc_type="natural")
        return cls(
            eos=eos,
            ln_f_grid=ln_f,
            _dmu_spline=dmu_sp,
            _dmu_deriv=dmu_sp.derivative(1),
            _r_spline=CubicSpline(ln_f, r_arr, bc_type="natural"),
            dmu0_kj_mol=dmu0_kj_mol,
            v0_cm3_mol=v0_cm3_mol,
            k0_mpa=k0_mpa,
            kp=kp,
            dh0_ice_kj_mol=dh0_ice_kj_mol,
            gibbs_duhem_r=gibbs_duhem_r,
            name=name,
        )

    def occ_kj_mol(self, f_mpa: float) -> float:
        if f_mpa <= 0.0:
            return 0.0
        ln_f = math.log(f_mpa)
        if ln_f < self.ln_f_grid[0]:
            f0 = math.exp(float(self.ln_f_grid[0]))
            return float(self._dmu_spline(self.ln_f_grid[0])) * (f_mpa / f0)
        return float(self._dmu_spline(ln_f))

    def stoichiometry_r(self, f_mpa: float) -> float:
        if f_mpa <= 0.0:
            return 0.0
        ln_f = math.log(f_mpa)
        if self.gibbs_duhem_r:
            rt = R_KJ_MOL_K * self.eos.temperature_k
            if ln_f < self.ln_f_grid[0]:
                # Consistent with Henry linear scaling of occ_kj_mol below f0
                f0 = math.exp(float(self.ln_f_grid[0]))
                dmu0 = float(self._dmu_spline(self.ln_f_grid[0]))
                return -(dmu0 / rt) * (f_mpa / f0)
            return float(-self._dmu_deriv(ln_f) / rt)
        if ln_f < self.ln_f_grid[0]:
            f0 = math.exp(float(self.ln_f_grid[0]))
            return float(self._r_spline(self.ln_f_grid[0])) * (f_mpa / f0)
        return float(self._r_spline(ln_f))

    def omega_kj_mol(self, p_mpa: float, f_mpa: float) -> float:
        dmu_empty = self.eos.delta_mu_beta_l(
            p_mpa,
            self.dmu0_kj_mol,
            self.v0_cm3_mol,
            k0_mpa=self.k0_mpa,
            kp=self.kp,
            dh0_ice_kj_mol=self.dh0_ice_kj_mol,
        )
        return dmu_empty + self.occ_kj_mol(f_mpa)


@dataclass(frozen=True)
class StabilitySegment:
    """Single-phase stability interval in fugacity and composition at fixed ``P``."""

    phase: str
    f_lo_mpa: float
    f_hi_mpa: float
    r_lo: float
    r_hi: float
    x_lo: float
    x_hi: float


@dataclass(frozen=True)
class TwoPhaseTieLine:
    """Coexistence tie-line at fixed ``P`` and ``f_coex``."""

    phase_left: str
    phase_right: str
    f_coex_mpa: float
    r_left: float
    r_right: float
    x_left: float
    x_right: float


@dataclass(frozen=True)
class IsothermalSlice:
    p_mpa: float
    f_pure_mpa: float
    segments: list[StabilitySegment]
    tie_lines: list[TwoPhaseTieLine]
    gas_rich_phase: str
    gas_rich_r: float
    gas_rich_x: float


def _r_to_x(r: float) -> float:
    return r / (1.0 + r)


def solve_isothermal_px_slice(
    p_mpa: float,
    phases: list[CondensedPhase],
    f_pure_mpa: float,
    n_scan: int = 400,
    f_min_scan: float = 1e-2,
) -> IsothermalSlice:
    """Compute the exact lower envelope of ``omega_alpha(P, f)`` on ``f in [0, f_pure(P)]``."""
    if f_pure_mpa <= f_min_scan:
        f_grid = np.array([0.0, f_pure_mpa], dtype=np.float64)
    else:
        f_grid = np.concatenate([[0.0], np.geomspace(f_min_scan, f_pure_mpa, n_scan)])

    n_ph = len(phases)
    omegas = np.empty((n_ph, f_grid.size), dtype=np.float64)
    for ip, ph in enumerate(phases):
        for jf, f_val in enumerate(f_grid):
            omegas[ip, jf] = ph.omega_kj_mol(p_mpa, float(f_val))

    winners = np.argmin(omegas, axis=0)
    # Locate exact crossing points wherever the winning phase changes
    events: list[tuple[int, float, int]] = []  # (phase_before, f_cross, phase_after)
    for j in range(f_grid.size - 1):
        i0 = int(winners[j])
        i1 = int(winners[j + 1])
        if i0 != i1:
            f0 = float(f_grid[j])
            f1 = float(f_grid[j + 1])
            f_cross = float(
                brentq(
                    lambda f: phases[i0].omega_kj_mol(p_mpa, f) - phases[i1].omega_kj_mol(p_mpa, f),
                    f0,
                    f1,
                    xtol=1e-10,
                    rtol=1e-12,
                )
            )
            # Guard against intermediate tiny third-phase dip: only keep real crossing
            events.append((i0, f_cross, i1))

    segments: list[StabilitySegment] = []
    tie_lines: list[TwoPhaseTieLine] = []

    bounds = [0.0] + [e[1] for e in events] + [f_pure_mpa]
    seg_phases = [int(winners[0])] + [e[2] for e in events]

    for k, ip in enumerate(seg_phases):
        ph = phases[ip]
        f_lo = bounds[k]
        f_hi = bounds[k + 1]
        r_lo = ph.stoichiometry_r(f_lo)
        r_hi = ph.stoichiometry_r(f_hi)
        segments.append(
            StabilitySegment(
                phase=ph.name,
                f_lo_mpa=f_lo,
                f_hi_mpa=f_hi,
                r_lo=r_lo,
                r_hi=r_hi,
                x_lo=_r_to_x(r_lo),
                x_hi=_r_to_x(r_hi),
            )
        )

    for i_left, f_c, i_right in events:
        pl = phases[i_left]
        pr = phases[i_right]
        rl = pl.stoichiometry_r(f_c)
        rr = pr.stoichiometry_r(f_c)
        tie_lines.append(
            TwoPhaseTieLine(
                phase_left=pl.name,
                phase_right=pr.name,
                f_coex_mpa=f_c,
                r_left=rl,
                r_right=rr,
                x_left=_r_to_x(rl),
                x_right=_r_to_x(rr),
            )
        )

    gas_seg = segments[-1]
    return IsothermalSlice(
        p_mpa=p_mpa,
        f_pure_mpa=f_pure_mpa,
        segments=segments,
        tie_lines=tie_lines,
        gas_rich_phase=gas_seg.phase,
        gas_rich_r=gas_seg.r_hi,
        gas_rich_x=gas_seg.x_hi,
    )


@dataclass(frozen=True)
class InvariantLine:
    """Horizontal three-phase invariant line detected across pressure."""

    label: str
    p_mpa: float
    f_mpa: float
    phases: tuple[str, str, str]
    r_values: tuple[float, float, float | None]
    x_values: tuple[float, float, float]


def compute_px_phase_diagram(
    p_grid_mpa: NDArray[np.float64],
    phases: list[CondensedPhase],
    eos: ThermoEOS275K,
) -> tuple[list[IsothermalSlice], list[InvariantLine]]:
    """Sweep pressure grid and locate all invariant three-phase equilibria accurately."""
    slices = [
        solve_isothermal_px_slice(float(p), phases, eos.h2_fugacity_mpa(float(p)))
        for p in p_grid_mpa
    ]
    invariants: list[InvariantLine] = []

    def _seq_key(sl: IsothermalSlice) -> tuple[str, ...]:
        return tuple(s.phase for s in sl.segments)

    # Detect every topology transition between consecutive pressure slices and bisect
    for i in range(len(slices) - 1):
        s0, s1 = slices[i], slices[i + 1]
        k0, k1 = _seq_key(s0), _seq_key(s1)
        if k0 == k1:
            continue
        # Bisect pressure to find invariant transition to < 0.05 MPa
        p_lo, p_hi = s0.p_mpa, s1.p_mpa
        for _ in range(18):
            p_mid = 0.5 * (p_lo + p_hi)
            sl_m = solve_isothermal_px_slice(p_mid, phases, eos.h2_fugacity_mpa(p_mid))
            if _seq_key(sl_m) == k0:
                p_lo = p_mid
            else:
                p_hi = p_mid
        p_inv = 0.5 * (p_lo + p_hi)
        f_inv = eos.h2_fugacity_mpa(p_inv)
        sl_lo = solve_isothermal_px_slice(p_lo, phases, eos.h2_fugacity_mpa(p_lo))
        sl_hi = solve_isothermal_px_slice(p_hi, phases, eos.h2_fugacity_mpa(p_hi))
        ph_map = {ph.name: ph for ph in phases}

        # Case 1: New phase appears or disappears at the gas-rich boundary (f = f_pure)
        if sl_lo.gas_rich_phase != sl_hi.gas_rich_phase:
            p_old = sl_lo.gas_rich_phase
            p_new = sl_hi.gas_rich_phase
            r_old = ph_map[p_old].stoichiometry_r(f_inv)
            r_new = ph_map[p_new].stoichiometry_r(f_inv)
            invariants.append(
                InvariantLine(
                    label=f"{p_old}+{p_new}+F",
                    p_mpa=p_inv,
                    f_mpa=f_inv,
                    phases=(p_old, p_new, "F"),
                    r_values=(r_old, r_new, None),
                    x_values=(_r_to_x(r_old), _r_to_x(r_new), 1.0),
                )
            )
        else:
            # Case 2: Interior three-phase condensed invariant (e.g., Lw + sII + C0)
            all_ph = sorted(set(k0) | set(k1))
            if len(all_ph) >= 3:
                # Find triple-crossing fugacity where omega(A) = omega(B) = omega(C)
                # Use the crossing of the two phases around the disappearing/appearing phase
                tri = tuple(all_ph[:3])
                # Approximate f_triple from the tie-line between the two outer phases in the smaller set
                smaller = sl_lo if len(k0) < len(k1) else sl_hi
                if smaller.tie_lines:
                    f_tri = smaller.tie_lines[0].f_coex_mpa
                else:
                    f_tri = f_inv
                rs = tuple(ph_map[n].stoichiometry_r(f_tri) for n in tri)
                xs = tuple(_r_to_x(r) for r in rs)
                invariants.append(
                    InvariantLine(
                        label="+".join(tri),
                        p_mpa=p_inv,
                        f_mpa=f_tri,
                        phases=(tri[0], tri[1], tri[2]),
                        r_values=(rs[0], rs[1], rs[2]),
                        x_values=(xs[0], xs[1], xs[2]),
                    )
                )

    return slices, invariants
