"""EOS interpolation and empty-hydrate reference thermodynamics at T = 275.0 K.

Loads the verified self-contained EOS table ``data/eos_h2_water_275K.json``
(NIST Leachman 2009 normal-H2 + IAPWS-95 liquid water) so runtime solvers
do not require CoolProp.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path

from typing import Any

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq

from vdwp.models import SII_PP72, StructureParams
from vdwp.reference import delta_mu_beta_L, delta_mu_beta_ice

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_EOS_PATH = REPO_ROOT / "data" / "eos_h2_water_275K.json"

# Molar volumes at P = 0 [cm^3/mol]
VW_SII_CM3_MOL: float = 23.039907104034  # TIP4P/Ice empty CS2 from vdwp.crystals.tip4pice_data
VW_SII_EXP_CM3_MOL: float = 22.15  # Experimental H2-sII molar volume (a ~ 17.10 AA)
VW_C0TE_CM3_MOL: float = 20.078556  # c0te (a=6.177, c=6.054 AA, Z=6)
VW_ICE17_EXP_CM3_MOL: float = 21.119553  # ice17_exp (a=6.33, c=6.06 AA, Z=6)
VW_ICE_IH_CM3_MOL: float = 19.6523  # Ice Ih (18.01528 / 0.9167 g/cm^3)

DEFAULT_K0_MPA: float = 9000.0  # Bulk modulus K_0 = 9.0 GPa (typical ice/clathrate)
DEFAULT_KP: float = 4.0  # Pressure derivative K' = 4.0

# Baseline empty C0 chemical potential difference vs ice Ih at T0 = 273.15 K, P = 0 [kJ/mol]
# SII_PP72 has dmu0 = 0.8838 kJ/mol; M2026F-vop gives C0 ~ +0.69 kJ/mol above sII -> 1.58 kJ/mol
DEFAULT_DMU0_C0_KJ_MOL: float = 1.58
# Baseline empty C0 enthalpy difference vs ice Ih at T0 = 273.15 K, P = 0 [kJ/mol]
# SII_PP72.dh0_ice (0.808) + M2026F-vop mW lattice-energy offset (-50.63 - (-51.31) = +0.68) ≈ 1.49
DEFAULT_DH0_ICE_C0_KJ_MOL: float = 1.49


def murnaghan_pv_integral_kj_mol(
    p_mpa: float,
    v0_cm3_mol: float,
    k0_mpa: float | None = DEFAULT_K0_MPA,
    kp: float = DEFAULT_KP,
) -> float:
    """Exact integral ``int_0^P v(P') dP'`` [kJ/mol] for a Murnaghan solid.

    When ``k0_mpa is None``, returns the incompressible limit ``v0 * P * 1e-3``.
    """
    if p_mpa <= 0.0:
        return 0.0
    if k0_mpa is None:
        return v0_cm3_mol * p_mpa * 1e-3
    # int_0^P v0 * (1 + kp*P'/k0)^(-1/kp) dP' = v0 * (k0 / (kp - 1)) * [(1 + kp*P/k0)^((kp-1)/kp) - 1]
    exponent = (kp - 1.0) / kp
    val_j = v0_cm3_mol * (k0_mpa / (kp - 1.0)) * (((1.0 + kp * p_mpa / k0_mpa) ** exponent) - 1.0)
    return val_j * 1e-3


@dataclass
class ThermoEOS275K:
    """Cubic-spline EOS wrapper for normal-H2 and liquid H2O at T = 275.0 K."""

    temperature_k: float
    p_min_mpa: float
    p_max_mpa: float
    _ln_phi_spline: CubicSpline
    _water_pv_spline: CubicSpline
    _water_v_spline: CubicSpline
    f_min_mpa: float
    f_max_mpa: float

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ThermoEOS275K:
        temp_k = float(data["temperature_k"])
        h2_p = np.array([0.0] + [float(r["P_MPa"]) for r in data["h2"]], dtype=np.float64)
        h2_ln_phi = np.array([0.0] + [float(r["ln_phi"]) for r in data["h2"]], dtype=np.float64)
        w_p = np.array([float(r["P_MPa"]) for r in data["water"]], dtype=np.float64)
        w_v = np.array([float(r["v_cm3_mol"]) for r in data["water"]], dtype=np.float64)
        w_pv = np.array([float(r["pv_integ_kj_mol"]) for r in data["water"]], dtype=np.float64)

        ln_phi_sp = CubicSpline(h2_p, h2_ln_phi, bc_type="natural")
        water_v_sp = CubicSpline(w_p, w_v, bc_type="natural")
        water_pv_sp = CubicSpline(w_p, w_pv, bc_type="natural")

        f_max = float(h2_p[-1] * math.exp(float(ln_phi_sp(h2_p[-1]))))
        return cls(
            temperature_k=temp_k,
            p_min_mpa=0.0,
            p_max_mpa=float(h2_p[-1]),
            _ln_phi_spline=ln_phi_sp,
            _water_pv_spline=water_pv_sp,
            _water_v_spline=water_v_sp,
            f_min_mpa=0.0,
            f_max_mpa=f_max,
        )

    @classmethod
    def load(cls, path: Path = DEFAULT_EOS_PATH) -> ThermoEOS275K:
        data = json.loads(path.read_text(encoding="utf-8"))
        return cls.from_dict(data)

    def h2_fugacity_mpa(self, p_mpa: float) -> float:
        if p_mpa <= 0.0:
            return 0.0
        return float(p_mpa * math.exp(float(self._ln_phi_spline(p_mpa))))

    def h2_pressure_from_fugacity_mpa(self, f_mpa: float) -> float:
        if f_mpa <= 0.0:
            return 0.0
        return float(
            brentq(lambda p: self.h2_fugacity_mpa(p) - f_mpa, 1e-6, self.p_max_mpa, xtol=1e-9, rtol=1e-11)
        )

    def liquid_water_volume_cm3_mol(self, p_mpa: float) -> float:
        return float(self._water_v_spline(p_mpa))

    def liquid_water_pv_integral_kj_mol(self, p_mpa: float) -> float:
        if p_mpa <= 0.0:
            return 0.0
        return float(self._water_pv_spline(p_mpa))

    def delta_mu_beta_l(
        self,
        p_mpa: float,
        dmu0_kj_mol: float,
        v0_solid_cm3_mol: float,
        k0_mpa: float | None = DEFAULT_K0_MPA,
        kp: float = DEFAULT_KP,
        base_structure: StructureParams = SII_PP72,
        dh0_ice_kj_mol: float | None = None,
    ) -> float:
        """Compute ``mu_w^beta(T, P) - mu_w^L(T, P)`` [kJ/mol] using compressible water & solid."""
        struct_p0 = StructureParams(
            name=base_structure.name,
            nw=base_structure.nw,
            cage_counts=base_structure.cage_counts,
            radii=base_structure.radii,
            nmemb=base_structure.nmemb,
            dmu0=dmu0_kj_mol,
            dh0_ice=base_structure.dh0_ice if dh0_ice_kj_mol is None else dh0_ice_kj_mol,
            dh_fus=base_structure.dh_fus,
            dV_beta_L=0.0,
            a_cp=base_structure.a_cp,
            b_cp=base_structure.b_cp,
            dV_beta_ice=0.0,
        )
        dmu_p0 = delta_mu_beta_L(self.temperature_k, 0.0, structure=struct_p0)
        pv_solid = murnaghan_pv_integral_kj_mol(p_mpa, v0_solid_cm3_mol, k0_mpa=k0_mpa, kp=kp)
        pv_liquid = self.liquid_water_pv_integral_kj_mol(p_mpa)
        return dmu_p0 + pv_solid - pv_liquid

    def delta_mu_ice_l(
        self,
        p_mpa: float,
        v0_ice_cm3_mol: float = VW_ICE_IH_CM3_MOL,
        k0_mpa: float | None = DEFAULT_K0_MPA,
        kp: float = DEFAULT_KP,
    ) -> float:
        """Compute ``mu_w^Ih(T, P) - mu_w^L(T, P)`` [kJ/mol] using compressible water & ice Ih."""
        dmu_p0 = delta_mu_beta_L(self.temperature_k, 0.0, structure=SII_PP72) - delta_mu_beta_ice(
            self.temperature_k, 0.0, structure=SII_PP72
        )
        pv_ice = murnaghan_pv_integral_kj_mol(p_mpa, v0_ice_cm3_mol, k0_mpa=k0_mpa, kp=kp)
        pv_liquid = self.liquid_water_pv_integral_kj_mol(p_mpa)
        return dmu_p0 + pv_ice - pv_liquid
