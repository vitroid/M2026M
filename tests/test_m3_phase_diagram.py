"""Fast M3 verification tests for EOS accuracy, Gibbs-Duhem, and P-x tie-line equilibria."""

from __future__ import annotations

import json
import math
from pathlib import Path
import unittest

import numpy as np

from channel_f.phase_diagram import (
    C0ChannelPhase,
    LiquidWaterPhase,
    SIIHydratePhase,
    compute_px_phase_diagram,
    solve_isothermal_px_slice,
)
from channel_f.potentials import R_KJ_MOL_K
from channel_f.thermo_h2o import (
    DEFAULT_DMU0_C0_KJ_MOL,
    VW_C0TE_CM3_MOL,
    VW_SII_EXP_CM3_MOL,
    ThermoEOS275K,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


class TestM3PhaseDiagram275K(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.eos = ThermoEOS275K.load()
        cls.sii_data = json.loads((REPO_ROOT / "data" / "m3_sii_h2_275K.json").read_text(encoding="utf-8"))
        cls.c0_data = json.loads((REPO_ROOT / "data" / "m3_c0_h2_275K.json").read_text(encoding="utf-8"))
        vd = cls.sii_data["variants"]["exp_h2_sii"]
        cls.f12 = {int(k): float(v) for k, v in vd["f12_kj"].items()}
        cls.f16 = {int(k): float(v) for k, v in vd["f16_kj"].items()}
        cls.lw = LiquidWaterPhase()
        cls.sii = SIIHydratePhase(
            eos=cls.eos,
            f12_kj=cls.f12,
            f16_kj=cls.f16,
            dmu0_kj_mol=0.8838,
            v0_cm3_mol=VW_SII_EXP_CM3_MOL,
        )
        cls.c0_a = C0ChannelPhase.from_isotherm_rows(
            eos=cls.eos,
            rows=cls.c0_data["lattices"]["c0te"]["rows"],
            dmu_key="a3d_dmu_nnn_may_kj_mol",
            r_key="a3d_r",
            dmu0_kj_mol=DEFAULT_DMU0_C0_KJ_MOL,
            v0_cm3_mol=VW_C0TE_CM3_MOL,
        )
        cls.c0_b = C0ChannelPhase.from_isotherm_rows(
            eos=cls.eos,
            rows=cls.c0_data["lattices"]["c0te"]["rows"],
            dmu_key="b1b_dmu_kj_mol",
            r_key="b1b_r",
            dmu0_kj_mol=DEFAULT_DMU0_C0_KJ_MOL,
            v0_cm3_mol=VW_C0TE_CM3_MOL,
        )

    def test_eos_verification_recorded(self) -> None:
        eos_raw = json.loads((REPO_ROOT / "data" / "eos_h2_water_275K.json").read_text(encoding="utf-8"))
        self.assertLess(float(eos_raw["m2026c_verification_max_rel_err"]), 1e-6)
        f100 = self.eos.h2_fugacity_mpa(100.0)
        f500 = self.eos.h2_fugacity_mpa(500.0)
        self.assertGreater(f500, f100)
        self.assertAlmostEqual(self.eos.h2_pressure_from_fugacity_mpa(f500), 500.0, places=6)

    def test_gibbs_duhem_consistency(self) -> None:
        rt = R_KJ_MOL_K * self.eos.temperature_k
        dlnf = 1e-4
        for f_mpa in (50.0, 500.0, 5000.0, 50000.0):
            om_p = self.sii.omega_kj_mol(300.0, f_mpa * math.exp(dlnf))
            om_m = self.sii.omega_kj_mol(300.0, f_mpa * math.exp(-dlnf))
            r_fd_sii = -(om_p - om_m) / (2.0 * dlnf * rt)
            r_sii = self.sii.stoichiometry_r(f_mpa)
            self.assertLess(abs(r_fd_sii - r_sii) / r_sii, 1e-5)

            om_cp = self.c0_a.omega_kj_mol(300.0, f_mpa * math.exp(dlnf))
            om_cm = self.c0_a.omega_kj_mol(300.0, f_mpa * math.exp(-dlnf))
            r_fd_c0 = -(om_cp - om_cm) / (2.0 * dlnf * rt)
            r_c0 = self.c0_a.stoichiometry_r(f_mpa)
            self.assertLess(abs(r_fd_c0 - r_c0) / r_c0, 1e-6)

    def test_tie_line_equality_and_ordering(self) -> None:
        ph_map = {"Lw": self.lw, "sII": self.sii, "C0": self.c0_a}
        for p_mpa in (100.0, 350.0, 620.0, 900.0):
            sl = solve_isothermal_px_slice(p_mpa, [self.lw, self.sii, self.c0_a], self.eos.h2_fugacity_mpa(p_mpa))
            for tl in sl.tie_lines:
                om_l = ph_map[tl.phase_left].omega_kj_mol(p_mpa, tl.f_coex_mpa)
                om_r = ph_map[tl.phase_right].omega_kj_mol(p_mpa, tl.f_coex_mpa)
                self.assertLess(abs(om_l - om_r), 1e-8)
                self.assertLessEqual(tl.x_left, tl.x_right + 1e-12)

    def test_a3d_vs_b3d_invariants_agree(self) -> None:
        p_grid = np.linspace(10.0, 1000.0, 100)
        _, inv_a = compute_px_phase_diagram(p_grid, [self.lw, self.sii, self.c0_a], self.eos)
        _, inv_b = compute_px_phase_diagram(p_grid, [self.lw, self.sii, self.c0_b], self.eos)
        self.assertGreaterEqual(len(inv_a), 3)
        map_a = {inv.label: inv.p_mpa for inv in inv_a}
        map_b = {inv.label: inv.p_mpa for inv in inv_b}
        self.assertEqual(set(map_a.keys()), set(map_b.keys()))
        for label in map_a:
            rel = abs(map_a[label] - map_b[label]) / map_a[label]
            self.assertLess(rel, 0.05)


if __name__ == "__main__":
    unittest.main()
