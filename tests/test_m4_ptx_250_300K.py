"""Unit and cross-validation tests for M4 (250-300 K P-T and 3D (r, T, P) phase diagram)."""

from __future__ import annotations

import json
from pathlib import Path
import unittest

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"


class TestM4PTX250To300K(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.eos_all = json.loads((DATA_DIR / "eos_h2_water_250_300K.json").read_text(encoding="utf-8"))
        cls.m4_data = json.loads((DATA_DIR / "m4_h2_250_300K.json").read_text(encoding="utf-8"))
        cls.m4_sum = json.loads((DATA_DIR / "m4_ptx_250_300K_summary.json").read_text(encoding="utf-8"))
        cls.m3_sii = json.loads((DATA_DIR / "m3_sii_h2_275K.json").read_text(encoding="utf-8"))
        cls.m3_c0 = json.loads((DATA_DIR / "m3_c0_h2_275K.json").read_text(encoding="utf-8"))

    def test_11_temperatures_complete_and_275k_exact_reuse(self) -> None:
        expected = [float(t) for t in range(250, 305, 5)]
        self.assertEqual(self.m4_sum["temperatures_k"], expected)
        self.assertEqual(self.m4_data["temperatures_k"], expected)
        self.assertEqual(len(self.m4_sum["baseline"]["temperatures"]), 11)

        # Exact reuse of M3 at T = 275.0 K
        ent_275 = self.m4_data["by_temperature"]["275.0"]
        self.assertEqual(ent_275["source"], "reused_m3_exact")
        self.assertEqual(ent_275["sii_exp_h2"], self.m3_sii["variants"]["exp_h2_sii"])
        self.assertEqual(ent_275["c0_c0te_rows"], self.m3_c0["lattices"]["c0te"]["rows"])

        # Liquid water molar volume strictly decreasing with pressure at all 11 temperatures
        for t_key, e in self.eos_all["by_temperature"].items():
            vs = np.array([r["v_cm3_mol"] for r in e["water"]], dtype=np.float64)
            self.assertTrue(np.all(np.diff(vs) < 0.0), f"Non-monotone v_L at T={t_key}")

    def test_ice_ih_melting_curve_and_quadruple_points(self) -> None:
        melts = [
            (e["temperature_k"], e["p_melt_ih_lw_MPa"])
            for e in self.m4_sum["baseline"]["temperatures"]
            if e["p_melt_ih_lw_MPa"] is not None
        ]
        self.assertEqual([m[0] for m in melts], [250.0, 255.0, 260.0, 265.0, 270.0])
        ps = [m[1] for m in melts]
        # Melting pressure strictly decreases with temperature (negative Clapeyron slope)
        self.assertTrue(all(ps[i] > ps[i + 1] for i in range(len(ps) - 1)))
        self.assertAlmostEqual(ps[0], 211.7, delta=1.5)
        self.assertAlmostEqual(ps[-1], 39.0, delta=1.5)

        q_lo = self.m4_sum["quadruple_ih_lw_sii_f"]
        self.assertIsNotNone(q_lo)
        self.assertTrue(260.0 < q_lo["T_K"] < 268.0)
        self.assertTrue(85.0 < q_lo["P_MPa"] < 125.0)

        q_hi = self.m4_sum["quadruple_lw_sii_c0_f"]
        self.assertIsNotNone(q_hi)
        self.assertTrue(280.0 <= q_hi["T_K"] <= 285.0)
        self.assertTrue(535.0 < q_hi["P_MPa"] < 565.0)

    def test_anchor_a3d_vs_b3d_and_gcmc(self) -> None:
        rows = self.m4_sum["a3d_vs_b3d_anchors"]
        self.assertGreaterEqual(len(rows), 5)
        for row in rows:
            self.assertLess(row["rel_diff_pct"], 2.5, f"A vs B mismatch at {row}")

        for t_key in ("250.0", "300.0"):
            gc = self.m4_data["by_temperature"][t_key]["gcmc_checks"][0]
            z = abs(gc["a3d_r_gd_nnn"] - gc["gcmc_r"]) / gc["gcmc_r_se"]
            self.assertLess(z, 3.5, f"GCMC mismatch at T={t_key}: z={z:.2f}")

    def test_dh0_ice_c0_slope_monotonicity(self) -> None:
        sens = self.m4_sum["dh0_sensitivity"]
        slopes = []
        for k in ("1.00", "1.49", "2.00"):
            ts = sens[k]["T_K"]
            ps = sens[k]["P_sII_C0_F_MPa"]
            self.assertGreaterEqual(len(ts), 4)
            slopes.append((ps[-1] - ps[0]) / (ts[-1] - ts[0]))
        # Larger dh0_ice(C0) reduces dP/dT of sII+C0+F monotonically (Clausius-Clapeyron)
        self.assertGreater(slopes[0], slopes[1])
        self.assertGreater(slopes[1], slopes[2])


if __name__ == "__main__":
    unittest.main()
