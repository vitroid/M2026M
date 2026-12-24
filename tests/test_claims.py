"""Automated verification suite for M2026M claims.yaml, metadata, and manuscript sync.

Fast (< 5 s) tests verifying schema integrity, live Ice XVII geometry/spline checks,
metadata consistency across CITATION.cff / codemeta.json / claims.yaml,
code-vs-manuscript numeric sync, and quantitative invariants across M1-M4 and audit JSONs.
"""

from __future__ import annotations

import json
import math
import pathlib
import unittest

import numpy as np
import yaml

from channel_f import (
    H2_MICHELS_EPS_KJ,
    H2_MICHELS_SIGMA,
    build_channel_potential_field,
    lb_water_guest,
    make_c0te_lattice,
    verify_screw_symmetry,
)
from channel_f.potentials import R_KJ_MOL_K

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent


class TestChannelFClaims(unittest.TestCase):
    """Verify machine-readable claims.yaml schema and quantitative claims C1-C5."""

    def test_00_claims_yaml_schema(self) -> None:
        fpath = REPO_ROOT / "claims.yaml"
        self.assertTrue(fpath.exists(), "Missing claims.yaml")
        raw = fpath.read_text(encoding="utf-8")
        self.assertNotIn("{{", raw, "Unresolved template placeholder found in claims.yaml")
        doc = yaml.safe_load(raw)
        self.assertIsInstance(doc, dict)
        for key in ("artifact", "assumptions", "models", "claims", "non_claims"):
            self.assertIn(key, doc)

        valid_prov = {"literature", "fitted", "hybrid", "chosen_in_regime"}
        for m in doc["models"]:
            self.assertIn(m["provenance"], valid_prov, f"Invalid provenance for model {m['id']}")

        self.assertGreaterEqual(len(doc["non_claims"]), 3)
        for cl in doc["claims"]:
            method_name = cl["verification_test"].split("::")[-1]
            self.assertTrue(
                hasattr(self, method_name),
                f"Claim {cl['id']} references missing test method {method_name}",
            )

    def test_01_metadata_files_utf8_and_sync(self) -> None:
        required = (
            "AGENTS.md",
            "llms.txt",
            "README.md",
            "CITATION.cff",
            "codemeta.json",
            "LICENSE",
            ".github/ISSUE_TEMPLATE/peer-review.yml",
            ".github/ISSUE_TEMPLATE/config.yml",
        )
        for rel in required:
            fpath = REPO_ROOT / rel
            self.assertTrue(fpath.exists(), f"Missing Agent-Native file: {rel}")
            raw = fpath.read_text(encoding="utf-8")
            self.assertTrue(raw.strip(), f"Empty file: {rel}")
            self.assertNotIn("{{", raw, f"Unresolved placeholder in {rel}")

        claims = yaml.safe_load((REPO_ROOT / "claims.yaml").read_text(encoding="utf-8"))
        cff = yaml.safe_load((REPO_ROOT / "CITATION.cff").read_text(encoding="utf-8"))
        codemeta = json.loads((REPO_ROOT / "codemeta.json").read_text(encoding="utf-8"))

        self.assertEqual(claims["artifact"]["id"], "M2026M")
        self.assertEqual(claims["artifact"]["version"], "1.0.0")
        self.assertEqual(str(cff["version"]), "1.0.0")
        self.assertEqual(str(codemeta["version"]), "1.0.0")
        self.assertIn("M2026M", cff["repository-code"])
        self.assertIn("M2026M", codemeta["codeRepository"])
        self.assertIn("agent-native-paper", codemeta["keywords"])

    def test_02_code_vs_manuscript_sync(self) -> None:
        required_tokens = (
            "244.8", "540.3", "551.5", "549.8", "560.3", "601.0", "622.0",
            "440.4", "480.0", "584.5", "263.6", "103.3", "283.6", "549.2",
            "689.9", "-1.7177", "335", "1.91", "2.16",
        )
        stale_tokens = ("541.9", "553.1", "602.9", "623.9", "441.9")
        for rel in ("manuscript/channel-f-ja.md", "manuscript/M2026M-ja.tex", "manuscript/M2026M.tex"):
            txt = (REPO_ROOT / rel).read_text(encoding="utf-8")
            for tok in required_tokens:
                self.assertIn(tok, txt, f"Missing unified token {tok!r} in {rel}")
            for tok in stale_tokens:
                self.assertNotIn(tok, txt, f"Stale pre-unification token {tok!r} in {rel}")

    def test_C1_1d_core_and_nnn(self) -> None:
        d = json.loads((REPO_ROOT / "data" / "m1_1d_validation.json").read_text(encoding="utf-8"))
        self.assertLess(d["ideal_gas"]["method_a"]["rel_err_bp"], 1e-12)
        self.assertLess(d["tonks"]["method_a_sweep"][-1]["rel_err_bp"], 1e-13)

        nn_a = d["periodic_lj_nn"]["method_a"]
        nn_b32 = d["periodic_lj_nn"]["method_b_sweep"][-1]
        self.assertLess(nn_b32["rel_diff_bp_vs_a"], 1e-4)
        gcmc_nn = d["periodic_lj_nn"]["gcmc"]
        self.assertLess(abs(nn_a["rho"] - gcmc_nn["rho"]) / gcmc_nn["rho_se"], 1.0)

        nnn_a = d["periodic_lj_nnn"]["method_a"]
        nnn_b24 = d["periodic_lj_nnn"]["method_b_sweep"][-1]
        err_nn = abs(nnn_a["beta_pi_nn"] - nnn_b24["beta_pi"])
        err_may = abs(nnn_a["beta_pi_nnn_may"] - nnn_b24["beta_pi"])
        self.assertGreater(err_nn / err_may, 4.0)

    def test_C2_ice17_field_and_single_file(self) -> None:
        lat = make_c0te_lattice()
        self.assertLess(verify_screw_symmetry(lat), 1e-12)

        field = build_channel_potential_field(lat, xy_half_aa=2.3, h_xy_aa=0.10, n_z=60, lj_cutoff_aa=15.0)
        sig_oh, eps_oh = lb_water_guest(H2_MICHELS_SIGMA, H2_MICHELS_EPS_KJ)

        rng = np.random.default_rng(7)
        rad = np.sqrt(rng.random(2000)) * 1.85
        ang = rng.random(2000) * 2.0 * math.pi
        z = rng.random(2000) * lat.pitch_aa
        pts = np.column_stack([rad * np.cos(ang), rad * np.sin(ang), z])
        e_spl = field.evaluate_lj(pts, sig_oh, eps_oh, order=3)
        e_ext = field.evaluate_lj_exact(pts, sig_oh, eps_oh)
        mask = e_ext < 5.0
        rms = float(np.sqrt(np.mean((e_spl[mask] - e_ext[mask]) ** 2)))
        self.assertLess(rms, 5e-4)

        # Single-file check at z = 0.50 AA (< +10 k_B T at 273.15 K)
        xs = np.linspace(-2.0, 2.0, 61)
        xx, yy = np.meshgrid(xs, xs, indexing="ij")
        spts = np.column_stack([xx.ravel(), yy.ravel(), np.full(xx.size, 0.50)])
        w = field.evaluate_lj(spts, sig_oh, eps_oh, order=3)
        wmin = float(np.min(w))
        acc = spts[w < wmin + 10.0 * R_KJ_MOL_K * 273.15, :2]
        diff = acc[:, None, :] - acc[None, :, :]
        max_span = float(np.sqrt(np.max(np.sum(diff * diff, axis=2))))
        self.assertLess(max_span, 1.95)
        self.assertLess(max_span, H2_MICHELS_SIGMA)

    def test_C3_3d_transfer_gcmc_and_breathing(self) -> None:
        m2 = json.loads((REPO_ROOT / "data" / "m2_ice17_h2_validation.json").read_text(encoding="utf-8"))
        row_2000 = [r for r in m2["isotherm_rows"] if r["fugacity_mpa"] == 2000.0][0]
        ti = m2["gcmc_ti_2000mpa"]
        diff_2000 = abs(row_2000["a3d_nnn_may_dmu_kj_mol"] - ti["delta_mu_w_kj_mol"])
        self.assertLess(diff_2000, ti["delta_mu_w_se"])

        audit = json.loads((REPO_ROOT / "data" / "phase2b_audit.json").read_text(encoding="utf-8"))
        gc_400k = [g for g in audit["critique_a1_gibbs_duhem"]["gcmc_comparison"] if g["fugacity_MPa"] == 400000.0][0]
        self.assertLess(abs(gc_400k["z_score_gd_nnn"]), 1.0)

        c0 = json.loads((REPO_ROOT / "data" / "m3_c0_h2_275K.json").read_text(encoding="utf-8"))
        c0_rows = c0["lattices"]["c0te"]["rows"]
        breathing = c0_rows[-1]["a3d_mean_radius_aa"] - c0_rows[0]["a3d_mean_radius_aa"]
        self.assertGreater(breathing, 0.15)

    def test_C4_px_275k_topology_and_dual_agreement(self) -> None:
        px = json.loads((REPO_ROOT / "data" / "m3_px_275K_summary.json").read_text(encoding="utf-8"))
        inv_map = {inv["label"]: inv for inv in px["baseline_invariants"]}
        self.assertEqual(set(inv_map.keys()), {"Lw+sII+F", "sII+C0+F", "C0+Lw+sII"})
        self.assertAlmostEqual(inv_map["Lw+sII+F"]["P_MPa"], 244.79, delta=1.0)
        self.assertAlmostEqual(inv_map["sII+C0+F"]["P_MPa"], 540.35, delta=1.0)
        self.assertAlmostEqual(inv_map["C0+Lw+sII"]["P_MPa"], 551.54, delta=1.0)
        self.assertLess(inv_map["Lw+sII+F"]["P_MPa"], inv_map["sII+C0+F"]["P_MPa"])
        self.assertLess(inv_map["sII+C0+F"]["P_MPa"], inv_map["C0+Lw+sII"]["P_MPa"])

        # Cross-check M3 275.0 K invariants match M4 275.0 K baseline (unified dh0_ice_C0 = 1.49 kJ/mol)
        m4_sum = json.loads((REPO_ROOT / "data" / "m4_ptx_250_300K_summary.json").read_text(encoding="utf-8"))
        m4_275 = [e for e in m4_sum["baseline"]["temperatures"] if e["temperature_k"] == 275.0][0]
        m4_map = {inv["label"]: inv for inv in m4_275["invariants"]}
        for lbl in ("Lw+sII+F", "sII+C0+F", "C0+Lw+sII"):
            self.assertAlmostEqual(inv_map[lbl]["P_MPa"], m4_map[lbl]["P_MPa"], delta=0.05)

        # Positive H2 uptake jump from sII to C0
        xs = inv_map["sII+C0+F"]["x_values"]
        self.assertGreater(xs[1], xs[0])

        # Dual transfer-matrix agreement < 2.5% on every invariant
        for row in px["a3d_vs_b3d_invariants"]:
            self.assertLess(row["rel_diff_pct"], 2.5)

        audit = json.loads((REPO_ROOT / "data" / "phase2b_audit.json").read_text(encoding="utf-8"))
        self.assertLess(audit["critique_a1_gibbs_duhem"]["max_rel_err_after_gd_r"], 1e-8)

    def test_C5_sensitivities_and_audit(self) -> None:
        audit = json.loads((REPO_ROOT / "data" / "phase2b_audit.json").read_text(encoding="utf-8"))
        self.assertLess(audit["critique_a2_sii_sis_propagation"]["max_abs_shift_MPa"], 5.0)
        for rc in audit["critique_a3_c0_rcut_sensitivity"]:
            self.assertLess(rc["rel_diff_pct"], 0.5)
        self.assertAlmostEqual(audit["dmu0_slope_mpa_per_kj_mol"], 335.2, delta=10.0)

        px = json.loads((REPO_ROOT / "data" / "m3_px_275K_summary.json").read_text(encoding="utf-8"))
        uncont_labels = {inv["label"] for inv in px["uncontracted_tip4pice_sii_invariants"]}
        self.assertEqual(uncont_labels, {"Lw+C0+F"})

    def test_C6_ptx_250_300k(self) -> None:
        m4_sum = json.loads((REPO_ROOT / "data" / "m4_ptx_250_300K_summary.json").read_text(encoding="utf-8"))
        self.assertEqual(len(m4_sum["temperatures_k"]), 11)
        q1 = m4_sum["quadruple_ih_lw_sii_f"]
        q2 = m4_sum["quadruple_lw_sii_c0_f"]
        self.assertAlmostEqual(q1["T_K"], 263.63, delta=1.0)
        self.assertAlmostEqual(q1["P_MPa"], 103.28, delta=3.0)
        self.assertAlmostEqual(q2["T_K"], 283.59, delta=1.0)
        self.assertAlmostEqual(q2["P_MPa"], 549.24, delta=5.0)

        for row in m4_sum["a3d_vs_b3d_anchors"]:
            self.assertLess(row["rel_diff_pct"], 2.5)

        m4_data = json.loads((REPO_ROOT / "data" / "m4_h2_250_300K.json").read_text(encoding="utf-8"))
        for t_key in ("250.0", "300.0"):
            gc = m4_data["by_temperature"][t_key]["gcmc_checks"][0]
            self.assertLess(abs(gc["a3d_r_gd_nnn"] - gc["gcmc_r"]) / gc["gcmc_r_se"], 2.0)

        sens = m4_sum["dh0_sensitivity"]["1.49"]
        slope = (sens["P_sII_C0_F_MPa"][-1] - sens["P_sII_C0_F_MPa"][0]) / (sens["T_K"][-1] - sens["T_K"][0])
        self.assertAlmostEqual(slope, 1.28, delta=0.1)


if __name__ == "__main__":
    unittest.main()
