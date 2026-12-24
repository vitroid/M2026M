"""Unit and cross-validation tests for Ice XVII 3D host field & quasi-1D solvers (M2)."""

from __future__ import annotations

import math
import unittest

import numpy as np

from channel_f import (
    H2_MICHELS_EPS_KJ,
    H2_MICHELS_SIGMA,
    build_channel_potential_field,
    exact_henry_integral_per_pitch,
    fugacity_mpa_to_z3d,
    lb_water_guest,
    make_c0te_lattice,
    run_gcmc_3d,
    solve_continuous_transfer_3d,
    solve_slab_transfer_3d,
    verify_screw_symmetry,
)


class TestIce17Channel3D(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.lat = make_c0te_lattice()
        cls.field = build_channel_potential_field(
            cls.lat, xy_half_aa=2.3, h_xy_aa=0.10, n_z=60, lj_cutoff_aa=15.0
        )
        cls.sig_oh, cls.eps_oh = lb_water_guest(H2_MICHELS_SIGMA, H2_MICHELS_EPS_KJ)
        cls.sig_gg = H2_MICHELS_SIGMA
        cls.eps_gg = H2_MICHELS_EPS_KJ
        cls.r_cut_gg = 2.5 * cls.sig_gg
        cls.T = 273.15

    def test_c0te_screw_symmetry_and_spline_accuracy(self) -> None:
        max_err = verify_screw_symmetry(self.lat)
        self.assertLess(max_err, 1e-12)

        # Sample random points inside accessible channel region and check spline vs exact
        rng = np.random.default_rng(7)
        rad = np.sqrt(rng.random(2000)) * 1.85
        ang = rng.random(2000) * 2.0 * math.pi
        z = rng.random(2000) * self.lat.pitch_aa
        pts = np.column_stack([rad * np.cos(ang), rad * np.sin(ang), z])

        e_spl = self.field.evaluate_lj(pts, self.sig_oh, self.eps_oh, order=3)
        e_ext = self.field.evaluate_lj_exact(pts, self.sig_oh, self.eps_oh)
        # Accessible region (< +5 kJ/mol, avoids extreme O-wall repulsion core)
        mask = e_ext < 5.0
        self.assertGreater(int(np.sum(mask)), 100)
        rms = float(np.sqrt(np.mean((e_spl[mask] - e_ext[mask]) ** 2)))
        self.assertLess(rms, 1e-3)

        # Exact screw-symmetry invariance of host field (< 1e-10 kJ/mol)
        p_test = np.array([[0.9, -0.2, 0.4], [-0.5, 0.8, 1.1]])
        p_rot = p_test.copy()
        p_rot[:, :2] = p_rot[:, :2] @ self.lat.screw_rot_xy.T
        p_rot[:, 2] = (p_rot[:, 2] + self.lat.pitch_aa / self.lat.screw_order) % self.lat.pitch_aa
        e_p0 = self.field.evaluate_lj_exact(p_test, self.sig_oh, self.eps_oh)
        e_p1 = self.field.evaluate_lj_exact(p_rot, self.sig_oh, self.eps_oh)
        self.assertLess(float(np.max(np.abs(e_p0 - e_p1))), 1e-10)

        # Screw-reduced vs full-pitch Method A-3D must match tightly
        # (tiny residual arises because the Cartesian xy quadrature grid is not 120-deg invariant)
        r_screw = solve_continuous_transfer_3d(
            self.field,
            self.T,
            200.0,
            self.sig_oh,
            self.eps_oh,
            self.sig_gg,
            self.eps_gg,
            self.r_cut_gg,
            n_z=6,
            h_xy_quad=0.25,
            dw_cutoff_kt=8.0,
            use_screw_symmetry=True,
        )
        r_full = solve_continuous_transfer_3d(
            self.field,
            self.T,
            200.0,
            self.sig_oh,
            self.eps_oh,
            self.sig_gg,
            self.eps_gg,
            self.r_cut_gg,
            n_z=18,
            h_xy_quad=0.25,
            dw_cutoff_kt=8.0,
            use_screw_symmetry=False,
        )
        self.assertLess(abs(r_screw.beta_pi_aa_inv - r_full.beta_pi_aa_inv) / r_full.beta_pi_aa_inv, 1e-4)
        self.assertLess(abs(r_screw.rho_aa_inv - r_full.rho_aa_inv) / r_full.rho_aa_inv, 1e-4)

    def test_henry_limit_agreement(self) -> None:
        f_mpa = 0.1
        z_3d = fugacity_mpa_to_z3d(f_mpa, self.T)
        k_h = exact_henry_integral_per_pitch(
            self.field, self.sig_oh, self.eps_oh, self.T, n_z=48, h_xy=0.10
        ) / self.lat.pitch_aa
        bp_henry = z_3d * k_h

        ra = solve_continuous_transfer_3d(
            self.field,
            self.T,
            f_mpa,
            self.sig_oh,
            self.eps_oh,
            self.sig_gg,
            self.eps_gg,
            self.r_cut_gg,
            n_z=8,
            h_xy_quad=0.25,
            dw_cutoff_kt=12.0,
            use_screw_symmetry=True,
        )
        rb1 = solve_slab_transfer_3d(
            self.field,
            self.T,
            f_mpa,
            self.sig_oh,
            self.eps_oh,
            self.sig_gg,
            self.eps_gg,
            self.r_cut_gg,
            n_slices=18,
            n_substates=1,
            h_xy_quad=0.25,
            dw_cutoff_kt=12.0,
        )
        rb3 = solve_slab_transfer_3d(
            self.field,
            self.T,
            f_mpa,
            self.sig_oh,
            self.eps_oh,
            self.sig_gg,
            self.eps_gg,
            self.r_cut_gg,
            n_slices=16,
            n_substates=3,
            h_xy_quad=0.25,
            dw_cutoff_kt=12.0,
        )
        self.assertLess(abs(ra.beta_pi_aa_inv - bp_henry) / bp_henry, 0.01)
        self.assertLess(abs(rb1.beta_pi_aa_inv - bp_henry) / bp_henry, 0.01)
        self.assertLess(abs(rb3.beta_pi_aa_inv - bp_henry) / bp_henry, 0.01)

    def test_thermodynamic_consistency_3d(self) -> None:
        f_mpa = 200.0
        dlnf = 1e-4
        # Method A-3D
        ra = solve_continuous_transfer_3d(
            self.field, self.T, f_mpa, self.sig_oh, self.eps_oh, self.sig_gg, self.eps_gg,
            self.r_cut_gg, n_z=6, h_xy_quad=0.35, dw_cutoff_kt=8.0, use_screw_symmetry=True,
        )
        rap = solve_continuous_transfer_3d(
            self.field, self.T, f_mpa * math.exp(dlnf), self.sig_oh, self.eps_oh, self.sig_gg, self.eps_gg,
            self.r_cut_gg, n_z=6, h_xy_quad=0.35, dw_cutoff_kt=8.0, use_screw_symmetry=True,
        )
        ram = solve_continuous_transfer_3d(
            self.field, self.T, f_mpa * math.exp(-dlnf), self.sig_oh, self.eps_oh, self.sig_gg, self.eps_gg,
            self.r_cut_gg, n_z=6, h_xy_quad=0.35, dw_cutoff_kt=8.0, use_screw_symmetry=True,
        )
        fd_a = (rap.beta_pi_aa_inv - ram.beta_pi_aa_inv) / (2.0 * dlnf)
        self.assertLess(abs(fd_a - ra.rho_aa_inv) / ra.rho_aa_inv, 1e-6)

        # Method B-3D
        rb = solve_slab_transfer_3d(
            self.field, self.T, f_mpa, self.sig_oh, self.eps_oh, self.sig_gg, self.eps_gg,
            self.r_cut_gg, n_slices=12, n_substates=3, h_xy_quad=0.30, dw_cutoff_kt=10.0, tol=1e-12,
        )
        rbp = solve_slab_transfer_3d(
            self.field, self.T, f_mpa * math.exp(dlnf), self.sig_oh, self.eps_oh, self.sig_gg, self.eps_gg,
            self.r_cut_gg, n_slices=12, n_substates=3, h_xy_quad=0.30, dw_cutoff_kt=10.0, tol=1e-12,
        )
        rbm = solve_slab_transfer_3d(
            self.field, self.T, f_mpa * math.exp(-dlnf), self.sig_oh, self.eps_oh, self.sig_gg, self.eps_gg,
            self.r_cut_gg, n_slices=12, n_substates=3, h_xy_quad=0.30, dw_cutoff_kt=10.0, tol=1e-12,
        )
        fd_b = (rbp.beta_pi_aa_inv - rbm.beta_pi_aa_inv) / (2.0 * dlnf)
        self.assertLess(abs(fd_b - rb.rho_aa_inv) / rb.rho_aa_inv, 1e-6)

    def test_ice17_h2_crosscheck_moderate_and_high_pressure(self) -> None:
        r_low = solve_continuous_transfer_3d(
            self.field, self.T, 0.1, self.sig_oh, self.eps_oh, self.sig_gg, self.eps_gg,
            self.r_cut_gg, n_z=6, h_xy_quad=0.30, dw_cutoff_kt=10.0, use_screw_symmetry=True,
        )
        for f_mpa, n_steps, n_equil, seed in ((200.0, 100_000, 20_000, 301), (2000.0, 140_000, 25_000, 302)):
            ra = solve_continuous_transfer_3d(
                self.field, self.T, f_mpa, self.sig_oh, self.eps_oh, self.sig_gg, self.eps_gg,
                self.r_cut_gg, n_z=6, h_xy_quad=0.30, dw_cutoff_kt=10.0,
                use_screw_symmetry=True, compute_nnn=True,
            )
            rb3 = solve_slab_transfer_3d(
                self.field, self.T, f_mpa, self.sig_oh, self.eps_oh, self.sig_gg, self.eps_gg,
                self.r_cut_gg, n_slices=16, n_substates=3, h_xy_quad=0.30, dw_cutoff_kt=10.0,
            )
            gcmc = run_gcmc_3d(
                self.field, n_pitches=6, temperature_k=self.T, fugacity_mpa=f_mpa,
                sigma_oh=self.sig_oh, eps_oh_kj=self.eps_oh,
                sigma_gg=self.sig_gg, eps_gg_kj=self.eps_gg, r_cut_gg=self.r_cut_gg,
                n_steps=n_steps, n_equil=n_equil, seed=seed,
            )
            assert ra.nnn_mayer_delta_beta_pi is not None
            bp_a_nnn = ra.beta_pi_aa_inv + ra.nnn_mayer_delta_beta_pi
            # Method A-3D (+NNN) and Method B-3D (sub=3) must agree closely
            self.assertLess(abs(bp_a_nnn - rb3.beta_pi_aa_inv) / rb3.beta_pi_aa_inv, 0.03)
            # Both must match independent 3D GCMC within 3.5 SE (+ tiny discretization floor)
            self.assertLess(abs(ra.stoichiometry_r - gcmc.stoichiometry_r), max(3.5 * gcmc.stoichiometry_r_se, 0.01))
            self.assertLess(abs(rb3.stoichiometry_r - gcmc.stoichiometry_r), max(3.5 * gcmc.stoichiometry_r_se, 0.01))
            self.assertLess(abs(ra.mean_radius_aa - gcmc.mean_radius_aa), max(3.5 * gcmc.mean_radius_se, 0.04))

            if f_mpa == 2000.0:
                # Radial breathing: dense H2 shifts outward vs Henry limit
                self.assertGreater(ra.mean_radius_aa, r_low.mean_radius_aa)


if __name__ == "__main__":
    unittest.main()
