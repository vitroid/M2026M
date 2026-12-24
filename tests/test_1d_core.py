"""Unit and cross-validation tests for channel_f 1D core (M1)."""

from __future__ import annotations

import math
import unittest

import numpy as np

from channel_f import (
    ConstantPotential,
    CosinePotential,
    HardRodPotential,
    IdealPairPotential,
    TruncatedShiftedLJ,
    exact_ideal_gas_1d,
    exact_periodic_ideal_1d,
    exact_tonks_1d,
    run_gcmc_1d,
    solve_continuous_transfer,
    solve_slab_transfer,
)


class TestChannelF1DCore(unittest.TestCase):
    def test_ideal_gas(self) -> None:
        period = 6.05
        activity = 0.25
        w_fn = ConstantPotential(0.0)
        pair = IdealPairPotential()

        bp_exact, rho_exact = exact_ideal_gas_1d(activity)

        res_a = solve_continuous_transfer(period, activity, w_fn, pair, n_z=32)
        self.assertTrue(res_a.converged)
        self.assertAlmostEqual(res_a.beta_pi, bp_exact, delta=1e-11)
        self.assertAlmostEqual(res_a.rho, rho_exact, delta=1e-11)

        # Method B approaches the exact ideal gas as h_z -> 0 (O(h_z) single-occupancy bias)
        errs = []
        for n_slices in (12, 24, 48):
            res_b = solve_slab_transfer(period, activity, w_fn, pair, n_slices=n_slices)
            errs.append(abs(res_b.beta_pi - bp_exact) / bp_exact)
        self.assertLess(errs[1], errs[0])
        self.assertLess(errs[2], errs[1])
        self.assertLess(errs[2], 0.02)

    def test_tonks_hard_rods(self) -> None:
        period = 6.05
        sigma = 2.96
        activity = 1.2
        w_fn = ConstantPotential(0.0)
        pair = HardRodPotential(sigma)

        bp_exact, rho_exact = exact_tonks_1d(activity, sigma)

        res_a = solve_continuous_transfer(period, activity, w_fn, pair, n_z=64)
        self.assertTrue(res_a.converged)
        self.assertLess(abs(res_a.beta_pi - bp_exact) / bp_exact, 1e-4)
        self.assertLess(abs(res_a.rho - rho_exact) / rho_exact, 1e-4)

        # Method B converges to Tonks as slice width shrinks
        res_b1 = solve_slab_transfer(period, activity, w_fn, pair, n_slices=16)
        res_b2 = solve_slab_transfer(period, activity, w_fn, pair, n_slices=32)
        err1 = abs(res_b1.beta_pi - bp_exact) / bp_exact
        err2 = abs(res_b2.beta_pi - bp_exact) / bp_exact
        self.assertLess(err2, err1)
        self.assertLess(err2, 0.05)

    def test_periodic_ideal_gas(self) -> None:
        period = 6.05
        activity = 0.2
        w_fn = CosinePotential(amplitude=1.2, period=period, phase=0.3)
        pair = IdealPairPotential()

        bp_exact, rho_exact = exact_periodic_ideal_1d(activity, w_fn, period)

        # For non-constant periodic w(z) with u=0, the Heaviside cutoff at z'=z yields exact O(dz^2)
        # midpoint-rule convergence (error drops by 4x when doubling n_z).
        err_a_64 = abs(solve_continuous_transfer(period, activity, w_fn, pair, n_z=64).beta_pi - bp_exact) / bp_exact
        err_a_128 = abs(solve_continuous_transfer(period, activity, w_fn, pair, n_z=128).beta_pi - bp_exact) / bp_exact
        self.assertLess(err_a_64, 1e-4)
        self.assertLess(err_a_128, 2e-5)
        self.assertAlmostEqual(err_a_64 / err_a_128, 4.0, delta=0.1)

        res_b = solve_slab_transfer(period, activity, w_fn, pair, n_slices=60)
        self.assertLess(abs(res_b.beta_pi - bp_exact) / bp_exact, 0.03)

    def test_periodic_lj_nn_crosscheck(self) -> None:
        # Strictly nearest-neighbor range: r_cut = 1.5 * sigma = 4.44 AA
        period = 6.05
        sigma = 2.96
        r_cut = 1.5 * sigma
        activity = 0.6
        w_fn = CosinePotential(amplitude=0.8, period=period)
        pair = TruncatedShiftedLJ(sigma=sigma, beta_eps=0.5, r_cut=r_cut)

        res_a = solve_continuous_transfer(period, activity, w_fn, pair, n_z=64, r_cut=r_cut)
        res_b = solve_slab_transfer(period, activity, w_fn, pair, n_slices=24, r_cut=r_cut)
        gcmc = run_gcmc_1d(
            n_pitches=8,
            period=period,
            activity=activity,
            beta_w_fn=w_fn,
            pair_potential=pair,
            n_steps=120_000,
            n_equil=20_000,
            seed=101,
            max_disp=0.6,
        )

        # Method A and B should agree closely on beta_pi and rho
        self.assertLess(abs(res_a.beta_pi - res_b.beta_pi) / res_a.beta_pi, 0.03)
        self.assertLess(abs(res_a.rho - res_b.rho) / res_a.rho, 0.03)
        # Method A should agree with independent GCMC within 3 SE (plus tiny floor for MC variance)
        self.assertLess(abs(res_a.rho - gcmc.rho), max(3.5 * gcmc.rho_se, 0.004))

    def test_periodic_lj_multineighbor_nnn(self) -> None:
        # High-loading H2-like LJ with r_cut = 2.5 * sigma (NNN attraction active)
        period = 6.05
        sigma = 2.96
        r_cut = 2.5 * sigma
        activity = 3.5
        w_fn = CosinePotential(amplitude=0.5, period=period)
        pair = TruncatedShiftedLJ(sigma=sigma, beta_eps=0.6, r_cut=r_cut)

        res_a = solve_continuous_transfer(
            period, activity, w_fn, pair, n_z=48, r_cut=r_cut, compute_nnn=True
        )
        res_b = solve_slab_transfer(period, activity, w_fn, pair, n_slices=16, r_cut=r_cut)
        gcmc = run_gcmc_1d(
            n_pitches=8,
            period=period,
            activity=activity,
            beta_w_fn=w_fn,
            pair_potential=pair,
            n_steps=150_000,
            n_equil=30_000,
            seed=202,
            max_disp=0.4,
        )

        assert res_a.nnn_linear_delta_beta_pi is not None
        assert res_a.nnn_mayer_delta_beta_pi is not None
        bp_nn = res_a.beta_pi
        bp_nnn_lin = res_a.beta_pi + res_a.nnn_linear_delta_beta_pi
        bp_nnn_may = res_a.beta_pi + res_a.nnn_mayer_delta_beta_pi

        # NNN correction should move Method A closer to Method B
        err_nn = abs(bp_nn - res_b.beta_pi)
        err_lin = abs(bp_nnn_lin - res_b.beta_pi)
        err_may = abs(bp_nnn_may - res_b.beta_pi)
        self.assertLess(min(err_lin, err_may), err_nn)

        # Method B should track independent GCMC density closely
        self.assertLess(abs(res_b.rho - gcmc.rho), max(4.0 * gcmc.rho_se, 0.01))

    def test_thermodynamic_consistency(self) -> None:
        period = 6.05
        sigma = 2.96
        r_cut = 1.5 * sigma
        activity = 0.8
        dlogz = 1e-5
        w_fn = CosinePotential(amplitude=0.7, period=period, phase=0.2)
        pair = TruncatedShiftedLJ(sigma=sigma, beta_eps=0.4, r_cut=r_cut)

        # Method A: finite difference d(beta*Pi)/d(ln z) vs. eigenvector rho
        res_a = solve_continuous_transfer(period, activity, w_fn, pair, n_z=48, r_cut=r_cut)
        res_ap = solve_continuous_transfer(
            period, activity * math.exp(dlogz), w_fn, pair, n_z=48, r_cut=r_cut
        )
        res_am = solve_continuous_transfer(
            period, activity * math.exp(-dlogz), w_fn, pair, n_z=48, r_cut=r_cut
        )
        fd_a = (res_ap.beta_pi - res_am.beta_pi) / (2.0 * dlogz)
        self.assertLess(abs(fd_a - res_a.rho) / res_a.rho, 1e-7)

        # Method B: finite difference d(beta*Pi)/d(ln z) vs. forward-backward rho
        res_b = solve_slab_transfer(period, activity, w_fn, pair, n_slices=18, r_cut=r_cut, tol=1e-13)
        res_bp = solve_slab_transfer(
            period, activity * math.exp(dlogz), w_fn, pair, n_slices=18, r_cut=r_cut, tol=1e-13
        )
        res_bm = solve_slab_transfer(
            period, activity * math.exp(-dlogz), w_fn, pair, n_slices=18, r_cut=r_cut, tol=1e-13
        )
        fd_b = (res_bp.beta_pi - res_bm.beta_pi) / (2.0 * dlogz)
        self.assertLess(abs(fd_b - res_b.rho) / res_b.rho, 1e-7)

        # Density profile normalization check
        dz_a = period / len(res_a.density_profile)
        self.assertAlmostEqual(
            float(np.sum(res_a.density_profile) * dz_a), res_a.loading_per_pitch, places=11
        )
        dz_b = period / len(res_b.density_profile)
        self.assertAlmostEqual(
            float(np.sum(res_b.density_profile) * dz_b), res_b.loading_per_pitch, places=11
        )


if __name__ == "__main__":
    unittest.main()
