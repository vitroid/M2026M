"""M1 validation benchmark comparing Method A, Method B, exact solutions, and 1D GCMC."""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any

from channel_f import (
    ConstantPotential,
    CosinePotential,
    HardRodPotential,
    IdealPairPotential,
    TruncatedShiftedLJ,
    exact_ideal_gas_1d,
    exact_periodic_ideal_1d,
    exact_tonks_1d,
    gcmc_ti_spreading_pressure,
    run_gcmc_1d,
    solve_continuous_transfer,
    solve_slab_transfer,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_PATH = REPO_ROOT / "data" / "m1_1d_validation.json"


def _rel_err(val: float, ref: float) -> float:
    return abs(val - ref) / abs(ref) if ref != 0.0 else abs(val)


def main() -> None:
    period = 6.05  # Ice XVII (c0te) c-axis pitch [AA]
    sigma = 2.96   # H2-like LJ diameter [AA]
    results: dict[str, Any] = {"meta": {"period_aa": period, "sigma_aa": sigma}}

    print("=== M1 1D Dual Transfer-Matrix & GCMC Validation ===")

    # 1. Ideal gas
    bp_id, rho_id = exact_ideal_gas_1d(0.25)
    t0 = time.perf_counter()
    ra = solve_continuous_transfer(period, 0.25, ConstantPotential(0.0), IdealPairPotential(), n_z=32)
    ta = time.perf_counter() - t0
    ideal_b = []
    for ns in (12, 24, 48, 96):
        t0 = time.perf_counter()
        rb = solve_slab_transfer(period, 0.25, ConstantPotential(0.0), IdealPairPotential(), n_slices=ns)
        tb = time.perf_counter() - t0
        ideal_b.append(
            {
                "n_slices": ns,
                "h_z": period / ns,
                "beta_pi": rb.beta_pi,
                "rho": rb.rho,
                "rel_err_bp": _rel_err(rb.beta_pi, bp_id),
                "time_s": tb,
            }
        )
    results["ideal_gas"] = {
        "exact_beta_pi": bp_id,
        "exact_rho": rho_id,
        "method_a": {"beta_pi": ra.beta_pi, "rho": ra.rho, "rel_err_bp": _rel_err(ra.beta_pi, bp_id), "time_s": ta},
        "method_b_sweep": ideal_b,
    }
    print(
        f"[1] Ideal Gas       | exact={bp_id:.8f} | A={ra.beta_pi:.8f} (err={_rel_err(ra.beta_pi, bp_id):.2e}) "
        f"| B(96)={ideal_b[-1]['beta_pi']:.8f} (err={ideal_b[-1]['rel_err_bp']:.2e})"
    )

    # 2. Tonks hard rods
    z_tonks = 1.2
    bp_tk, rho_tk = exact_tonks_1d(z_tonks, sigma)
    tonks_a = []
    for nz in (32, 64, 128):
        t0 = time.perf_counter()
        ra = solve_continuous_transfer(period, z_tonks, ConstantPotential(0.0), HardRodPotential(sigma), n_z=nz)
        ta = time.perf_counter() - t0
        tonks_a.append(
            {
                "n_z": nz,
                "beta_pi": ra.beta_pi,
                "rho": ra.rho,
                "rel_err_bp": _rel_err(ra.beta_pi, bp_tk),
                "rel_err_rho": _rel_err(ra.rho, rho_tk),
                "time_s": ta,
            }
        )
    tonks_b = []
    for ns in (16, 24, 32, 48):
        t0 = time.perf_counter()
        rb = solve_slab_transfer(period, z_tonks, ConstantPotential(0.0), HardRodPotential(sigma), n_slices=ns)
        tb = time.perf_counter() - t0
        tonks_b.append(
            {
                "n_slices": ns,
                "h_z": period / ns,
                "n_states": rb.n_states,
                "memory_depth": rb.memory_depth,
                "beta_pi": rb.beta_pi,
                "rho": rb.rho,
                "rel_err_bp": _rel_err(rb.beta_pi, bp_tk),
                "rel_err_rho": _rel_err(rb.rho, rho_tk),
                "time_s": tb,
            }
        )
    results["tonks"] = {
        "activity": z_tonks,
        "exact_beta_pi": bp_tk,
        "exact_rho": rho_tk,
        "method_a_sweep": tonks_a,
        "method_b_sweep": tonks_b,
    }
    print(
        f"[2] Tonks Hard Rods | exact={bp_tk:.8f} | A(128)={tonks_a[-1]['beta_pi']:.8f} "
        f"(err={tonks_a[-1]['rel_err_bp']:.2e}) | B(48)={tonks_b[-1]['beta_pi']:.8f} "
        f"(err={tonks_b[-1]['rel_err_bp']:.2e}, states={tonks_b[-1]['n_states']})"
    )

    # 3. Periodic cosine ideal gas
    w_cos_id = CosinePotential(amplitude=1.2, period=period, phase=0.3)
    bp_pid, rho_pid = exact_periodic_ideal_1d(0.2, w_cos_id, period)
    ra = solve_continuous_transfer(period, 0.2, w_cos_id, IdealPairPotential(), n_z=64)
    rb = solve_slab_transfer(period, 0.2, w_cos_id, IdealPairPotential(), n_slices=64)
    results["periodic_ideal"] = {
        "exact_beta_pi": bp_pid,
        "method_a": {"beta_pi": ra.beta_pi, "rel_err_bp": _rel_err(ra.beta_pi, bp_pid)},
        "method_b": {"beta_pi": rb.beta_pi, "rel_err_bp": _rel_err(rb.beta_pi, bp_pid)},
    }
    print(
        f"[3] Periodic Ideal  | exact={bp_pid:.8f} | A={ra.beta_pi:.8f} (err={_rel_err(ra.beta_pi, bp_pid):.2e}) "
        f"| B(64)={rb.beta_pi:.8f} (err={_rel_err(rb.beta_pi, bp_pid):.2e})"
    )

    # 4. Periodic LJ strictly nearest-neighbor (r_cut = 1.5 * sigma)
    rcut_nn = 1.5 * sigma
    z_nn = 0.6
    w_nn = CosinePotential(amplitude=0.8, period=period)
    pair_nn = TruncatedShiftedLJ(sigma=sigma, beta_eps=0.5, r_cut=rcut_nn)
    t0 = time.perf_counter()
    ra_nn = solve_continuous_transfer(period, z_nn, w_nn, pair_nn, n_z=64, r_cut=rcut_nn)
    ta_nn = time.perf_counter() - t0
    nn_b_sweep = []
    for ns in (16, 24, 32):
        t0 = time.perf_counter()
        rb = solve_slab_transfer(period, z_nn, w_nn, pair_nn, n_slices=ns, r_cut=rcut_nn)
        tb = time.perf_counter() - t0
        nn_b_sweep.append(
            {
                "n_slices": ns,
                "h_z": period / ns,
                "n_states": rb.n_states,
                "memory_depth": rb.memory_depth,
                "beta_pi": rb.beta_pi,
                "rho": rb.rho,
                "loading": rb.loading_per_pitch,
                "rel_diff_bp_vs_a": _rel_err(rb.beta_pi, ra_nn.beta_pi),
                "rel_diff_rho_vs_a": _rel_err(rb.rho, ra_nn.rho),
                "time_s": tb,
            }
        )
    t0 = time.perf_counter()
    gcmc_nn = run_gcmc_1d(
        n_pitches=8,
        period=period,
        activity=z_nn,
        beta_w_fn=w_nn,
        pair_potential=pair_nn,
        n_steps=250_000,
        n_equil=40_000,
        seed=101,
        max_disp=0.6,
    )
    tg_nn = time.perf_counter() - t0
    gcmc_ti_nn = gcmc_ti_spreading_pressure(
        n_pitches=8,
        period=period,
        z_max=z_nn,
        beta_w_fn=w_nn,
        pair_potential=pair_nn,
        n_quad=10,
        n_steps=40_000,
        n_equil=10_000,
        seed=111,
        max_disp=0.6,
    )
    results["periodic_lj_nn"] = {
        "activity": z_nn,
        "r_cut": rcut_nn,
        "method_a": {
            "beta_pi": ra_nn.beta_pi,
            "rho": ra_nn.rho,
            "loading": ra_nn.loading_per_pitch,
            "time_s": ta_nn,
        },
        "method_b_sweep": nn_b_sweep,
        "gcmc": {
            "rho": gcmc_nn.rho,
            "rho_se": gcmc_nn.rho_se,
            "loading": gcmc_nn.loading_per_pitch,
            "time_s": tg_nn,
        },
        "gcmc_ti": {
            "beta_pi": gcmc_ti_nn.beta_pi,
            "beta_pi_se": gcmc_ti_nn.beta_pi_se,
        },
    }
    print(
        f"[4] Periodic LJ NN  | A: bp={ra_nn.beta_pi:.6f}, rho={ra_nn.rho:.6f} ({ta_nn*1e3:.1f} ms) | "
        f"B(32): bp={nn_b_sweep[-1]['beta_pi']:.6f}, rho={nn_b_sweep[-1]['rho']:.6f} "
        f"(states={nn_b_sweep[-1]['n_states']}, {nn_b_sweep[-1]['time_s']*1e3:.1f} ms) | "
        f"GCMC rho={gcmc_nn.rho:.6f}+/-{gcmc_nn.rho_se:.6f} | TI bp={gcmc_ti_nn.beta_pi:.6f}+/-{gcmc_ti_nn.beta_pi_se:.6f}"
    )

    # 5. Periodic LJ multi-neighbor / NNN (r_cut = 2.5 * sigma, high loading)
    rcut_nnn = 2.5 * sigma
    z_nnn = 3.5
    w_nnn = CosinePotential(amplitude=0.5, period=period)
    pair_nnn = TruncatedShiftedLJ(sigma=sigma, beta_eps=0.6, r_cut=rcut_nnn)
    t0 = time.perf_counter()
    ra_nnn = solve_continuous_transfer(
        period, z_nnn, w_nnn, pair_nnn, n_z=48, r_cut=rcut_nnn, compute_nnn=True
    )
    ta_nnn = time.perf_counter() - t0
    assert ra_nnn.nnn_linear_delta_beta_pi is not None
    assert ra_nnn.nnn_mayer_delta_beta_pi is not None

    nnn_b_sweep = []
    for ns in (12, 16, 20, 24):
        t0 = time.perf_counter()
        rb = solve_slab_transfer(period, z_nnn, w_nnn, pair_nnn, n_slices=ns, r_cut=rcut_nnn)
        tb = time.perf_counter() - t0
        nnn_b_sweep.append(
            {
                "n_slices": ns,
                "h_z": period / ns,
                "n_states": rb.n_states,
                "memory_depth": rb.memory_depth,
                "beta_pi": rb.beta_pi,
                "rho": rb.rho,
                "loading": rb.loading_per_pitch,
                "time_s": tb,
            }
        )
    t0 = time.perf_counter()
    gcmc_nnn = run_gcmc_1d(
        n_pitches=8,
        period=period,
        activity=z_nnn,
        beta_w_fn=w_nnn,
        pair_potential=pair_nnn,
        n_steps=250_000,
        n_equil=50_000,
        seed=202,
        max_disp=0.4,
    )
    tg_nnn = time.perf_counter() - t0
    gcmc_ti_nnn = gcmc_ti_spreading_pressure(
        n_pitches=8,
        period=period,
        z_max=z_nnn,
        beta_w_fn=w_nnn,
        pair_potential=pair_nnn,
        n_quad=12,
        n_steps=50_000,
        n_equil=12_000,
        seed=222,
        max_disp=0.4,
    )
    bp_lin = ra_nnn.beta_pi + ra_nnn.nnn_linear_delta_beta_pi
    bp_may = ra_nnn.beta_pi + ra_nnn.nnn_mayer_delta_beta_pi
    results["periodic_lj_nnn"] = {
        "activity": z_nnn,
        "r_cut": rcut_nnn,
        "method_a": {
            "beta_pi_nn": ra_nnn.beta_pi,
            "nnn_linear_delta": ra_nnn.nnn_linear_delta_beta_pi,
            "nnn_mayer_delta": ra_nnn.nnn_mayer_delta_beta_pi,
            "beta_pi_nnn_lin": bp_lin,
            "beta_pi_nnn_may": bp_may,
            "rho_nn": ra_nnn.rho,
            "loading_nn": ra_nnn.loading_per_pitch,
            "time_s": ta_nnn,
        },
        "method_b_sweep": nnn_b_sweep,
        "gcmc": {
            "rho": gcmc_nnn.rho,
            "rho_se": gcmc_nnn.rho_se,
            "loading": gcmc_nnn.loading_per_pitch,
            "time_s": tg_nnn,
        },
        "gcmc_ti": {
            "beta_pi": gcmc_ti_nnn.beta_pi,
            "beta_pi_se": gcmc_ti_nnn.beta_pi_se,
        },
    }
    print(
        f"[5] Periodic LJ NNN | A(NN): bp={ra_nnn.beta_pi:.6f}, A(+lin)={bp_lin:.6f}, A(+may)={bp_may:.6f} "
        f"| B(24): bp={nnn_b_sweep[-1]['beta_pi']:.6f}, rho={nnn_b_sweep[-1]['rho']:.6f} "
        f"(states={nnn_b_sweep[-1]['n_states']}, {nnn_b_sweep[-1]['time_s']:.2f} s) | "
        f"GCMC rho={gcmc_nnn.rho:.6f}+/-{gcmc_nnn.rho_se:.6f} | TI bp={gcmc_ti_nnn.beta_pi:.6f}+/-{gcmc_ti_nnn.beta_pi_se:.6f}"
    )

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_PATH}")


if __name__ == "__main__":
    main()
