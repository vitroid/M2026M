"""Compute 250-300 K (5 K steps, 11 temperatures) sII multi-occupancy and C0 channel isotherms.

- Reuses ``data/m3_sii_h2_275K.json`` (``exp_h2_sii``) and ``data/m3_c0_h2_275K.json``
  (``c0te``) verbatim at ``T = 275.0 K`` for exact continuity with M3 / Phase 2B.
- Parallelizes the remaining 10 temperatures across ``ProcessPoolExecutor`` workers.
- At endpoint anchors ``T = 250.0 K`` and ``300.0 K``, also runs Method B-3D
  (``boltzmann_avg``) across all 36 fugacity points and one independent 3D GCMC
  cross-check at ``f = 50,000 MPa``.

Outputs: ``data/m4_h2_250_300K.json``.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import math
import os
from pathlib import Path
import time
from typing import Any

import numpy as np

from vdwp.cage import (
    H2_MICHELS,
    build_cage_potential_field,
    double_occupancy_fft,
    extract_cage_environment,
    generate_tip4pice_lattice,
    multi_occupancy_sis,
)

from channel_f import (
    H2_MICHELS_EPS_KJ,
    H2_MICHELS_SIGMA,
    build_channel_potential_field,
    lb_water_guest,
    make_c0te_lattice,
    run_gcmc_3d,
    solve_continuous_transfer_3d,
    solve_slab_transfer_3d,
)
from channel_f.potentials import R_KJ_MOL_K
from channel_f.thermo_h2o import VW_SII_EXP_CM3_MOL, ThermoEOS275K

REPO_ROOT = Path(__file__).resolve().parent.parent
EOS_PATH = REPO_ROOT / "data" / "eos_h2_water_250_300K.json"
M3_SII_PATH = REPO_ROOT / "data" / "m3_sii_h2_275K.json"
M3_C0_PATH = REPO_ROOT / "data" / "m3_c0_h2_275K.json"
OUT_PATH = REPO_ROOT / "data" / "m4_h2_250_300K.json"

H2O_MOLAR_MASS = 18.01528
RHO_SII_EXP = H2O_MOLAR_MASS / VW_SII_EXP_CM3_MOL
ANCHOR_TEMPS = {250.0, 300.0}


def _compute_one_temperature(temp_k: float, eos_entry: dict[str, Any]) -> dict[str, Any]:
    t0 = time.perf_counter()
    eos = ThermoEOS275K.from_dict(eos_entry)

    # 1. sII (exp_h2_sii, v0 = 22.15 cm^3/mol) multi-occupancy ladder
    cs2 = generate_tip4pice_lattice("CS2", seed=1, density=RHO_SII_EXP)
    a_cell_aa = float(cs2.cell[0, 0] / 2.0)
    env12 = extract_cage_environment(cs2, cs2.cage_indices(12)[0])
    env16 = extract_cage_environment(cs2, cs2.cage_indices(16)[0])
    fld12 = build_cage_potential_field(env12, spacing_aa=0.10, ewald_alpha=0.36)
    fld16 = build_cage_potential_field(env16, spacing_aa=0.10, ewald_alpha=0.36)

    t_int = int(round(temp_k))
    fft12 = double_occupancy_fft(fld12, H2_MICHELS, temp_k)
    fft16 = double_occupancy_fft(fld16, H2_MICHELS, temp_k)
    sis12 = multi_occupancy_sis(
        fld12, H2_MICHELS, temp_k, n_max=3, n_particles=8192, n_replicates=4, mcmc_steps=6, seed=t_int * 100 + 12
    )
    sis16 = multi_occupancy_sis(
        fld16, H2_MICHELS, temp_k, n_max=6, n_particles=16384, n_replicates=8, mcmc_steps=8, seed=t_int * 100 + 16
    )
    sii_entry = {
        "v0_cm3_mol": VW_SII_EXP_CM3_MOL,
        "density_g_cm3": RHO_SII_EXP,
        "a_cell_aa": a_cell_aa,
        "f12_kj": {"1": float(fft12.f1_a_kj), "2": float(fft12.f2_kj), "3": float(sis12.f_kj[3])},
        "f16_kj": {
            "1": float(fft16.f1_a_kj),
            "2": float(fft16.f2_kj),
            "3": float(sis16.f_kj[3]),
            "4": float(sis16.f_kj[4]),
            "5": float(sis16.f_kj[5]),
            "6": float(sis16.f_kj[6]),
        },
        "sis12_se_kj": {str(k): float(sis12.se_kj[k]) for k in range(1, 4)},
        "sis16_se_kj": {str(k): float(sis16.se_kj[k]) for k in range(1, 7)},
    }

    # 2. C0 (c0te) channel isotherm via A-3D (+NNN Mayer) + B-3D at anchor temps
    sig_oh, eps_oh = lb_water_guest(H2_MICHELS_SIGMA, H2_MICHELS_EPS_KJ)
    sig_gg = H2_MICHELS_SIGMA
    eps_gg = H2_MICHELS_EPS_KJ
    r_cut_gg = 2.5 * sig_gg

    lat = make_c0te_lattice()
    field = build_channel_potential_field(lat, xy_half_aa=2.3, h_xy_aa=0.10, n_z=60, lj_cutoff_aa=15.0)
    scale_mu = (lat.pitch_aa / lat.z_waters) * (R_KJ_MOL_K * temp_k)

    f_max = eos.h2_fugacity_mpa(1050.0)
    f_grid = np.geomspace(1.0, f_max, 36)
    run_b1b = temp_k in ANCHOR_TEMPS

    rows: list[dict[str, Any]] = []
    for f_mpa in f_grid:
        f_val = float(f_mpa)
        ra = solve_continuous_transfer_3d(
            field, temp_k, f_val, sig_oh, eps_oh, sig_gg, eps_gg, r_cut_gg,
            n_z=8, h_xy_quad=0.25, dw_cutoff_kt=10.0, use_screw_symmetry=True, compute_nnn=True,
        )
        assert ra.nnn_mayer_delta_beta_pi is not None
        assert ra.nnn_linear_delta_beta_pi is not None
        dmu_a_nnn = -scale_mu * (ra.beta_pi_aa_inv + ra.nnn_mayer_delta_beta_pi)
        dmu_a_lin = -scale_mu * (ra.beta_pi_aa_inv + ra.nnn_linear_delta_beta_pi)
        row: dict[str, Any] = {
            "fugacity_MPa": f_val,
            "a3d_dmu_nn_kj_mol": float(ra.delta_mu_w_kj_mol),
            "a3d_dmu_nnn_may_kj_mol": float(dmu_a_nnn),
            "a3d_dmu_nnn_lin_kj_mol": float(dmu_a_lin),
            "a3d_r": float(ra.stoichiometry_r),
            "a3d_mean_radius_aa": float(ra.mean_radius_aa),
            "a3d_beta_pi_nn": float(ra.beta_pi_aa_inv),
            "a3d_nnn_may_delta_bp": float(ra.nnn_mayer_delta_beta_pi),
        }
        if run_b1b:
            rb1b = solve_slab_transfer_3d(
                field, temp_k, f_val, sig_oh, eps_oh, sig_gg, eps_gg, r_cut_gg,
                n_slices=16, n_substates=1, mode="boltzmann_avg",
                h_xy_quad=0.25, dw_cutoff_kt=10.0, u_prune=40.0,
            )
            row["b1b_dmu_kj_mol"] = float(rb1b.delta_mu_w_kj_mol)
            row["b1b_r"] = float(rb1b.stoichiometry_r)
            row["b1b_mean_radius_aa"] = float(rb1b.mean_radius_aa)
            row["b1b_n_states"] = int(rb1b.n_states)
        rows.append(row)

    # 3. Independent 3D GCMC check at anchor endpoints (f = 50,000 MPa)
    gcmc_checks: list[dict[str, Any]] = []
    if run_b1b:
        f_chk = 5.0e4
        ra_c = solve_continuous_transfer_3d(
            field, temp_k, f_chk, sig_oh, eps_oh, sig_gg, eps_gg, r_cut_gg,
            n_z=8, h_xy_quad=0.25, dw_cutoff_kt=10.0, use_screw_symmetry=True, compute_nnn=True,
        )
        rb_c = solve_slab_transfer_3d(
            field, temp_k, f_chk, sig_oh, eps_oh, sig_gg, eps_gg, r_cut_gg,
            n_slices=16, n_substates=1, mode="boltzmann_avg",
            h_xy_quad=0.25, dw_cutoff_kt=10.0, u_prune=40.0,
        )
        mc = run_gcmc_3d(
            field, n_pitches=6, temperature_k=temp_k, fugacity_mpa=f_chk,
            sigma_oh=sig_oh, eps_oh_kj=eps_oh,
            sigma_gg=sig_gg, eps_gg_kj=eps_gg, r_cut_gg=r_cut_gg,
            n_steps=160_000, n_equil=30_000, seed=t_int * 100 + 50,
        )
        assert ra_c.nnn_mayer_delta_beta_pi is not None
        dmu_a_c = -scale_mu * (ra_c.beta_pi_aa_inv + ra_c.nnn_mayer_delta_beta_pi)
        # Also compute exact Gibbs-Duhem spline derivative r at f_chk
        from scipy.interpolate import CubicSpline

        ln_f_arr = np.log(np.array([r["fugacity_MPa"] for r in rows], dtype=np.float64))
        dmu_arr = np.array([r["a3d_dmu_nnn_may_kj_mol"] for r in rows], dtype=np.float64)
        dmu_sp = CubicSpline(ln_f_arr, dmu_arr, bc_type="natural")
        r_gd_nnn = float(-dmu_sp.derivative(1)(math.log(f_chk)) / (R_KJ_MOL_K * temp_k))
        gcmc_checks.append(
            {
                "fugacity_MPa": f_chk,
                "a3d_dmu_nn": float(ra_c.delta_mu_w_kj_mol),
                "a3d_dmu_nnn_may": float(dmu_a_c),
                "a3d_r": float(ra_c.stoichiometry_r),
                "a3d_r_gd_nnn": r_gd_nnn,
                "a3d_mean_radius": float(ra_c.mean_radius_aa),
                "b1b_dmu": float(rb_c.delta_mu_w_kj_mol),
                "b1b_r": float(rb_c.stoichiometry_r),
                "b1b_mean_radius": float(rb_c.mean_radius_aa),
                "gcmc_r": float(mc.stoichiometry_r),
                "gcmc_r_se": float(mc.stoichiometry_r_se),
                "gcmc_mean_radius": float(mc.mean_radius_aa),
                "gcmc_mean_radius_se": float(mc.mean_radius_se),
                "gcmc_acc_ins": float(mc.accept_insert),
            }
        )

    elapsed = time.perf_counter() - t0
    return {
        "temperature_k": temp_k,
        "source": "computed_m4",
        "sii_exp_h2": sii_entry,
        "c0_c0te_rows": rows,
        "gcmc_checks": gcmc_checks,
        "elapsed_s": elapsed,
    }


def main() -> None:
    t_all = time.perf_counter()
    eos_all = json.loads(EOS_PATH.read_text(encoding="utf-8"))
    temps = [float(t) for t in eos_all["temperatures_k"]]
    m3_sii = json.loads(M3_SII_PATH.read_text(encoding="utf-8"))
    m3_c0 = json.loads(M3_C0_PATH.read_text(encoding="utf-8"))

    by_temp: dict[str, Any] = {}
    todo: list[float] = []
    for temp_k in temps:
        t_key = f"{temp_k:.1f}"
        if temp_k == 275.0:
            by_temp[t_key] = {
                "temperature_k": 275.0,
                "source": "reused_m3_exact",
                "sii_exp_h2": m3_sii["variants"]["exp_h2_sii"],
                "c0_c0te_rows": m3_c0["lattices"]["c0te"]["rows"],
                "gcmc_checks": m3_c0["lattices"]["c0te"]["gcmc_checks"],
                "elapsed_s": 0.0,
            }
            print(f"[reuse] T = 275.0 K loaded verbatim from M3 JSONs")
        else:
            todo.append(temp_k)

    max_workers = min(6, os.cpu_count() or 4, len(todo))
    print(f"Launching {len(todo)} temperatures across {max_workers} worker processes...")
    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        futs = {
            pool.submit(_compute_one_temperature, t, eos_all["by_temperature"][f"{t:.1f}"]): t
            for t in todo
        }
        for fut in as_completed(futs):
            t = futs[fut]
            res = fut.result()
            t_key = f"{t:.1f}"
            by_temp[t_key] = res
            gcmc_msg = ""
            if res["gcmc_checks"]:
                gc = res["gcmc_checks"][0]
                z = (gc["a3d_r_gd_nnn"] - gc["gcmc_r"]) / gc["gcmc_r_se"]
                gcmc_msg = (
                    f" | GCMC@50GPa r_GD={gc['a3d_r_gd_nnn']:.4f} vs "
                    f"{gc['gcmc_r']:.4f}+/-{gc['gcmc_r_se']:.4f} ({z:+.2f} SE)"
                )
            print(
                f"  [done] T={t:5.1f} K in {res['elapsed_s']:5.1f} s "
                f"| f_max={res['c0_c0te_rows'][-1]['fugacity_MPa']:9.1f} MPa"
                f"{gcmc_msg}",
                flush=True,
            )

    payload: dict[str, Any] = {
        "temperatures_k": temps,
        "guest": "H2_Michels",
        "sii_model": "exp_h2_sii (v0=22.15 cm^3/mol, a=17.09757 AA, TIP4P/Ice seed=1)",
        "c0_model": "c0te (a=6.177, c=6.054 AA, v0=20.078556 cm^3/mol, A-3D+NNN Mayer)",
        "anchor_temps_b1b_gcmc": sorted(ANCHOR_TEMPS),
        "by_temperature": {f"{t:.1f}": by_temp[f"{t:.1f}"] for t in temps},
        "total_elapsed_s": time.perf_counter() - t_all,
    }
    OUT_PATH.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_PATH} in {payload['total_elapsed_s']:.1f} s")


if __name__ == "__main__":
    main()
