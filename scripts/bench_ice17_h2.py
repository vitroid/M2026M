"""M2 validation benchmark: Classical H2 in 3D atomistic Ice XVII (C0) channel."""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
from typing import Any

from channel_f import (
    H2_MICHELS_EPS_KJ,
    H2_MICHELS_SIGMA,
    build_channel_potential_field,
    exact_henry_integral_per_pitch,
    fugacity_mpa_to_z3d,
    gcmc_3d_ti_pressure,
    lb_water_guest,
    make_c0te_lattice,
    make_ice17_exp_lattice,
    run_gcmc_3d,
    solve_continuous_transfer_3d,
    solve_slab_transfer_3d,
)
from channel_f.potentials import R_KJ_MOL_K

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_PATH = REPO_ROOT / "data" / "m2_ice17_h2_validation.json"


def _slim(res: Any) -> dict[str, Any]:
    d = asdict(res)
    return d


def main() -> None:
    T = 273.15
    sig_oh, eps_oh = lb_water_guest(H2_MICHELS_SIGMA, H2_MICHELS_EPS_KJ)
    sig_gg = H2_MICHELS_SIGMA
    eps_gg = H2_MICHELS_EPS_KJ
    r_cut_gg = 2.5 * sig_gg

    lat_c0 = make_c0te_lattice()
    field_c0 = build_channel_potential_field(lat_c0, xy_half_aa=2.3, h_xy_aa=0.10, n_z=60, lj_cutoff_aa=15.0)
    k_h_c0 = exact_henry_integral_per_pitch(field_c0, sig_oh, eps_oh, T, n_z=48, h_xy=0.10) / lat_c0.pitch_aa

    print("=== M2 Ice XVII (c0te) Classical H2 Benchmark (T = 273.15 K) ===")
    print(f"c0te: a=6.177, c=6.054 AA, rho={lat_c0.mass_density_g_cm3:.4f} g/cm^3, K_H={k_h_c0:.4f} AA^2")
    print(
        f"{'f[MPa]':>7} | {'A-3D dmu':>9} {'+NNN':>9} {'r_A':>6} {'<r>_A':>6} | "
        f"{'B1c dmu':>8} {'B1b dmu':>8} {'B3 dmu':>8} {'r_B3':>6} {'st_B3':>6} | "
        f"{'GCMC r':>13} {'<r>_MC':>6}"
    )
    print("-" * 124)

    fugacities = [10.0, 50.0, 200.0, 500.0, 1000.0, 2000.0, 5000.0]
    gcmc_points = {50.0, 200.0, 1000.0, 2000.0, 5000.0}
    scale_mu = (lat_c0.pitch_aa / lat_c0.z_waters) * (R_KJ_MOL_K * T)

    rows: list[dict[str, Any]] = []
    for f_mpa in fugacities:
        ra = solve_continuous_transfer_3d(
            field_c0, T, f_mpa, sig_oh, eps_oh, sig_gg, eps_gg, r_cut_gg,
            n_z=8, h_xy_quad=0.25, dw_cutoff_kt=10.0, use_screw_symmetry=True, compute_nnn=True,
        )
        rb1c = solve_slab_transfer_3d(
            field_c0, T, f_mpa, sig_oh, eps_oh, sig_gg, eps_gg, r_cut_gg,
            n_slices=16, n_substates=1, mode="substates", h_xy_quad=0.25, dw_cutoff_kt=10.0,
        )
        rb1b = solve_slab_transfer_3d(
            field_c0, T, f_mpa, sig_oh, eps_oh, sig_gg, eps_gg, r_cut_gg,
            n_slices=16, n_substates=1, mode="boltzmann_avg", h_xy_quad=0.25, dw_cutoff_kt=10.0,
        )
        rb3 = solve_slab_transfer_3d(
            field_c0, T, f_mpa, sig_oh, eps_oh, sig_gg, eps_gg, r_cut_gg,
            n_slices=16, n_substates=3, mode="substates", h_xy_quad=0.25, dw_cutoff_kt=10.0,
        )
        assert ra.nnn_mayer_delta_beta_pi is not None
        dmu_a_nnn = -scale_mu * (ra.beta_pi_aa_inv + ra.nnn_mayer_delta_beta_pi)

        gcmc_d: dict[str, Any] | None = None
        gcmc_str = f"{'--':>13}"
        rad_mc_str = f"{'--':>6}"
        if f_mpa in gcmc_points:
            mc = run_gcmc_3d(
                field_c0, n_pitches=6, temperature_k=T, fugacity_mpa=f_mpa,
                sigma_oh=sig_oh, eps_oh_kj=eps_oh,
                sigma_gg=sig_gg, eps_gg_kj=eps_gg, r_cut_gg=r_cut_gg,
                n_steps=180_000, n_equil=35_000, seed=400 + int(f_mpa),
            )
            gcmc_d = asdict(mc)
            gcmc_str = f"{mc.stoichiometry_r:6.4f}+/-{mc.stoichiometry_r_se:.4f}"
            rad_mc_str = f"{mc.mean_radius_aa:6.3f}"

        print(
            f"{f_mpa:7.1f} | {ra.delta_mu_w_kj_mol:9.4f} {dmu_a_nnn:9.4f} {ra.stoichiometry_r:6.4f} {ra.mean_radius_aa:6.3f} | "
            f"{rb1c.delta_mu_w_kj_mol:8.4f} {rb1b.delta_mu_w_kj_mol:8.4f} {rb3.delta_mu_w_kj_mol:8.4f} "
            f"{rb3.stoichiometry_r:6.4f} {rb3.n_states:6d} | {gcmc_str} {rad_mc_str}"
        )
        rows.append(
            {
                "fugacity_mpa": f_mpa,
                "a3d": _slim(ra),
                "a3d_nnn_may_dmu_kj_mol": dmu_a_nnn,
                "b3d_1_centroid": _slim(rb1c),
                "b3d_1_boltzmann_avg": _slim(rb1b),
                "b3d_3_substates": _slim(rb3),
                "gcmc": gcmc_d,
            }
        )

    # Independent GCMC-TI check at f = 2000 MPa
    ti_2000 = gcmc_3d_ti_pressure(
        field_c0, n_pitches=6, temperature_k=T, f_max_mpa=2000.0,
        sigma_oh=sig_oh, eps_oh_kj=eps_oh,
        sigma_gg=sig_gg, eps_gg_kj=eps_gg, r_cut_gg=r_cut_gg,
        f_min_mpa=1.0, n_quad=10, n_steps=80_000, n_equil=20_000, seed=901,
    )
    print(
        f"\nGCMC-TI (2000 MPa): delta_mu_w = {ti_2000.delta_mu_w_kj_mol:.4f} +/- {ti_2000.delta_mu_w_se:.4f} kJ/mol"
    )

    # Lattice sensitivity: c0te vs experimental empty Ice XVII (a=6.33, c=6.06)
    lat_exp = make_ice17_exp_lattice()
    field_exp = build_channel_potential_field(lat_exp, xy_half_aa=2.3, h_xy_aa=0.10, n_z=60, lj_cutoff_aa=15.0)
    k_h_exp = exact_henry_integral_per_pitch(field_exp, sig_oh, eps_oh, T, n_z=48, h_xy=0.10) / lat_exp.pitch_aa
    lat_sens = []
    for f_mpa in (200.0, 2000.0):
        ra_c0 = solve_continuous_transfer_3d(
            field_c0, T, f_mpa, sig_oh, eps_oh, sig_gg, eps_gg, r_cut_gg,
            n_z=8, h_xy_quad=0.25, dw_cutoff_kt=10.0, use_screw_symmetry=True, compute_nnn=True,
        )
        ra_ex = solve_continuous_transfer_3d(
            field_exp, T, f_mpa, sig_oh, eps_oh, sig_gg, eps_gg, r_cut_gg,
            n_z=8, h_xy_quad=0.25, dw_cutoff_kt=10.0, use_screw_symmetry=True, compute_nnn=True,
        )
        assert ra_c0.nnn_mayer_delta_beta_pi is not None and ra_ex.nnn_mayer_delta_beta_pi is not None
        dmu_c0 = -scale_mu * (ra_c0.beta_pi_aa_inv + ra_c0.nnn_mayer_delta_beta_pi)
        scale_ex = (lat_exp.pitch_aa / lat_exp.z_waters) * (R_KJ_MOL_K * T)
        dmu_ex = -scale_ex * (ra_ex.beta_pi_aa_inv + ra_ex.nnn_mayer_delta_beta_pi)
        print(
            f"Lattice sensitivity @ {f_mpa:6.1f} MPa: c0te dmu={dmu_c0:.4f} (r={ra_c0.stoichiometry_r:.4f}) "
            f"vs exp(6.33,6.06) dmu={dmu_ex:.4f} (r={ra_ex.stoichiometry_r:.4f})"
        )
        lat_sens.append(
            {
                "fugacity_mpa": f_mpa,
                "c0te_dmu_kj_mol": dmu_c0,
                "c0te_r": ra_c0.stoichiometry_r,
                "exp_dmu_kj_mol": dmu_ex,
                "exp_r": ra_ex.stoichiometry_r,
                "diff_dmu_kj_mol": dmu_ex - dmu_c0,
            }
        )

    payload = {
        "temperature_k": T,
        "guest": "H2_Michels",
        "sigma_oh_aa": sig_oh,
        "eps_oh_kj_mol": eps_oh,
        "sigma_gg_aa": sig_gg,
        "eps_gg_kj_mol": eps_gg,
        "r_cut_gg_aa": r_cut_gg,
        "c0te_density_g_cm3": lat_c0.mass_density_g_cm3,
        "c0te_K_H_aa2": k_h_c0,
        "exp_density_g_cm3": lat_exp.mass_density_g_cm3,
        "exp_K_H_aa2": k_h_exp,
        "henry_check_z_10mpa": fugacity_mpa_to_z3d(10.0, T) * k_h_c0,
        "isotherm_rows": rows,
        "gcmc_ti_2000mpa": {
            "f_max_mpa": ti_2000.f_max_mpa,
            "beta_pi_aa_inv": ti_2000.beta_pi_aa_inv,
            "beta_pi_se": ti_2000.beta_pi_se,
            "delta_mu_w_kj_mol": ti_2000.delta_mu_w_kj_mol,
            "delta_mu_w_se": ti_2000.delta_mu_w_se,
        },
        "lattice_sensitivity": lat_sens,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_PATH}")


if __name__ == "__main__":
    main()
