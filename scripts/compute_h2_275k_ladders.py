"""Step 3 (M3): Compute T = 275.0 K sII multi-occupancy ladder (vdwp.cage) and C0 channel isotherms.

Outputs:
- ``data/m3_sii_h2_275K.json``
- ``data/m3_c0_h2_275K.json``
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np

from vdwp import chempot
from vdwp.cage import (
    H2_MICHELS,
    build_cage_potential_field,
    cage_grand_potential_multi,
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
    make_ice17_exp_lattice,
    run_gcmc_3d,
    solve_continuous_transfer_3d,
    solve_slab_transfer_3d,
)
from channel_f.potentials import R_KJ_MOL_K
from channel_f.thermo_h2o import ThermoEOS275K

REPO_ROOT = Path(__file__).resolve().parent.parent
SII_OUT = REPO_ROOT / "data" / "m3_sii_h2_275K.json"
C0_OUT = REPO_ROOT / "data" / "m3_c0_h2_275K.json"


def compute_sii_ladder(temp_k: float, eos: ThermoEOS275K) -> dict[str, Any]:
    t0 = time.perf_counter()
    print(f"=== [1/2] sII (CS2 TIP4P/Ice) H2 multi-occupancy ladder @ T = {temp_k:.2f} K ===")
    cs2 = generate_tip4pice_lattice("CS2", seed=1)
    env12 = extract_cage_environment(cs2, cs2.cage_indices(12)[0])
    env16 = extract_cage_environment(cs2, cs2.cage_indices(16)[0])
    fld12 = build_cage_potential_field(env12, spacing_aa=0.10, ewald_alpha=0.36)
    fld16 = build_cage_potential_field(env16, spacing_aa=0.10, ewald_alpha=0.36)

    fft12 = double_occupancy_fft(fld12, H2_MICHELS, temp_k)
    fft16 = double_occupancy_fft(fld16, H2_MICHELS, temp_k)
    sis12 = multi_occupancy_sis(
        fld12, H2_MICHELS, temp_k, n_max=3, n_particles=8192, n_replicates=4, mcmc_steps=6, seed=27512
    )
    sis16 = multi_occupancy_sis(
        fld16, H2_MICHELS, temp_k, n_max=6, n_particles=16384, n_replicates=8, mcmc_steps=8, seed=27516
    )

    f12_map = {1: fft12.f1_a_kj, 2: fft12.f2_kj, 3: sis12.f_kj[3]}
    f16_map = {
        1: fft16.f1_a_kj,
        2: fft16.f2_kj,
        3: sis16.f_kj[3],
        4: sis16.f_kj[4],
        5: sis16.f_kj[5],
        6: sis16.f_kj[6],
    }
    print(f"5^12 f_n [kJ/mol]: " + ", ".join(f"n={k}:{v:.3f}" for k, v in f12_map.items()))
    print(f"5^12 6^4 f_n [kJ/mol]: " + ", ".join(f"n={k}:{v:.3f}" for k, v in f16_map.items()))
    print(f"SIS16 SE [kJ/mol]: " + ", ".join(f"n={k}:{sis16.se_kj[k]:.4f}" for k in range(1, 7)))

    # Diagnostic occupancy table at key pressures
    sample_p = [100.0, 200.0, 400.0, 600.0, 800.0, 1000.0]
    diag = []
    for p_mpa in sample_p:
        f_mpa = eos.h2_fugacity_mpa(p_mpa)
        mu_kj = chempot.ideal_gas_chemical_potential(temp_k, f_mpa * 1e6)
        om12, n12, p12 = cage_grand_potential_multi(temp_k, mu_kj, f12_map)
        om16, n16, p16 = cage_grand_potential_multi(temp_k, mu_kj, f16_map)
        r = (16.0 * n12 + 8.0 * n16) / 136.0
        dmu_occ = (16.0 * om12 + 8.0 * om16) / 136.0
        diag.append(
            {
                "P_MPa": p_mpa,
                "fugacity_MPa": f_mpa,
                "n12": n12,
                "n16": n16,
                "p12_3": p12[3],
                "p16_5": p16[5],
                "p16_6": p16[6],
                "r": r,
                "dmu_occ_kj_mol": dmu_occ,
            }
        )
        print(
            f"  P={p_mpa:6.1f} MPa (f={f_mpa:9.1f}): <n12>={n12:.3f} (p3={p12[3]:.4f}), "
            f"<n16>={n16:.3f} (p5={p16[5]:.4f}, p6={p16[6]:.4f}), r={r:.4f}, dmu_occ={dmu_occ:.3f}"
        )

    elapsed = time.perf_counter() - t0
    print(f"sII ladder completed in {elapsed:.1f} s\n")
    return {
        "temperature_k": temp_k,
        "guest": "H2_Michels",
        "water_model": "TIP4P/Ice (CS2, seed=1)",
        "f12_kj": {str(k): float(v) for k, v in f12_map.items()},
        "f16_kj": {str(k): float(v) for k, v in f16_map.items()},
        "sis12_se_kj": {str(k): float(sis12.se_kj[k]) for k in range(1, 4)},
        "sis16_se_kj": {str(k): float(sis16.se_kj[k]) for k in range(1, 7)},
        "diagnostics": diag,
        "elapsed_s": elapsed,
    }


def compute_c0_isotherms(temp_k: float, eos: ThermoEOS275K) -> dict[str, Any]:
    t0 = time.perf_counter()
    print(f"=== [2/2] C0 (Ice XVII) H2 isotherms @ T = {temp_k:.2f} K ===")
    sig_oh, eps_oh = lb_water_guest(H2_MICHELS_SIGMA, H2_MICHELS_EPS_KJ)
    sig_gg = H2_MICHELS_SIGMA
    eps_gg = H2_MICHELS_EPS_KJ
    r_cut_gg = 2.5 * sig_gg

    f_max = eos.h2_fugacity_mpa(1050.0)
    f_grid = np.geomspace(1.0, f_max, 36)
    print(f"Fugacity grid: {f_grid[0]:.1f} .. {f_grid[-1]:.1f} MPa ({len(f_grid)} points)")

    out: dict[str, Any] = {
        "temperature_k": temp_k,
        "guest": "H2_Michels",
        "r_cut_gg_aa": r_cut_gg,
        "lattices": {},
    }

    for lat_key, lat_fn in (("c0te", make_c0te_lattice), ("ice17_exp", make_ice17_exp_lattice)):
        lat = lat_fn()
        field = build_channel_potential_field(lat, xy_half_aa=2.3, h_xy_aa=0.10, n_z=60, lj_cutoff_aa=15.0)
        scale_mu = (lat.pitch_aa / lat.z_waters) * (R_KJ_MOL_K * temp_k)
        rows = []
        b1b_ns = 16 if lat_key == "c0te" else 12
        b1b_up = 40.0 if lat_key == "c0te" else 20.0
        for f_mpa in f_grid:
            f_val = float(f_mpa)
            ra = solve_continuous_transfer_3d(
                field, temp_k, f_val, sig_oh, eps_oh, sig_gg, eps_gg, r_cut_gg,
                n_z=8, h_xy_quad=0.25, dw_cutoff_kt=10.0, use_screw_symmetry=True, compute_nnn=True,
            )
            rb1b = solve_slab_transfer_3d(
                field, temp_k, f_val, sig_oh, eps_oh, sig_gg, eps_gg, r_cut_gg,
                n_slices=b1b_ns, n_substates=1, mode="boltzmann_avg",
                h_xy_quad=0.25, dw_cutoff_kt=10.0, u_prune=b1b_up,
            )
            assert ra.nnn_mayer_delta_beta_pi is not None
            assert ra.nnn_linear_delta_beta_pi is not None
            dmu_a_nnn = -scale_mu * (ra.beta_pi_aa_inv + ra.nnn_mayer_delta_beta_pi)
            dmu_a_lin = -scale_mu * (ra.beta_pi_aa_inv + ra.nnn_linear_delta_beta_pi)
            rows.append(
                {
                    "fugacity_MPa": f_val,
                    "a3d_dmu_nn_kj_mol": ra.delta_mu_w_kj_mol,
                    "a3d_dmu_nnn_may_kj_mol": dmu_a_nnn,
                    "a3d_dmu_nnn_lin_kj_mol": dmu_a_lin,
                    "a3d_r": ra.stoichiometry_r,
                    "a3d_mean_radius_aa": ra.mean_radius_aa,
                    "a3d_beta_pi_nn": ra.beta_pi_aa_inv,
                    "a3d_nnn_may_delta_bp": ra.nnn_mayer_delta_beta_pi,
                    "b1b_dmu_kj_mol": rb1b.delta_mu_w_kj_mol,
                    "b1b_r": rb1b.stoichiometry_r,
                    "b1b_mean_radius_aa": rb1b.mean_radius_aa,
                    "b1b_n_states": rb1b.n_states,
                }
            )
        # Print key summary rows
        print(f"Lattice {lat_key} (a={lat.cell[0,0]:.3f}, c={lat.pitch_aa:.3f}, rho={lat.mass_density_g_cm3:.4f}):")
        for idx in (0, 10, 20, 27, 31, 35):
            row = rows[idx]
            print(
                f"  f={row['fugacity_MPa']:10.1f} MPa | A(NN)={row['a3d_dmu_nn_kj_mol']:8.4f} "
                f"A(+may)={row['a3d_dmu_nnn_may_kj_mol']:8.4f} r_A={row['a3d_r']:.4f} | "
                f"B1b={row['b1b_dmu_kj_mol']:8.4f} r_B={row['b1b_r']:.4f} <r>={row['a3d_mean_radius_aa']:.3f}"
            )

        # High-fugacity cross-check with independent 3D GCMC on c0te
        gcmc_checks = []
        if lat_key == "c0te":
            for f_chk in (1.0e4, 1.0e5, 4.0e5):
                ra = solve_continuous_transfer_3d(
                    field, temp_k, f_chk, sig_oh, eps_oh, sig_gg, eps_gg, r_cut_gg,
                    n_z=8, h_xy_quad=0.25, dw_cutoff_kt=10.0, use_screw_symmetry=True, compute_nnn=True,
                )
                rb1b = solve_slab_transfer_3d(
                    field, temp_k, f_chk, sig_oh, eps_oh, sig_gg, eps_gg, r_cut_gg,
                    n_slices=16, n_substates=1, mode="boltzmann_avg", h_xy_quad=0.25, dw_cutoff_kt=10.0,
                )
                mc = run_gcmc_3d(
                    field, n_pitches=6, temperature_k=temp_k, fugacity_mpa=f_chk,
                    sigma_oh=sig_oh, eps_oh_kj=eps_oh,
                    sigma_gg=sig_gg, eps_gg_kj=eps_gg, r_cut_gg=r_cut_gg,
                    n_steps=200_000, n_equil=40_000, seed=7000 + int(math.log10(f_chk) * 100),
                )
                assert ra.nnn_mayer_delta_beta_pi is not None
                dmu_a_nnn = -scale_mu * (ra.beta_pi_aa_inv + ra.nnn_mayer_delta_beta_pi)
                print(
                    f"  [GCMC check] f={f_chk:9.1f} MPa | A(+may) dmu={dmu_a_nnn:.4f}, r={ra.stoichiometry_r:.4f} | "
                    f"B1b dmu={rb1b.delta_mu_w_kj_mol:.4f}, r={rb1b.stoichiometry_r:.4f} | "
                    f"GCMC r={mc.stoichiometry_r:.4f}+/-{mc.stoichiometry_r_se:.4f}, <r>={mc.mean_radius_aa:.3f} "
                    f"(acc ins={mc.accept_insert:.3f})"
                )
                gcmc_checks.append(
                    {
                        "fugacity_MPa": f_chk,
                        "a3d_dmu_nn": ra.delta_mu_w_kj_mol,
                        "a3d_dmu_nnn_may": dmu_a_nnn,
                        "a3d_r": ra.stoichiometry_r,
                        "a3d_mean_radius": ra.mean_radius_aa,
                        "b1b_dmu": rb1b.delta_mu_w_kj_mol,
                        "b1b_r": rb1b.stoichiometry_r,
                        "b1b_mean_radius": rb1b.mean_radius_aa,
                        "gcmc_r": mc.stoichiometry_r,
                        "gcmc_r_se": mc.stoichiometry_r_se,
                        "gcmc_mean_radius": mc.mean_radius_aa,
                        "gcmc_mean_radius_se": mc.mean_radius_se,
                        "gcmc_acc_ins": mc.accept_insert,
                    }
                )

        out["lattices"][lat_key] = {
            "a_aa": float(lat.cell[0, 0]),
            "c_aa": float(lat.pitch_aa),
            "z_waters": lat.z_waters,
            "mass_density_g_cm3": float(lat.mass_density_g_cm3),
            "molar_volume_cm3_mol": float(lat.volume_aa3 / lat.z_waters * 0.602214076),
            "rows": rows,
            "gcmc_checks": gcmc_checks,
        }

    out["elapsed_s"] = time.perf_counter() - t0
    print(f"C0 isotherms completed in {out['elapsed_s']:.1f} s\n")
    return out


def main() -> None:
    eos = ThermoEOS275K.load()
    temp_k = eos.temperature_k

    if SII_OUT.exists():
        print(f"Reusing existing {SII_OUT}")
    else:
        sii_data = compute_sii_ladder(temp_k, eos)
        SII_OUT.parent.mkdir(parents=True, exist_ok=True)
        SII_OUT.write_text(json.dumps(sii_data, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote {SII_OUT}")

    c0_data = compute_c0_isotherms(temp_k, eos)
    C0_OUT.write_text(json.dumps(c0_data, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {C0_OUT}")


if __name__ == "__main__":
    main()
