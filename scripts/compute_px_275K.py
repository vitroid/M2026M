"""Step 4 (M3): Compute and plot the self-consistent T = 275.0 K H2-H2O P-x (and P-r) phase diagram.

Primary physical baseline:
- Pure liquid water (L_w, pure-water solidification excluded; IAPWS-95 compressible)
- 0D cage hydrate sII: self-consistent experimental H2-sII volume (a=17.098 AA,
  v0=22.15 cm^3/mol, TIP4P/Ice multi-occupancy 5^12 n<=3, 5^12 6^4 n<=6)
- 1D channel hydrate C0 (Ice XVII): c0te (a=6.177, c=6.054 AA, v0=20.08 cm^3/mol,
  Method A-3D + NNN Mayer, dmu0_C0=1.58 kJ/mol)
- Pure H2 fluid (NIST Leachman 2009 normal-H2 EOS)
- Murnaghan solid compressibility K0 = 9.0 GPa, K' = 4.0.
- Stops before C1 (filled ice II).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from channel_f.phase_diagram import (
    C0ChannelPhase,
    InvariantLine,
    IsothermalSlice,
    LiquidWaterPhase,
    SIIHydratePhase,
    compute_px_phase_diagram,
)
from channel_f.thermo_h2o import (
    DEFAULT_DH0_ICE_C0_KJ_MOL,
    DEFAULT_DMU0_C0_KJ_MOL,
    DEFAULT_K0_MPA,
    VW_C0TE_CM3_MOL,
    VW_ICE17_EXP_CM3_MOL,
    VW_SII_CM3_MOL,
    VW_SII_EXP_CM3_MOL,
    ThermoEOS275K,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
SII_PATH = REPO_ROOT / "data" / "m3_sii_h2_275K.json"
C0_PATH = REPO_ROOT / "data" / "m3_c0_h2_275K.json"
OUT_JSON = REPO_ROOT / "data" / "m3_px_275K_summary.json"
FIG_PNG = REPO_ROOT / "figures" / "fig_h2_px_275K.png"
FIG_PDF = REPO_ROOT / "figures" / "fig_h2_px_275K.pdf"

D_MU0_SII = 0.8838  # SII_PP72 [kJ/mol] vs ice Ih at T0 = 273.15 K, P = 0


def _inv_to_dict(inv: InvariantLine) -> dict[str, Any]:
    return {
        "label": inv.label,
        "P_MPa": inv.p_mpa,
        "fugacity_MPa": inv.f_mpa,
        "phases": list(inv.phases),
        "r_values": [None if v is None else float(v) for v in inv.r_values],
        "x_values": [float(v) for v in inv.x_values],
    }


def _sii_variant_data(sii_data: dict[str, Any], variant: str) -> tuple[dict[int, float], dict[int, float], float]:
    if "variants" in sii_data and variant in sii_data["variants"]:
        vd = sii_data["variants"][variant]
        f12 = {int(k): float(v) for k, v in vd["f12_kj"].items()}
        f16 = {int(k): float(v) for k, v in vd["f16_kj"].items()}
        return f12, f16, float(vd["v0_cm3_mol"])
    f12 = {int(k): float(v) for k, v in sii_data["f12_kj"].items()}
    f16 = {int(k): float(v) for k, v in sii_data["f16_kj"].items()}
    return f12, f16, VW_SII_CM3_MOL


def _run_variant(
    eos: ThermoEOS275K,
    sii_data: dict[str, Any],
    c0_data: dict[str, Any],
    p_grid: np.ndarray,
    sii_variant: str = "exp_h2_sii",
    lattice_key: str = "c0te",
    dmu_key: str = "a3d_dmu_nnn_may_kj_mol",
    r_key: str = "a3d_r",
    dmu0_c0: float = DEFAULT_DMU0_C0_KJ_MOL,
    k0_mpa: float | None = DEFAULT_K0_MPA,
) -> tuple[list[IsothermalSlice], list[InvariantLine], SIIHydratePhase, C0ChannelPhase]:
    f12, f16, v0_sii = _sii_variant_data(sii_data, sii_variant)
    v0_c0 = VW_C0TE_CM3_MOL if lattice_key == "c0te" else VW_ICE17_EXP_CM3_MOL
    rows = c0_data["lattices"][lattice_key]["rows"]

    lw = LiquidWaterPhase()
    sii = SIIHydratePhase(
        eos=eos,
        f12_kj=f12,
        f16_kj=f16,
        dmu0_kj_mol=D_MU0_SII,
        v0_cm3_mol=v0_sii,
        k0_mpa=k0_mpa,
    )
    c0 = C0ChannelPhase.from_isotherm_rows(
        eos=eos,
        rows=rows,
        dmu_key=dmu_key,
        r_key=r_key,
        dmu0_kj_mol=dmu0_c0,
        v0_cm3_mol=v0_c0,
        k0_mpa=k0_mpa,
        dh0_ice_kj_mol=DEFAULT_DH0_ICE_C0_KJ_MOL,
    )
    slices, invs = compute_px_phase_diagram(p_grid, [lw, sii, c0], eos)
    return slices, invs, sii, c0


def _collect_sail_curve(
    slices: list[IsothermalSlice], phase_name: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    ps, xl, xh, rl, rh = [], [], [], [], []
    for sl in slices:
        for seg in sl.segments:
            if seg.phase == phase_name:
                ps.append(sl.p_mpa)
                xl.append(seg.x_lo)
                xh.append(seg.x_hi)
                rl.append(seg.r_lo)
                rh.append(seg.r_hi)
                break
    return np.array(ps), np.array(xl), np.array(xh), np.array(rl), np.array(rh)


def _format_label(label: str) -> str:
    return (
        label.replace("Lw", r"$L_w$")
        .replace("C0", r"$C_0$")
        .replace("F", r"$F$")
        .replace("+", " + ")
    )


def main() -> None:
    eos = ThermoEOS275K.load()
    sii_data = json.loads(SII_PATH.read_text(encoding="utf-8"))
    c0_data = json.loads(C0_PATH.read_text(encoding="utf-8"))

    # Coarse grid + dense refinement across the sII-C0 transition band
    p_base = np.linspace(5.0, 1000.0, 200)
    p_fine = np.linspace(520.0, 740.0, 89)
    p_grid = np.unique(np.concatenate([p_base, p_fine]))

    print("=== Computing Self-Consistent T = 275.0 K H2-H2O P-x Phase Diagram ===")
    base_slices, base_invs, base_sii, base_c0 = _run_variant(eos, sii_data, c0_data, p_grid)
    print("Primary baseline (exp_h2_sii v0=22.15 + c0te A-3D+NNN, dmu0_C0=1.58, K0=9 GPa):")
    for inv in base_invs:
        print(
            f"  {inv.label:14s}: P = {inv.p_mpa:6.2f} MPa (f = {inv.f_mpa:10.1f} MPa), "
            f"r = {[None if v is None else round(v, 4) for v in inv.r_values]}, "
            f"x = {[round(v, 4) for v in inv.x_values]}"
        )

    # Sensitivity 1: Method B-3D (boltzmann_avg) vs Method A-3D (+NNN)
    b1b_slices, b1b_invs, _, _ = _run_variant(
        eos, sii_data, c0_data, p_grid, dmu_key="b1b_dmu_kj_mol", r_key="b1b_r"
    )
    print("\nMethod B-3D (boltzmann_avg, c0te):")
    for inv in b1b_invs:
        print(f"  {inv.label:14s}: P = {inv.p_mpa:6.2f} MPa, x = {[round(v, 4) for v in inv.x_values]}")

    # Sensitivity 2: Uncontracted TIP4P/Ice empty sII (v0=23.04)
    _, uncont_invs, _, _ = _run_variant(eos, sii_data, c0_data, p_grid, sii_variant="tip4pice_empty")
    print("\nUncontracted TIP4P/Ice empty sII (v0=23.04):")
    for inv in uncont_invs:
        print(f"  {inv.label:14s}: P = {inv.p_mpa:6.2f} MPa, x = {[round(v, 4) for v in inv.x_values]}")

    # Sensitivity 3: Empty C0 stability offset vs sII (0.40, 0.70, 1.00 kJ/mol)
    dmu0_variants = {}
    print("\nEmpty C0 stability sensitivity (exp_h2_sii + c0te, A-3D+NNN):")
    for dmu0_diff in (0.40, 0.70, 1.00):
        dmu0_val = D_MU0_SII + dmu0_diff
        _, invs_d, _, _ = _run_variant(eos, sii_data, c0_data, p_grid, dmu0_c0=dmu0_val)
        dmu0_variants[f"{dmu0_diff:.2f}"] = [_inv_to_dict(inv) for inv in invs_d]
        txt = ", ".join(f"{inv.label}@{inv.p_mpa:.1f}MPa" for inv in invs_d)
        print(f"  dmu0(C0-sII) = +{dmu0_diff:.2f} kJ/mol: {txt}")

    # Sensitivity 4: Experimental empty Ice XVII lattice (a=6.33, c=6.06)
    exp_slices, exp_invs, _, _ = _run_variant(eos, sii_data, c0_data, p_grid, lattice_key="ice17_exp")
    print("\nLattice sensitivity (ice17_exp a=6.33, c=6.06, dmu0_C0=1.58):")
    for inv in exp_invs:
        print(f"  {inv.label:14s}: P = {inv.p_mpa:6.2f} MPa, x = {[round(v, 4) for v in inv.x_values]}")

    # Sensitivity 5: Incompressible solids (K0 = inf) vs K0 = 9 GPa
    _, incomp_invs, _, _ = _run_variant(eos, sii_data, c0_data, p_grid, k0_mpa=None)
    print("\nCompressibility sensitivity (incompressible solids, IAPWS-95 liquid compressible):")
    for inv in incomp_invs:
        print(f"  {inv.label:14s}: P = {inv.p_mpa:6.2f} MPa, x = {[round(v, 4) for v in inv.x_values]}")

    # === Plot publication-grade 3-panel figure ===
    plt.rcParams.update({"font.size": 9.5, "axes.labelsize": 10.5, "axes.titlesize": 10.5})
    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.6), gridspec_kw={"width_ratios": [1.2, 1.05, 1.0]})

    p_sii, xl_sii, xh_sii, rl_sii, rh_sii = _collect_sail_curve(base_slices, "sII")
    p_c0, xl_c0, xh_c0, rl_c0, rh_c0 = _collect_sail_curve(base_slices, "C0")

    # Panel (a): Full P-x phase diagram at 275 K (all labels computed dynamically!)
    ax = axes[0]
    if p_sii.size > 0:
        ax.fill_betweenx(p_sii, xl_sii, xh_sii, color="#4C78A8", alpha=0.82, label=r"sII (0D cages, $v_0=22.15\,\mathrm{cm^3/mol}$)")
        ax.plot(xl_sii, p_sii, color="#234A73", lw=1.2)
        ax.plot(xh_sii, p_sii, color="#234A73", lw=1.2)
    if p_c0.size > 0:
        ax.fill_betweenx(p_c0, xl_c0, xh_c0, color="#E45756", alpha=0.82, label=r"$C_0$ (1D channel)")
        ax.plot(xl_c0, p_c0, color="#8C2323", lw=1.2)
        ax.plot(xh_c0, p_c0, color="#8C2323", lw=1.2)

    inv_sorted = sorted(base_invs, key=lambda x: x.p_mpa)
    # Place closely spaced invariant labels with smart vertical offsets to prevent overlap
    prev_y = -1e9
    for idx_i, inv in enumerate(inv_sorted):
        ax.axhline(inv.p_mpa, color="#333333", ls="--", lw=0.85, alpha=0.85)
        y_txt = inv.p_mpa + 16.0
        va = "bottom"
        if y_txt - prev_y < 52.0:
            # Put upper invariant above and lower invariant below
            y_txt = inv.p_mpa + 20.0
            if idx_i > 0 and inv.p_mpa - inv_sorted[idx_i - 1].p_mpa < 45.0:
                y_txt = inv.p_mpa + 22.0
        if idx_i < len(inv_sorted) - 1 and inv_sorted[idx_i + 1].p_mpa - inv.p_mpa < 45.0:
            y_txt = inv.p_mpa - 16.0
            va = "top"
        ax.text(
            0.985, y_txt, f"{_format_label(inv.label)}: {inv.p_mpa:.0f} MPa",
            ha="right", va=va, fontsize=7.6, color="#111111",
            bbox=dict(boxstyle="round,pad=0.16", facecolor="white", edgecolor="#CCCCCC", lw=0.5, alpha=0.90),
        )
        prev_y = y_txt

    # Dynamic region labels
    p_low = inv_sorted[0].p_mpa if inv_sorted else 1000.0
    ax.text(0.78, max(35.0, 0.45 * p_low), r"$L_w$ + $F$", fontsize=8.8, color="#333333", ha="center", va="center")
    if p_sii.size > 0:
        p_sii_mid = 0.5 * (float(p_sii[0]) + float(p_sii[-1]))
        xl_mid = float(np.interp(p_sii_mid, p_sii, xl_sii))
        xh_mid = float(np.interp(p_sii_mid, p_sii, xh_sii))
        ax.text(0.5 * xl_mid, p_sii_mid, r"$L_w$ + sII", fontsize=8.2, color="#333333", ha="center", va="center")
        ax.text(0.5 * (xh_mid + 1.0), p_sii_mid, r"sII + $F$", fontsize=8.6, color="#333333", ha="center", va="center")
    if p_c0.size > 0:
        p_c0_mid = 0.5 * (max(float(p_c0[0]), 660.0) + float(p_c0[-1]))
        xl_mid = float(np.interp(p_c0_mid, p_c0, xl_c0))
        xh_mid = float(np.interp(p_c0_mid, p_c0, xh_c0))
        ax.text(0.5 * xl_mid, p_c0_mid, r"$L_w$ + $C_0$", fontsize=8.2, color="#333333", ha="center", va="center")
        ax.text(0.5 * (xh_mid + 1.0), p_c0_mid, r"$C_0$ + $F$", fontsize=8.6, color="#333333", ha="center", va="center")

    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1000.0)
    ax.set_xlabel(r"$\mathrm{H_2}$ mole fraction $x_{\mathrm{H_2}}$")
    ax.set_ylabel(r"Pressure $P$ [MPa]")
    ax.set_title(r"(a) $T = 275\,\mathrm{K}$ $P\text{–}x$ Phase Diagram")
    ax.legend(loc="lower left", frameon=True, fontsize=7.8)

    # Panel (b): Zoomed P-r single-phase regions + overlay of Method B-3D and expanded C0 lattice
    ax = axes[1]
    if p_sii.size > 0:
        ax.fill_betweenx(p_sii, rl_sii, rh_sii, color="#4C78A8", alpha=0.60, label=r"sII (0D, $v_0=22.15$)")
        ax.plot(rl_sii, p_sii, color="#234A73", lw=1.1)
        ax.plot(rh_sii, p_sii, color="#234A73", lw=1.1)
    if p_c0.size > 0:
        ax.fill_betweenx(p_c0, rl_c0, rh_c0, color="#E45756", alpha=0.60, label=r"Baseline $C_0$ (A-3D+NNN)")
        ax.plot(rl_c0, p_c0, color="#8C2323", lw=1.1)
        ax.plot(rh_c0, p_c0, color="#8C2323", lw=1.1)

    pb_c0, _, _, rlb_c0, rhb_c0 = _collect_sail_curve(b1b_slices, "C0")
    if pb_c0.size > 0:
        ax.plot(rlb_c0, pb_c0, color="black", ls=":", lw=1.3, label=r"Baseline $C_0$ (B-3D)")
        ax.plot(rhb_c0, pb_c0, color="black", ls=":", lw=1.3)
    pe_c0, _, _, rle_c0, rhe_c0 = _collect_sail_curve(exp_slices, "C0")
    if pe_c0.size > 0:
        ax.plot(rle_c0, pe_c0, color="#2CA02C", ls="-.", lw=1.25, label=r"Expanded $C_0$ ($a=6.33\,\mathrm{\AA}$)")
        ax.plot(rhe_c0, pe_c0, color="#2CA02C", ls="-.", lw=1.25)

    for inv in inv_sorted:
        ax.axhline(inv.p_mpa, color="#666666", ls="--", lw=0.65, alpha=0.6)

    ax.set_xlim(0.18, 0.50)
    ax.set_ylim(100.0, 1000.0)
    ax.set_xlabel(r"Stoichiometry $r = \mathrm{H_2 / H_2O}$")
    ax.set_ylabel(r"Pressure $P$ [MPa]")
    ax.set_title(r"(b) $P\text{–}r$ Single-Phase Regions: A-3D vs B-3D & Lattice")
    ax.legend(loc="lower right", frameon=True, fontsize=7.4)

    # Panel (c): Gas-rich occupancy breakdown
    ax = axes[2]
    p_occ = np.linspace(50.0, 1000.0, 100)
    n12_arr, n16_arr, r_c0_arr = [], [], []
    for pv in p_occ:
        fv = eos.h2_fugacity_mpa(float(pv))
        _, _, n12, n16 = base_sii.occ_and_r(fv)
        n12_arr.append(n12)
        n16_arr.append(n16)
        r_c0_arr.append(base_c0.stoichiometry_r(fv))
    ax.plot(p_occ, n16_arr, color="#4C78A8", lw=1.8, label=r"sII $\langle n_{16} \rangle$ ($5^{12}6^4$)")
    ax.plot(p_occ, n12_arr, color="#72B7B2", lw=1.6, ls="--", label=r"sII $\langle n_{12} \rangle$ ($5^{12}$)")
    ax.plot(p_occ, np.array(r_c0_arr) * 6.0, color="#E45756", lw=1.8, label=r"$C_0$ $n_{\mathrm{pitch}}$ (per 6 $\mathrm{H_2O}$)")
    for idx_v, inv in enumerate(inv_sorted):
        ax.axvline(
            inv.p_mpa,
            color="#555555",
            ls=":",
            lw=0.9,
            label=("Three-phase invariants" if idx_v == 0 else None),
        )
    ax.set_xlim(50.0, 1000.0)
    ax.set_ylim(0.0, 5.5)
    ax.set_xlabel(r"Pressure $P$ [MPa]")
    ax.set_ylabel(r"Guests per cage / per $C_0$ pitch")
    ax.set_title(r"(c) Multi-Occupancy at $f = f_{\mathrm{pure}}(P)$")
    ax.legend(loc="upper left", frameon=True, fontsize=7.8)

    fig.tight_layout()
    FIG_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_PNG, dpi=240)
    fig.savefig(FIG_PDF)
    plt.close(fig)
    print(f"\nSaved {FIG_PNG} and {FIG_PDF}")

    # Compute A-3D vs B-3D invariant pressure comparison
    ab_compare = []
    b_map = {inv.label: inv for inv in b1b_invs}
    for inv in base_invs:
        if inv.label in b_map:
            pb = b_map[inv.label].p_mpa
            ab_compare.append(
                {
                    "label": inv.label,
                    "P_A3D_MPa": inv.p_mpa,
                    "P_B3D_MPa": pb,
                    "rel_diff_pct": 100.0 * abs(inv.p_mpa - pb) / inv.p_mpa,
                }
            )

    summary: dict[str, Any] = {
        "temperature_k": eos.temperature_k,
        "scope": "Lw + sII (0D multi-occ, self-consistent v0=22.15) + C0 (1D transfer matrix) + F_H2 (no water solidification, no C1)",
        "baseline_params": {
            "sii_variant": "exp_h2_sii (a=17.098 AA, v0=22.15 cm^3/mol)",
            "c0_lattice": "c0te (a=6.177, c=6.054 AA, v0=20.08 cm^3/mol)",
            "c0_method": "A-3D (+NNN Mayer)",
            "dmu0_sii_kj_mol": D_MU0_SII,
            "dmu0_c0_kj_mol": DEFAULT_DMU0_C0_KJ_MOL,
            "dh0_ice_c0_kj_mol": DEFAULT_DH0_ICE_C0_KJ_MOL,
            "k0_mpa": DEFAULT_K0_MPA,
        },
        "baseline_invariants": [_inv_to_dict(inv) for inv in base_invs],
        "b1b_invariants": [_inv_to_dict(inv) for inv in b1b_invs],
        "a3d_vs_b3d_invariants": ab_compare,
        "uncontracted_tip4pice_sii_invariants": [_inv_to_dict(inv) for inv in uncont_invs],
        "dmu0_sensitivity": dmu0_variants,
        "ice17_exp_invariants": [_inv_to_dict(inv) for inv in exp_invs],
        "incompressible_solid_invariants": [_inv_to_dict(inv) for inv in incomp_invs],
    }
    OUT_JSON.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_JSON}")


if __name__ == "__main__":
    main()
