"""Step 4 (M4): Build 250-300 K H2-H2O P-T and 3D (r, T, P) phase diagrams.

Includes:
- Pure liquid water (``Lw``) and hexagonal ice (``Ih``)
- Self-consistent sII (``exp_h2_sii``, ``v0 = 22.15 cm^3/mol``, multi-occupancy)
- 1D channel hydrate ``C0`` (``c0te``, ``dmu0 = 1.58 kJ/mol``, ``dh0_ice = 1.49 kJ/mol``)
- Pure ``H2`` fluid (``F``, NIST Leachman 2009)

Outputs:
- ``data/m4_ptx_250_300K_summary.json``
- ``figures/fig_h2_ptx_250_300K.png``
- ``figures/fig_h2_ptx_250_300K.pdf``
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np
from scipy.optimize import brentq

from vdwp.models import SII_PP72

from channel_f.phase_diagram import (
    C0ChannelPhase,
    IceIhPhase,
    LiquidWaterPhase,
    SIIHydratePhase,
    compute_px_phase_diagram,
)
from channel_f.thermo_h2o import (
    DEFAULT_DH0_ICE_C0_KJ_MOL,
    DEFAULT_DMU0_C0_KJ_MOL,
    DEFAULT_K0_MPA,
    VW_C0TE_CM3_MOL,
    VW_SII_EXP_CM3_MOL,
    ThermoEOS275K,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
EOS_PATH = REPO_ROOT / "data" / "eos_h2_water_250_300K.json"
M4_DATA_PATH = REPO_ROOT / "data" / "m4_h2_250_300K.json"
OUT_JSON = REPO_ROOT / "data" / "m4_ptx_250_300K_summary.json"
OUT_PNG = REPO_ROOT / "figures" / "fig_h2_ptx_250_300K.png"
OUT_PDF = REPO_ROOT / "figures" / "fig_h2_ptx_250_300K.pdf"

DH0_SENSITIVITY_LIST = (1.00, DEFAULT_DH0_ICE_C0_KJ_MOL, 2.00)


def _solve_temperature_sweep(
    temps: list[float],
    eos_all: dict[str, Any],
    m4_data: dict[str, Any],
    p_grid: np.ndarray,
    dh0_c0: float,
    c0_dmu_key: str = "a3d_dmu_nnn_may_kj_mol",
    c0_r_key: str = "a3d_r",
    use_gibbs_duhem: bool = True,
) -> dict[str, Any]:
    per_temp: list[dict[str, Any]] = []
    for temp_k in temps:
        t_key = f"{temp_k:.1f}"
        eos = ThermoEOS275K.from_dict(eos_all["by_temperature"][t_key])
        entry = m4_data["by_temperature"][t_key]
        sii_ent = entry["sii_exp_h2"]
        f12 = {int(k): float(v) for k, v in sii_ent["f12_kj"].items()}
        f16 = {int(k): float(v) for k, v in sii_ent["f16_kj"].items()}
        c0_rows = entry["c0_c0te_rows"]

        lw = LiquidWaterPhase()
        ih = IceIhPhase(eos=eos)
        sii = SIIHydratePhase(
            eos=eos,
            f12_kj=f12,
            f16_kj=f16,
            dmu0_kj_mol=SII_PP72.dmu0,
            v0_cm3_mol=VW_SII_EXP_CM3_MOL,
            k0_mpa=DEFAULT_K0_MPA,
            dh0_ice_kj_mol=SII_PP72.dh0_ice,
        )
        c0 = C0ChannelPhase.from_isotherm_rows(
            eos=eos,
            rows=c0_rows,
            dmu_key=c0_dmu_key,
            r_key=c0_r_key,
            dmu0_kj_mol=DEFAULT_DMU0_C0_KJ_MOL,
            v0_cm3_mol=VW_C0TE_CM3_MOL,
            k0_mpa=DEFAULT_K0_MPA,
            dh0_ice_kj_mol=dh0_c0,
            gibbs_duhem_r=use_gibbs_duhem,
        )
        phases = [lw, ih, sii, c0]
        slices, invariants = compute_px_phase_diagram(p_grid, phases, eos)

        # Ice Ih melting pressure (if inside P >= 0)
        p_melt: float | None = None
        if eos.delta_mu_ice_l(0.0) < 0.0 and eos.delta_mu_ice_l(350.0) > 0.0:
            p_melt = float(brentq(lambda p: eos.delta_mu_ice_l(p), 0.0, 350.0, xtol=1e-8))

        # Collect single-phase stability ribbons (P, r_lo, r_hi, x_lo, x_hi) and sII+C0 tie-lines
        ribbons: dict[str, list[dict[str, float]]] = {"sII": [], "C0": []}
        sii_c0_tielines: list[dict[str, float]] = []
        ih_lw_on_sii: dict[str, float] | None = None

        for sl in slices:
            for seg in sl.segments:
                if seg.phase in ribbons:
                    ribbons[seg.phase].append(
                        {
                            "P_MPa": sl.p_mpa,
                            "r_lo": seg.r_lo,
                            "r_hi": seg.r_hi,
                            "x_lo": seg.x_lo,
                            "x_hi": seg.x_hi,
                        }
                    )
            for tl in sl.tie_lines:
                if tl.phase_left == "sII" and tl.phase_right == "C0":
                    sii_c0_tielines.append(
                        {
                            "P_MPa": sl.p_mpa,
                            "r_sii": tl.r_left,
                            "r_c0": tl.r_right,
                            "x_sii": tl.x_left,
                            "x_c0": tl.x_right,
                        }
                    )

        inv_list = [
            {
                "label": inv.label,
                "P_MPa": inv.p_mpa,
                "fugacity_MPa": inv.f_mpa,
                "phases": list(inv.phases),
                "r_values": list(inv.r_values),
                "x_values": list(inv.x_values),
            }
            for inv in invariants
        ]
        # Record water-phase transition along sII wall if Ih+Lw+sII invariant exists
        for inv in invariants:
            if set(inv.phases) == {"Ih", "Lw", "sII"}:
                idx_sii = inv.phases.index("sII")
                r_sii = inv.r_values[idx_sii]
                if r_sii is not None:
                    ih_lw_on_sii = {"P_MPa": inv.p_mpa, "r_sii": float(r_sii)}

        per_temp.append(
            {
                "temperature_k": temp_k,
                "p_melt_ih_lw_MPa": p_melt,
                "invariants": inv_list,
                "ribbons": ribbons,
                "sii_c0_tielines": sii_c0_tielines,
                "ih_lw_on_sii": ih_lw_on_sii,
            }
        )

    return {"dh0_ice_c0_kj_mol": dh0_c0, "temperatures": per_temp}


def _extract_boundary(sweep: dict[str, Any], target_phases: set[str]) -> tuple[np.ndarray, np.ndarray]:
    ts: list[float] = []
    ps: list[float] = []
    for entry in sweep["temperatures"]:
        for inv in entry["invariants"]:
            if set(inv["phases"]) == target_phases:
                ts.append(entry["temperature_k"])
                ps.append(inv["P_MPa"])
                break
    return np.asarray(ts, dtype=np.float64), np.asarray(ps, dtype=np.float64)


def _extract_dissociation_sii(sweep: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, list[str]]:
    ts: list[float] = []
    ps: list[float] = []
    labels: list[str] = []
    for entry in sweep["temperatures"]:
        for inv in entry["invariants"]:
            pset = set(inv["phases"])
            if pset == {"Ih", "sII", "F"} or pset == {"Lw", "sII", "F"}:
                ts.append(entry["temperature_k"])
                ps.append(inv["P_MPa"])
                labels.append(inv["label"])
                break
    return np.asarray(ts, dtype=np.float64), np.asarray(ps, dtype=np.float64), labels


def _find_quadruple_ih_lw_sii_f(
    eos_all: dict[str, Any],
    m4_data: dict[str, Any],
    temps: list[float],
) -> dict[str, float] | None:
    """Estimate Ih+Lw+sII+F quadruple point by interpolating P_melt(T) - P_diss(T) crossing."""
    diffs: list[tuple[float, float, float]] = []
    for t in temps:
        t_key = f"{t:.1f}"
        eos = ThermoEOS275K.from_dict(eos_all["by_temperature"][t_key])
        if eos.delta_mu_ice_l(0.0) >= 0.0:
            break
        p_melt = float(brentq(lambda p: eos.delta_mu_ice_l(p), 0.0, 350.0, xtol=1e-8))
        sii_ent = m4_data["by_temperature"][t_key]["sii_exp_h2"]
        f12 = {int(k): float(v) for k, v in sii_ent["f12_kj"].items()}
        f16 = {int(k): float(v) for k, v in sii_ent["f16_kj"].items()}
        sii = SIIHydratePhase(
            eos=eos, f12_kj=f12, f16_kj=f16,
            dmu0_kj_mol=SII_PP72.dmu0, v0_cm3_mol=VW_SII_EXP_CM3_MOL,
            k0_mpa=DEFAULT_K0_MPA, dh0_ice_kj_mol=SII_PP72.dh0_ice,
        )
        p_diss_vals = [sii.omega_kj_mol(p, eos.h2_fugacity_mpa(p)) for p in (5.0, 450.0)]
        if p_diss_vals[0] * p_diss_vals[1] > 0.0:
            continue
        p_diss = float(
            brentq(lambda p: sii.omega_kj_mol(p, eos.h2_fugacity_mpa(p)), 5.0, 450.0, xtol=1e-6)
        )
        diffs.append((t, p_melt, p_diss))
    for i in range(len(diffs) - 1):
        t0, pm0, pd0 = diffs[i]
        t1, pm1, pd1 = diffs[i + 1]
        d0 = pm0 - pd0
        d1 = pm1 - pd1
        if d0 * d1 <= 0.0:
            w = -d0 / (d1 - d0)
            return {
                "T_K": t0 + w * (t1 - t0),
                "P_MPa": pm0 + w * (pm1 - pm0),
            }
    return None


def _find_quadruple_lw_sii_c0_f(
    baseline: dict[str, Any],
) -> dict[str, float] | None:
    """Locate upper quadruple point Lw+sII+C0+F from the intersection of sII+C0+F and Lw+C0+F."""
    t_scf, p_scf = _extract_boundary(baseline, {"sII", "C0", "F"})
    t_lcf, p_lcf = _extract_boundary(baseline, {"Lw", "C0", "F"})
    if not (t_scf.size >= 2 and t_lcf.size >= 2):
        return None
    # Forward linear extension of sII+C0+F meets backward linear extension of Lw+C0+F inside (280, 285)
    m_scf = (p_scf[-1] - p_scf[-2]) / (t_scf[-1] - t_scf[-2])
    m_lcf = (p_lcf[1] - p_lcf[0]) / (t_lcf[1] - t_lcf[0])
    if abs(m_lcf - m_scf) < 1e-6:
        return None
    t_q = float((p_scf[-1] - p_lcf[0] + m_lcf * t_lcf[0] - m_scf * t_scf[-1]) / (m_lcf - m_scf))
    p_q = float(p_scf[-1] + m_scf * (t_q - t_scf[-1]))
    return {"T_K": t_q, "P_MPa": p_q}


def _make_figure(
    baseline: dict[str, Any],
    sens_map: dict[str, dict[str, Any]],
    b3d_invs: dict[str, list[dict[str, Any]]],
    quad_lo: dict[str, float] | None,
    quad_hi: dict[str, float] | None,
) -> None:
    plt.rcParams.update(
        {
            "font.size": 9.5,
            "axes.labelsize": 10.5,
            "axes.titlesize": 10.5,
            "legend.fontsize": 7.8,
            "xtick.labelsize": 9.0,
            "ytick.labelsize": 9.0,
        }
    )

    fig = plt.figure(figsize=(13.4, 6.2), dpi=200)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.34], wspace=0.14, left=0.062, right=0.975, top=0.91, bottom=0.17)

    # --- Panel (a): 2D P-T Phase Diagram ---
    ax = fig.add_subplot(gs[0, 0])

    # Ice Ih - Lw melting curve
    t_melt = np.array([e["temperature_k"] for e in baseline["temperatures"] if e["p_melt_ih_lw_MPa"] is not None])
    p_melt = np.array([e["p_melt_ih_lw_MPa"] for e in baseline["temperatures"] if e["p_melt_ih_lw_MPa"] is not None])
    if t_melt.size:
        t_melt_ext = np.concatenate([t_melt, [273.15]])
        p_melt_ext = np.concatenate([p_melt, [0.0]])
        ax.plot(t_melt_ext, p_melt_ext, color="#008080", lw=1.9, ls="-", label=r"$\mathrm{I_h}$–$L_w$ melting")

    # sII dissociation line (Ih+sII+F / Lw+sII+F), extended to upper quadruple point
    t_d, p_d, _ = _extract_dissociation_sii(baseline)
    if quad_hi is not None:
        t_d_plot = np.append(t_d, quad_hi["T_K"])
        p_d_plot = np.append(p_d, quad_hi["P_MPa"])
    else:
        t_d_plot, p_d_plot = t_d, p_d
    ax.plot(t_d_plot, p_d_plot, color="#2166ac", lw=2.2, label=r"$L_w/\mathrm{I_h} + \mathrm{sII} + F$")
    ax.scatter(t_d, p_d, color="#2166ac", s=16, zorder=5)

    # C0 transition boundaries (sII+C0+F, Lw+sII+C0, and Lw+C0+F above upper quadruple point)
    t_scf, p_scf = _extract_boundary(baseline, {"sII", "C0", "F"})
    t_lsc, p_lsc = _extract_boundary(baseline, {"Lw", "sII", "C0"})
    t_lcf, p_lcf = _extract_boundary(baseline, {"Lw", "C0", "F"})
    if t_scf.size and t_lsc.size:
        t_common = np.intersect1d(t_scf, t_lsc)
        ps_lo = np.array([p_scf[t_scf == t][0] for t in t_common])
        ps_hi = np.array([p_lsc[t_lsc == t][0] for t in t_common])
        if quad_hi is not None:
            t_fill = np.append(t_common, quad_hi["T_K"])
            ps_lo_fill = np.append(ps_lo, quad_hi["P_MPa"])
            ps_hi_fill = np.append(ps_hi, quad_hi["P_MPa"])
        else:
            t_fill, ps_lo_fill, ps_hi_fill = t_common, ps_lo, ps_hi
        ax.fill_between(t_fill, ps_lo_fill, ps_hi_fill, color="#b2182b", alpha=0.22, label=r"$\mathrm{sII} + C_0$ coexistence")
    if quad_hi is not None and t_scf.size:
        t_scf_p = np.append(t_scf, quad_hi["T_K"])
        p_scf_p = np.append(p_scf, quad_hi["P_MPa"])
        t_lsc_p = np.append(t_lsc, quad_hi["T_K"])
        p_lsc_p = np.append(p_lsc, quad_hi["P_MPa"])
        t_lcf_p = np.insert(t_lcf, 0, quad_hi["T_K"])
        p_lcf_p = np.insert(p_lcf, 0, quad_hi["P_MPa"])
    else:
        t_scf_p, p_scf_p = t_scf, p_scf
        t_lsc_p, p_lsc_p = t_lsc, p_lsc
        t_lcf_p, p_lcf_p = t_lcf, p_lcf
    ax.plot(t_scf_p, p_scf_p, color="#b2182b", lw=2.1, label=r"$\mathrm{sII} + C_0 + F$ / $L_w + C_0 + F$")
    ax.plot(t_lcf_p, p_lcf_p, color="#b2182b", lw=2.1)
    ax.scatter(t_lcf, p_lcf, color="#b2182b", s=16, zorder=5)
    ax.plot(t_lsc_p, p_lsc_p, color="#67001f", lw=1.6, ls="--", label=r"$L_w + \mathrm{sII} + C_0$")

    # dh0_ice_C0 sensitivity band across sII+C0+F and Lw+C0+F
    for label_done, target_set in ((False, {"sII", "C0", "F"}), (True, {"Lw", "C0", "F"})):
        t_lo, p_lo = _extract_boundary(sens_map["1.00"], target_set)
        t_hi, p_hi = _extract_boundary(sens_map["2.00"], target_set)
        if t_lo.size and t_hi.size:
            t_s = np.intersect1d(t_lo, t_hi)
            p_s0 = np.array([p_lo[t_lo == t][0] for t in t_s])
            p_s1 = np.array([p_hi[t_hi == t][0] for t in t_s])
            ax.fill_between(
                t_s, np.minimum(p_s0, p_s1), np.maximum(p_s0, p_s1),
                color="#d6604d", alpha=0.14, hatch="///", edgecolor="#d6604d", lw=0.4,
                label=(None if label_done else r"$\Delta h_0^{C_0}=1.0$–$2.0\ \mathrm{kJ/mol}$"),
            )

    # Method B-3D anchor markers (250, 275, 300 K)
    b_ts: list[float] = []
    b_ps: list[float] = []
    for t_key, invs in sorted(b3d_invs.items()):
        for inv in invs:
            if set(inv["phases"]) in ({"sII", "C0", "F"}, {"Lw", "C0", "F"}):
                b_ts.append(float(t_key))
                b_ps.append(float(inv["P_MPa"]))
    if b_ts:
        ax.scatter(
            b_ts, b_ps, s=58, facecolors="none", edgecolors="black", linewidths=1.35, zorder=6,
            label=r"Method B-3D ($C_0$ boundary)",
        )

    # Quadruple points
    if quad_lo is not None:
        ax.scatter([quad_lo["T_K"]], [quad_lo["P_MPa"]], s=42, color="#008080", edgecolor="white", lw=0.8, zorder=7)
        ax.annotate(
            f"$Q_1$: {quad_lo['T_K']:.1f} K, {quad_lo['P_MPa']:.0f} MPa",
            xy=(quad_lo["T_K"], quad_lo["P_MPa"]),
            xytext=(271.5, 42.0),
            fontsize=7.3,
            color="#005555",
            arrowprops={"arrowstyle": "->", "color": "#008080", "lw": 0.8},
        )
    if quad_hi is not None:
        ax.scatter([quad_hi["T_K"]], [quad_hi["P_MPa"]], s=46, color="#67001f", edgecolor="white", lw=0.8, zorder=7)
        ax.annotate(
            f"$Q_2$: {quad_hi['T_K']:.1f} K, {quad_hi['P_MPa']:.0f} MPa",
            xy=(quad_hi["T_K"], quad_hi["P_MPa"]),
            xytext=(284.5, 435.0),
            ha="left",
            fontsize=7.3,
            color="#67001f",
            arrowprops={"arrowstyle": "->", "color": "#67001f", "lw": 0.8},
        )

    # Region labels
    ax.text(289.0, 220.0, r"$L_w + F$", fontsize=10.5, ha="center", color="#333333")
    ax.text(253.5, 42.0, r"$\mathrm{I_h} + F$", fontsize=9.2, ha="center", color="#005555")
    ax.text(267.5, 365.0, r"$\mathrm{sII} + F$", fontsize=10.6, ha="center", fontweight="bold", color="#2166ac")
    ax.text(277.0, 810.0, r"$C_0 + F$", fontsize=11.0, ha="center", fontweight="bold", color="#b2182b")

    ax.set_xlim(249.0, 301.0)
    ax.set_ylim(0.0, 1000.0)
    ax.set_xlabel("Temperature $T$ [K]")
    ax.set_ylabel("Pressure $P$ [MPa]")
    ax.set_title("(a) $P$–$T$ Phase Diagram (Excess $\\mathrm{H_2}$ / Water-Rich)")
    ax.grid(True, alpha=0.25, lw=0.6)
    ax.legend(loc="upper left", frameon=True, framealpha=0.92)

    # --- Panel (b): 3D (r, T, P) Stacked-Isotherm Phase Diagram ---
    ax3 = fig.add_subplot(gs[0, 1], projection="3d")
    col_sii = "#2166ac"
    col_c0 = "#b2182b"
    col_coex = "#666666"

    sii_ridge_lo: list[tuple[float, float, float]] = []
    sii_ridge_hi: list[tuple[float, float, float]] = []
    c0_ridge_lo: list[tuple[float, float, float]] = []
    ih_sii_pts: list[tuple[float, float, float]] = []

    for entry in baseline["temperatures"]:
        t = entry["temperature_k"]
        # sII isothermal ribbon
        r_sii_rows = entry["ribbons"]["sII"]
        if len(r_sii_rows) >= 2:
            p_arr = np.array([x["P_MPa"] for x in r_sii_rows])
            rl_arr = np.array([x["r_lo"] for x in r_sii_rows])
            rh_arr = np.array([x["r_hi"] for x in r_sii_rows])
            poly_pts = [(float(rl_arr[i]), t, float(p_arr[i])) for i in range(len(p_arr))]
            poly_pts += [(float(rh_arr[i]), t, float(p_arr[i])) for i in range(len(p_arr) - 1, -1, -1)]
            poly = Poly3DCollection([poly_pts], facecolor=col_sii, alpha=0.24, edgecolor=col_sii, lw=0.65)
            ax3.add_collection3d(poly)
            sii_ridge_lo.append((float(rh_arr[0]), t, float(p_arr[0])))
            sii_ridge_hi.append((float(rh_arr[-1]), t, float(p_arr[-1])))

        # C0 isothermal ribbon
        r_c0_rows = entry["ribbons"]["C0"]
        if len(r_c0_rows) >= 2:
            p_arr = np.array([x["P_MPa"] for x in r_c0_rows])
            rl_arr = np.array([x["r_lo"] for x in r_c0_rows])
            rh_arr = np.array([x["r_hi"] for x in r_c0_rows])
            poly_pts = [(float(rl_arr[i]), t, float(p_arr[i])) for i in range(len(p_arr))]
            poly_pts += [(float(rh_arr[i]), t, float(p_arr[i])) for i in range(len(p_arr) - 1, -1, -1)]
            poly = Poly3DCollection([poly_pts], facecolor=col_c0, alpha=0.25, edgecolor=col_c0, lw=0.65)
            ax3.add_collection3d(poly)
            c0_ridge_lo.append((float(rh_arr[0]), t, float(p_arr[0])))

        # sII + C0 tie-line bridge
        tls = entry["sii_c0_tielines"]
        if tls:
            for tl in tls:
                ax3.plot(
                    [tl["r_sii"], tl["r_c0"]], [t, t], [tl["P_MPa"], tl["P_MPa"]],
                    color=col_coex, alpha=0.65, lw=0.95,
                )

        if entry["ih_lw_on_sii"] is not None:
            ih_sii_pts.append((entry["ih_lw_on_sii"]["r_sii"], t, entry["ih_lw_on_sii"]["P_MPa"]))

    def _plot_ridge(pts: list[tuple[float, float, float]], color: str, lw: float, label: str | None = None) -> None:
        if len(pts) >= 2:
            arr = np.asarray(pts)
            ax3.plot(arr[:, 0], arr[:, 1], arr[:, 2], color=color, lw=lw, label=label)

    _plot_ridge(sii_ridge_lo, "#08306b", 2.2, r"$\mathrm{sII}$ lower edge ($L_w/\mathrm{I_h}+\mathrm{sII}+F$)")
    _plot_ridge(sii_ridge_hi, "#2166ac", 1.7, r"$\mathrm{sII}$ upper edge ($\mathrm{sII}+C_0+F$)")
    _plot_ridge(c0_ridge_lo, "#67001f", 2.2, r"$C_0$ lower edge ($\mathrm{sII}/L_w+C_0+F$)")
    if ih_sii_pts:
        _plot_ridge(ih_sii_pts, "#008080", 2.1, r"$\mathrm{I_h}$–$L_w$ contour on $\mathrm{sII}$")

    # Proxy legend patches for ribbons
    ax3.plot([], [], color=col_sii, lw=5, alpha=0.45, label=r"$\mathrm{sII}$ single-phase slices")
    ax3.plot([], [], color=col_c0, lw=5, alpha=0.45, label=r"$C_0$ single-phase slices")
    ax3.plot([], [], color=col_coex, lw=1.6, alpha=0.75, label=r"$\mathrm{sII} + C_0$ tie-lines")

    ax3.set_xlim(0.20, 0.49)
    ax3.set_ylim(248.0, 302.0)
    ax3.set_zlim(0.0, 1000.0)
    ax3.set_box_aspect((1.15, 1.35, 1.0))
    ax3.set_xlabel(r"Stoichiometry $r = \mathrm{H_2}/\mathrm{H_2O}$", labelpad=8)
    ax3.set_ylabel(r"Temperature $T$ [K]", labelpad=9)
    ax3.set_zlabel(r"Pressure $P$ [MPa]", labelpad=7)
    ax3.set_title(r"(b) 3D Stability Volumes in $(r, T, P)$ Space")
    ax3.view_init(elev=22, azim=-132)
    ax3.legend(loc="upper center", bbox_to_anchor=(0.50, -0.04), ncol=2, frameon=True, framealpha=0.92, fontsize=7.2)

    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG, dpi=220)
    fig.savefig(OUT_PDF)
    plt.close(fig)
    print(f"Wrote {OUT_PNG} and {OUT_PDF}")


def _build_sens_map_fast(
    summary: dict[str, Any],
    eos_all: dict[str, Any],
    m4_data: dict[str, Any],
) -> dict[str, dict[str, Any]]:
    """Reconstruct minimal ``sens_map`` for ``--plot-only`` using stored ``sII+C0+F`` and fast ``brentq``."""
    out: dict[str, dict[str, Any]] = {}
    temps = [float(t) for t in summary["temperatures_k"]]
    for k in ("1.00", "2.00"):
        dh0 = float(k)
        stored = summary["dh0_sensitivity"][k]
        scf_map = {float(t): float(p) for t, p in zip(stored["T_K"], stored["P_sII_C0_F_MPa"])}
        entries: list[dict[str, Any]] = []
        for temp_k in temps:
            invs: list[dict[str, Any]] = []
            if temp_k in scf_map:
                invs.append({"phases": ["sII", "C0", "F"], "P_MPa": scf_map[temp_k]})
            elif temp_k >= 285.0:
                t_key = f"{temp_k:.1f}"
                eos = ThermoEOS275K.from_dict(eos_all["by_temperature"][t_key])
                c0 = C0ChannelPhase.from_isotherm_rows(
                    eos=eos,
                    rows=m4_data["by_temperature"][t_key]["c0_c0te_rows"],
                    dmu_key="a3d_dmu_nnn_may_kj_mol",
                    r_key="a3d_r",
                    dmu0_kj_mol=DEFAULT_DMU0_C0_KJ_MOL,
                    v0_cm3_mol=VW_C0TE_CM3_MOL,
                    k0_mpa=DEFAULT_K0_MPA,
                    dh0_ice_kj_mol=dh0,
                    gibbs_duhem_r=True,
                )
                p_lcf = float(
                    brentq(lambda p: c0.omega_kj_mol(p, eos.h2_fugacity_mpa(p)), 400.0, 950.0, xtol=1e-6)
                )
                invs.append({"phases": ["Lw", "C0", "F"], "P_MPa": p_lcf})
            entries.append({"temperature_k": temp_k, "invariants": invs})
        out[k] = {"dh0_ice_c0_kj_mol": dh0, "temperatures": entries}
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Build 250-300 K H2-H2O P-T and 3D (r, T, P) phase diagrams.")
    parser.add_argument("--plot-only", action="store_true", help="Regenerate figures from existing summary JSON.")
    args = parser.parse_args()

    eos_all = json.loads(EOS_PATH.read_text(encoding="utf-8"))
    m4_data = json.loads(M4_DATA_PATH.read_text(encoding="utf-8"))

    if args.plot_only:
        summary = json.loads(OUT_JSON.read_text(encoding="utf-8"))
        sens_map = _build_sens_map_fast(summary, eos_all, m4_data)
        _make_figure(
            summary["baseline"],
            sens_map,
            summary["b3d_anchor_invariants"],
            summary["quadruple_ih_lw_sii_f"],
            summary["quadruple_lw_sii_c0_f"],
        )
        return

    temps = [float(t) for t in eos_all["temperatures_k"]]
    p_grid = np.linspace(5.0, 1000.0, 200)

    baseline = _solve_temperature_sweep(temps, eos_all, m4_data, p_grid, dh0_c0=DEFAULT_DH0_ICE_C0_KJ_MOL)
    sens_map: dict[str, dict[str, Any]] = {}
    for dh0 in DH0_SENSITIVITY_LIST:
        sens_map[f"{dh0:.2f}"] = (
            baseline if abs(dh0 - DEFAULT_DH0_ICE_C0_KJ_MOL) < 1e-12
            else _solve_temperature_sweep(temps, eos_all, m4_data, p_grid, dh0_c0=dh0)
        )

    # Method B-3D invariants at anchor temperatures (250, 275, 300 K)
    b3d_invs: dict[str, list[dict[str, Any]]] = {}
    a_vs_b: list[dict[str, Any]] = []
    for t_anc in (250.0, 275.0, 300.0):
        t_key = f"{t_anc:.1f}"
        sw_b = _solve_temperature_sweep(
            [t_anc], eos_all, m4_data, p_grid,
            dh0_c0=DEFAULT_DH0_ICE_C0_KJ_MOL,
            c0_dmu_key="b1b_dmu_kj_mol",
            c0_r_key="b1b_r",
            use_gibbs_duhem=True,
        )
        invs_b = sw_b["temperatures"][0]["invariants"]
        b3d_invs[t_key] = invs_b
        invs_a = next(e for e in baseline["temperatures"] if e["temperature_k"] == t_anc)["invariants"]
        for ia in invs_a:
            for ib in invs_b:
                if set(ia["phases"]) == set(ib["phases"]) and "C0" in ia["phases"]:
                    rel = 100.0 * abs(ia["P_MPa"] - ib["P_MPa"]) / ia["P_MPa"]
                    a_vs_b.append(
                        {
                            "temperature_k": t_anc,
                            "label": ia["label"],
                            "P_A3D_MPa": ia["P_MPa"],
                            "P_B3D_MPa": ib["P_MPa"],
                            "rel_diff_pct": rel,
                        }
                    )

    quad_lo = _find_quadruple_ih_lw_sii_f(eos_all, m4_data, temps)
    quad_hi = _find_quadruple_lw_sii_c0_f(baseline)

    # Print concise summary table
    print("=== 250-300 K Baseline Summary (dmu0_C0=1.58, dh0_ice_C0=1.49 kJ/mol) ===")
    for e in baseline["temperatures"]:
        pm = f"{e['p_melt_ih_lw_MPa']:5.1f}" if e["p_melt_ih_lw_MPa"] is not None else "  ---"
        invs = ", ".join(f"{inv['label']}={inv['P_MPa']:.1f}" for inv in e["invariants"])
        print(f"  T={e['temperature_k']:5.1f} K | P_melt={pm} | {invs}")
    if quad_lo is not None:
        print(f"Quadruple point Q1 (Ih+Lw+sII+F): T={quad_lo['T_K']:.2f} K, P={quad_lo['P_MPa']:.2f} MPa")
    if quad_hi is not None:
        print(f"Quadruple point Q2 (Lw+sII+C0+F): T={quad_hi['T_K']:.2f} K, P={quad_hi['P_MPa']:.2f} MPa")
    print("A-3D vs B-3D at anchor temps:")
    for row in a_vs_b:
        print(
            f"  T={row['temperature_k']:5.1f} K | {row['label']:10s} | "
            f"A={row['P_A3D_MPa']:.2f} vs B={row['P_B3D_MPa']:.2f} MPa ({row['rel_diff_pct']:.2f}%)"
        )

    # Sensitivity summary across sII+C0+F temperature range
    dh0_summary: dict[str, Any] = {}
    for k, sw in sens_map.items():
        t_scf, p_scf = _extract_boundary(sw, {"sII", "C0", "F"})
        dh0_summary[k] = {
            "T_K": t_scf.tolist(),
            "P_sII_C0_F_MPa": p_scf.tolist(),
        }
        if t_scf.size >= 2:
            dp_dt = (p_scf[-1] - p_scf[0]) / (t_scf[-1] - t_scf[0])
            print(
                f"  dh0_C0={k} kJ/mol: sII+C0+F {p_scf[0]:.1f} ({t_scf[0]:.0f}K) -> "
                f"{p_scf[-1]:.1f} MPa ({t_scf[-1]:.0f}K), dP/dT={dp_dt:+.2f} MPa/K"
            )

    summary: dict[str, Any] = {
        "temperatures_k": temps,
        "baseline_params": {
            "sii_v0_cm3_mol": VW_SII_EXP_CM3_MOL,
            "sii_dmu0_kj_mol": SII_PP72.dmu0,
            "sii_dh0_ice_kj_mol": SII_PP72.dh0_ice,
            "c0_v0_cm3_mol": VW_C0TE_CM3_MOL,
            "c0_dmu0_kj_mol": DEFAULT_DMU0_C0_KJ_MOL,
            "c0_dh0_ice_kj_mol": DEFAULT_DH0_ICE_C0_KJ_MOL,
            "k0_mpa": DEFAULT_K0_MPA,
        },
        "quadruple_ih_lw_sii_f": quad_lo,
        "quadruple_lw_sii_c0_f": quad_hi,
        "baseline": baseline,
        "dh0_sensitivity": dh0_summary,
        "b3d_anchor_invariants": b3d_invs,
        "a3d_vs_b3d_anchors": a_vs_b,
    }
    OUT_JSON.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_JSON}")

    _make_figure(baseline, sens_map, b3d_invs, quad_lo, quad_hi)


if __name__ == "__main__":
    main()
