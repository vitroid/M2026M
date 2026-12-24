"""Generate verified T = 275.0 K EOS table for normal-H2 (Leachman 2009) and liquid H2O (IAPWS-95).

Cross-checks CoolProp's Hydrogen EOS against all 42 entries in
``../M2026C/data/h2_leachman2009_fugacity.json`` (T = 150, 200, 250 K; P = 1..300 MPa).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from CoolProp.CoolProp import AbstractState, PT_INPUTS, PropsSI  # type: ignore[import-untyped]
import numpy as np
from scipy.optimize import curve_fit

REPO_ROOT = Path(__file__).resolve().parent.parent
M2026C_LEACHMAN = REPO_ROOT.parent / "M2026C" / "data" / "h2_leachman2009_fugacity.json"
OUT_PATH = REPO_ROOT / "data" / "eos_h2_water_275K.json"

R_J_MOL_K = 8.314462618
_H2_STATE = AbstractState("HEOS", "Hydrogen")


def _h2_fugacity_coolprop(temp_k: float, p_mpa: float) -> tuple[float, float, float, float]:
    """Return ``(Z, phi, fugacity_MPa, v_m_cm3_mol)`` for normal-H2 via CoolProp."""
    p_pa = p_mpa * 1e6
    _H2_STATE.update(PT_INPUTS, p_pa, temp_k)
    dmolar = float(_H2_STATE.rhomolar())  # mol/m^3
    v_m3_mol = 1.0 / dmolar
    z_fac = p_pa * v_m3_mol / (R_J_MOL_K * temp_k)
    f_pa = float(_H2_STATE.fugacity(0))
    if not math.isfinite(f_pa) or f_pa <= 0.0:
        raise RuntimeError(f"Invalid H2 fugacity from CoolProp at T={temp_k}, P={p_mpa}: {f_pa}")
    f_mpa = f_pa * 1e-6
    phi = f_mpa / p_mpa
    return z_fac, phi, f_mpa, v_m3_mol * 1e6


def _tait_v(p_mpa: np.ndarray, v0: float, c_param: float, b_mpa: float) -> np.ndarray:
    """Tait liquid water equation of state: v(P) = v0 * (1 - C * ln((B + P)/B))."""
    return v0 * (1.0 - c_param * np.log((b_mpa + p_mpa) / b_mpa))


def _verify_against_m2026c() -> float:
    ref = json.loads(M2026C_LEACHMAN.read_text(encoding="utf-8"))
    max_rel_err = 0.0
    n_checked = 0
    for t_str, p_map in ref.items():
        temp_k = float(t_str)
        for p_str, vals in p_map.items():
            p_mpa = float(p_str)
            f_ref = float(vals["fugacity_MPa"])
            _, _, f_cp, _ = _h2_fugacity_coolprop(temp_k, p_mpa)
            err = abs(f_cp - f_ref) / f_ref
            if err > max_rel_err:
                max_rel_err = err
            n_checked += 1
    print(f"Verified CoolProp Hydrogen vs M2026C Leachman (2009): {n_checked} points, max rel err = {max_rel_err:.3e}")
    if max_rel_err > 1e-6:
        raise RuntimeError(f"CoolProp Hydrogen disagrees with M2026C Leachman table: max_rel_err={max_rel_err:.3e}")
    return max_rel_err


def main() -> None:
    max_rel_err = _verify_against_m2026c()

    temp_k = 275.0
    p_log = np.geomspace(0.1, 100.0, 40, endpoint=False)
    p_lin = np.linspace(100.0, 1200.0, 111)
    p_grid = np.unique(np.concatenate([[0.0], p_log, p_lin]))

    # Tabulate normal-H2 (skip P=0)
    h2_rows: list[dict[str, float]] = []
    for p_mpa in p_grid[1:]:
        z_fac, phi, f_mpa, v_cm3 = _h2_fugacity_coolprop(temp_k, float(p_mpa))
        h2_rows.append(
            {
                "P_MPa": float(p_mpa),
                "Z": z_fac,
                "phi": phi,
                "fugacity_MPa": f_mpa,
                "ln_phi": math.log(phi),
                "v_cm3_mol": v_cm3,
            }
        )

    # Tabulate liquid water molar volume v_L(275 K, P) and cumulative int_0^P v_L dP'
    v0_w = 1e6 / float(PropsSI("Dmolar", "T", temp_k, "P|liquid", 101325.0, "Water"))
    p_fit = np.linspace(0.1, 650.0, 66)
    v_fit = np.array([1e6 / float(PropsSI("Dmolar", "T", temp_k, "P|liquid", float(p) * 1e6, "Water")) for p in p_fit])
    popt, _ = curve_fit(lambda p, c, b: _tait_v(p, v0_w, c, b), p_fit, v_fit, p0=[0.09, 250.0])
    c_tait, b_tait = float(popt[0]), float(popt[1])
    tait_rms = float(np.sqrt(np.mean((_tait_v(p_fit, v0_w, c_tait, b_tait) - v_fit) ** 2)))
    print(f"Tait liquid water fit (0..650 MPa): v0={v0_w:.5f} cm^3/mol, C={c_tait:.6f}, B={b_tait:.3f} MPa, rms={tait_rms:.4e} cm^3/mol")

    v_water = np.empty_like(p_grid)
    water_source: list[str] = []
    for i, p_mpa in enumerate(p_grid):
        if p_mpa == 0.0:
            v_water[i] = v0_w
            water_source.append("IAPWS-95")
            continue
        used_cp = False
        if p_mpa <= 1000.0:
            try:
                v_cand = 1e6 / float(PropsSI("Dmolar", "T", temp_k, "P|liquid", float(p_mpa) * 1e6, "Water"))
                if math.isfinite(v_cand) and v_cand < v_water[i - 1]:
                    v_water[i] = v_cand
                    water_source.append("IAPWS-95")
                    used_cp = True
            except Exception:
                used_cp = False
        if not used_cp:
            v_water[i] = float(_tait_v(np.array([p_mpa]), v0_w, c_tait, b_tait)[0])
            water_source.append("Tait-extrap")

    # Cumulative integral int_0^P v_L dP' in kJ/mol:
    # v [cm^3/mol] * dP [MPa] = J/mol -> * 1e-3 = kJ/mol
    pv_integ = np.zeros_like(p_grid)
    for i in range(1, p_grid.size):
        dp = p_grid[i] - p_grid[i - 1]
        pv_integ[i] = pv_integ[i - 1] + 0.5 * (v_water[i - 1] + v_water[i]) * dp * 1e-3

    # Verify monotonicity of liquid water molar volume
    if not np.all(np.diff(v_water) < 0.0):
        raise RuntimeError("Liquid water molar volume is not strictly decreasing with pressure!")

    n_iapws = sum(1 for s in water_source if s == "IAPWS-95")
    print(
        f"Liquid water grid: {n_iapws}/{len(water_source)} IAPWS-95 points, "
        f"v_L(0)={v_water[0]:.4f}, v_L(600)={np.interp(600, p_grid, v_water):.4f}, "
        f"v_L(1200)={v_water[-1]:.4f} cm^3/mol"
    )
    print(
        f"H2 sample points @ 275 K: "
        f"P=100 -> f={h2_rows[[r['P_MPa'] for r in h2_rows].index(100.0)]['fugacity_MPa']:.2f} MPa, "
        f"P=500 -> f={h2_rows[[r['P_MPa'] for r in h2_rows].index(500.0)]['fugacity_MPa']:.1f} MPa, "
        f"P=1000 -> f={h2_rows[[r['P_MPa'] for r in h2_rows].index(1000.0)]['fugacity_MPa']:.1f} MPa"
    )

    payload: dict[str, Any] = {
        "temperature_k": temp_k,
        "h2_eos": "NIST Leachman et al. (2009) normal hydrogen via CoolProp",
        "m2026c_verification_max_rel_err": max_rel_err,
        "water_eos": "IAPWS-95 liquid branch via CoolProp (with Tait extrapolation if needed)",
        "tait_params": {"v0_cm3_mol": v0_w, "C": c_tait, "B_MPa": b_tait, "fit_rms_cm3_mol": tait_rms},
        "h2": h2_rows,
        "water": [
            {
                "P_MPa": float(p_grid[i]),
                "v_cm3_mol": float(v_water[i]),
                "pv_integ_kj_mol": float(pv_integ[i]),
                "source": water_source[i],
            }
            for i in range(p_grid.size)
        ],
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_PATH}")


if __name__ == "__main__":
    main()
