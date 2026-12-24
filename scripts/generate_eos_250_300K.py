"""Generate verified 250-300 K (5 K steps) EOS table for normal-H2 and liquid H2O.

Uses CoolProp's:
- ``Hydrogen`` (NIST Leachman 2009 normal-H2, ``PT_INPUTS``)
- ``Water`` (IAPWS-95 liquid branch via ``DmassT_INPUTS`` so supercooled water
  down to 250 K and compressed liquid above 1000 MPa are evaluated cleanly)

Outputs: ``data/eos_h2_water_250_300K.json``.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from CoolProp.CoolProp import AbstractState, DmassT_INPUTS, PT_INPUTS  # type: ignore[import-untyped]
import numpy as np
from scipy.optimize import brentq, curve_fit

from channel_f.thermo_h2o import ThermoEOS275K

REPO_ROOT = Path(__file__).resolve().parent.parent
REF_275_PATH = REPO_ROOT / "data" / "eos_h2_water_275K.json"
OUT_PATH = REPO_ROOT / "data" / "eos_h2_water_250_300K.json"

R_J_MOL_K = 8.314462618
TEMPS_K = [250.0, 255.0, 260.0, 265.0, 270.0, 275.0, 280.0, 285.0, 290.0, 295.0, 300.0]

_H2_STATE = AbstractState("HEOS", "Hydrogen")
_W_STATE = AbstractState("HEOS", "Water")


def _h2_fugacity_coolprop(temp_k: float, p_mpa: float) -> tuple[float, float, float, float]:
    p_pa = p_mpa * 1e6
    _H2_STATE.update(PT_INPUTS, p_pa, temp_k)
    dmolar = float(_H2_STATE.rhomolar())
    v_m3_mol = 1.0 / dmolar
    z_fac = p_pa * v_m3_mol / (R_J_MOL_K * temp_k)
    f_pa = float(_H2_STATE.fugacity(0))
    if not math.isfinite(f_pa) or f_pa <= 0.0:
        raise RuntimeError(f"Invalid H2 fugacity at T={temp_k}, P={p_mpa}: {f_pa}")
    f_mpa = f_pa * 1e-6
    return z_fac, f_mpa / p_mpa, f_mpa, v_m3_mol * 1e6


def _tait_v(p_mpa: np.ndarray, v0: float, c_param: float, b_mpa: float) -> np.ndarray:
    return v0 * (1.0 - c_param * np.log((b_mpa + p_mpa) / b_mpa))


def _build_liquid_water_branch(temp_k: float, p_grid: np.ndarray) -> tuple[np.ndarray, list[str], dict[str, float]]:
    # Scan density to collect valid IAPWS-95 liquid states and keep the monotone high-density branch
    rhos_raw = np.linspace(980.0, 1340.0, 361)
    valid_rho: list[float] = []
    valid_p: list[float] = []
    molar_mass = None
    for rho in rhos_raw:
        try:
            _W_STATE.update(DmassT_INPUTS, float(rho), temp_k)
            p_mpa = float(_W_STATE.p()) * 1e-6
            if math.isfinite(p_mpa):
                if molar_mass is None:
                    molar_mass = float(_W_STATE.molar_mass())  # kg/mol
                valid_rho.append(float(rho))
                valid_p.append(p_mpa)
        except Exception:
            continue
    if molar_mass is None or len(valid_rho) < 50:
        raise RuntimeError(f"Insufficient IAPWS-95 DmassT states at T={temp_k} K ({len(valid_rho)})")

    rho_arr = np.asarray(valid_rho, dtype=np.float64)
    p_arr = np.asarray(valid_p, dtype=np.float64)

    # Keep only the pure single-phase compressed liquid branch where forward dp/drho > 0.1
    # (skipping the flat vapor-liquid coexistence plateau at low density).
    dp_drho = np.diff(p_arr) / np.diff(rho_arr)
    steep = np.where(dp_drho > 0.1)[0]
    if steep.size < 20:
        raise RuntimeError(f"Could not isolate compressed liquid branch at T={temp_k} K")
    i0 = int(steep[0]) + 1
    rho_liq = rho_arr[i0:]
    p_liq = p_arr[i0:]
    rho_mono = [float(rho_liq[0])]
    p_mono = [float(p_liq[0])]
    for i in range(1, len(p_liq)):
        if p_liq[i] > p_mono[-1]:
            rho_mono.append(float(rho_liq[i]))
            p_mono.append(float(p_liq[i]))
    rho_m = np.asarray(rho_mono, dtype=np.float64)
    p_m = np.asarray(p_mono, dtype=np.float64)

    p_lo_avail = float(p_m[0])
    p_hi_avail = float(p_m[-1])
    if p_hi_avail < float(p_grid[-1]):
        raise RuntimeError(f"IAPWS-95 max P={p_hi_avail:.1f} MPa < {p_grid[-1]:.1f} MPa at T={temp_k} K")

    def _invert_v(p_target: float) -> float:
        idx = int(np.searchsorted(p_m, p_target))
        if idx == 0:
            r_sol = float(rho_m[0])
        elif idx >= len(p_m):
            r_sol = float(rho_m[-1])
        else:
            r0, r1 = float(rho_m[idx - 1]), float(rho_m[idx])

            def _res(r: float) -> float:
                _W_STATE.update(DmassT_INPUTS, r, temp_k)
                return float(_W_STATE.p()) * 1e-6 - p_target

            r_sol = float(brentq(_res, r0, r1, xtol=1e-9, rtol=1e-11))
        return molar_mass / r_sol * 1e6  # cm^3/mol

    # Fit local Tait on [max(p_lo_avail, 10.0), 250.0] MPa for smooth low-P fill if p_lo_avail > 0
    p_fit_lo = max(p_lo_avail, 10.0)
    p_fit = np.linspace(p_fit_lo, 250.0, 49)
    v_fit = np.array([_invert_v(float(p)) for p in p_fit], dtype=np.float64)
    popt, _ = curve_fit(
        lambda p, v0, c, b: _tait_v(p, v0, c, b),
        p_fit,
        v_fit,
        p0=[float(v_fit[0]) * 1.005, 0.12, 230.0],
        bounds=([16.0, 0.02, 50.0], [20.0, 0.35, 1000.0]),
    )
    v0_t, c_t, b_t = float(popt[0]), float(popt[1]), float(popt[2])
    tait_rms = float(np.sqrt(np.mean((_tait_v(p_fit, v0_t, c_t, b_t) - v_fit) ** 2)))

    v_water = np.empty_like(p_grid)
    sources: list[str] = []
    for i, p_mpa in enumerate(p_grid):
        pv = float(p_mpa)
        if pv >= p_lo_avail and pv <= p_hi_avail:
            v_water[i] = _invert_v(pv)
            sources.append("IAPWS-95")
        else:
            v_water[i] = float(_tait_v(np.array([pv]), v0_t, c_t, b_t)[0])
            sources.append("Tait-extrap")

    # Guard tiny junction step if p_lo_avail > 0 by anchoring Tait scale smoothly at p_lo_avail
    if p_lo_avail > 0.0 and any(s == "Tait-extrap" for s in sources):
        v_at_join_iapws = _invert_v(p_lo_avail)
        v_at_join_tait = float(_tait_v(np.array([p_lo_avail]), v0_t, c_t, b_t)[0])
        shift = v_at_join_iapws - v_at_join_tait
        for i, s in enumerate(sources):
            if s == "Tait-extrap" and p_grid[i] < p_lo_avail:
                v_water[i] += shift

    if not np.all(np.diff(v_water) < 0.0):
        bad = np.where(np.diff(v_water) >= 0.0)[0]
        raise RuntimeError(
            f"Liquid water volume not strictly decreasing at T={temp_k} K; first bad idx={bad[0]} "
            f"(P={p_grid[bad[0]]:.3f}->{p_grid[bad[0]+1]:.3f}, v={v_water[bad[0]]:.6f}->{v_water[bad[0]+1]:.6f})"
        )

    meta = {
        "p_iapws_min_mpa": p_lo_avail,
        "p_iapws_max_mpa": p_hi_avail,
        "v0_tait_cm3_mol": v0_t,
        "C_tait": c_t,
        "B_tait_MPa": b_t,
        "tait_fit_rms_cm3_mol": tait_rms,
    }
    return v_water, sources, meta


def main() -> None:
    ref_275 = json.loads(REF_275_PATH.read_text(encoding="utf-8"))
    p_log = np.geomspace(0.1, 100.0, 40, endpoint=False)
    p_lin = np.linspace(100.0, 1200.0, 111)
    p_grid = np.unique(np.concatenate([[0.0], p_log, p_lin]))
    assert p_grid.size == 152

    payload: dict[str, Any] = {
        "temperatures_k": TEMPS_K,
        "h2_eos": "NIST Leachman et al. (2009) normal hydrogen via CoolProp (PT_INPUTS)",
        "water_eos": "IAPWS-95 liquid branch via CoolProp (DmassT_INPUTS; local Tait fill below p_iapws_min at <=255 K)",
        "by_temperature": {},
    }

    max_h2_diff_275 = 0.0
    print("Generating EOS tables for 250..300 K (5 K steps):")
    for temp_k in TEMPS_K:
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

        if temp_k == 275.0:
            for r_new, r_ref in zip(h2_rows, ref_275["h2"], strict=True):
                rel = abs(r_new["fugacity_MPa"] - float(r_ref["fugacity_MPa"])) / float(r_ref["fugacity_MPa"])
                if rel > max_h2_diff_275:
                    max_h2_diff_275 = rel

        v_water, sources, meta = _build_liquid_water_branch(temp_k, p_grid)
        pv_integ = np.zeros_like(p_grid)
        for i in range(1, p_grid.size):
            dp = float(p_grid[i] - p_grid[i - 1])
            pv_integ[i] = pv_integ[i - 1] + 0.5 * float(v_water[i - 1] + v_water[i]) * dp * 1e-3

        if temp_k == 275.0:
            mask_1000 = p_grid <= 1000.0
            ref_v = np.array([float(r["v_cm3_mol"]) for r in ref_275["water"]], dtype=np.float64)
            ref_pv = np.array([float(r["pv_integ_kj_mol"]) for r in ref_275["water"]], dtype=np.float64)
            max_v_diff = float(np.max(np.abs(v_water[mask_1000] - ref_v[mask_1000])))
            max_pv_diff = float(np.max(np.abs(pv_integ[mask_1000] - ref_pv[mask_1000])))
            print(
                f"  [275 K water check, P<=1000] max |dv| = {max_v_diff:.3e} cm^3/mol, "
                f"max |d(pv)| = {max_pv_diff:.3e} kJ/mol"
            )
            if max_v_diff > 2e-3 or max_pv_diff > 1e-5:
                raise RuntimeError(f"275 K water mismatch vs M3: dv={max_v_diff}, dpv={max_pv_diff}")

        entry = {
            "temperature_k": temp_k,
            "water_branch_meta": meta,
            "h2": h2_rows,
            "water": [
                {
                    "P_MPa": float(p_grid[i]),
                    "v_cm3_mol": float(v_water[i]),
                    "pv_integ_kj_mol": float(pv_integ[i]),
                    "source": sources[i],
                }
                for i in range(p_grid.size)
            ],
        }
        t_key = f"{temp_k:.1f}"
        payload["by_temperature"][t_key] = entry

        n_iapws = sum(1 for s in sources if s == "IAPWS-95")
        eos_t = ThermoEOS275K.from_dict(entry)
        melt_str = "liquid at P>=0"
        if eos_t.delta_mu_ice_l(0.0) < 0.0 and eos_t.delta_mu_ice_l(300.0) > 0.0:
            pm = brentq(lambda p: eos_t.delta_mu_ice_l(p), 0.0, 300.0)
            melt_str = f"P_melt(Ih->Lw)={pm:.2f} MPa"
        f500 = eos_t.h2_fugacity_mpa(500.0)
        print(
            f"  T={temp_k:5.1f} K | IAPWS={n_iapws:3d}/152 (p_min={meta['p_iapws_min_mpa']:4.1f}, "
            f"p_max={meta['p_iapws_max_mpa']:6.1f}) | v_L(0)={v_water[0]:.4f}, v_L(1000)={np.interp(1000, p_grid, v_water):.4f} "
            f"| f(500)={f500:8.1f} MPa | {melt_str}"
        )

    payload["h2_275k_verification_max_rel_err"] = max_h2_diff_275
    print(f"275.0 K H2 verification vs eos_h2_water_275K.json: max rel err = {max_h2_diff_275:.3e}")
    if max_h2_diff_275 >= 1e-12:
        raise RuntimeError(f"275 K H2 mismatch: {max_h2_diff_275:.3e}")

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_PATH}")


if __name__ == "__main__":
    main()
