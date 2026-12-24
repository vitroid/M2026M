# EXPLORATION.md — Dead Ends, Thresholds, and Review Audit Log

This file records hypotheses, design decisions, negative knowledge, numerical pitfalls, parameter-space thresholds, and review audits for `M2026M` (formerly prototyped as `channel-f`; Native-First Mode 2).

## 0. Project Scope & Confirmed Decisions

- **Core question**: Formulate and compute the classical occupancy free energy of guest molecules inside continuous 1D hydrate channels (starting with Ice XVII / $C_0$, `unj` topology) via transfer-matrix statistical mechanics, unified with 0D cage free energies (`vdwp`) on a single grand-potential convex hull.
- **Guest scope (initial release)**: Classical single-component guest first, targeting $\mathrm{H_2}$ (no assumption that $C_0$ forms with other guests yet). Multi-component mixtures and systematic $C_0$ guest screening are deferred.
- **Quantum corrections**: Explicitly deferred to a future joint 0D+1D study.
- **Verification strategy**: Two independent transfer-matrix formulations cross-checked against each other and against an independent 1D Grand Canonical Monte Carlo (GCMC) + thermodynamic integration (TI) reference:
  - **Method A** (`channel_f/transfer_continuous.py`): Continuous grand-isobaric transfer operator $\mathcal{K}(\Pi)$ (exact for nearest-neighbor interactions, with optional 1st-order NNN cumulant correction).
  - **Method B** (`channel_f/transfer_slab.py`): Pruned micro-slice transfer matrix $\mathbf{T}_{\mathrm{slab}}$ (exact for finite-range multi-neighbor interactions within $r_{\mathrm{cut}}$ on the slice grid).
  - **Reference** (`channel_f/gcmc_1d.py`): Independent periodic 1D GCMC with minimum-image all-pair energy evaluation and Gauss–Legendre TI spreading pressure.
- **Target endpoint**: Room-temperature ($T \approx 270\text{–}300\,\mathrm{K}$) $P\text{–}x$ phase diagram for $\mathrm{H_2\text{–}H_2O}$ (Ice $\mathrm{I_h}$ / liquid water $\leftrightarrow$ sII $\leftrightarrow$ $C_0$ [Ice XVII] $\leftrightarrow$ $C_1$ [filled ice II]).
- **Library integration path**: Prototyped cleanly in `channel_f/` using `vdwp`-compatible typing and conventions (`numpy`/`scipy`, `from __future__ import annotations`, Å and reduced $\beta E$ / $\mathrm{kJ/mol}$ helpers) so validated solvers can be promoted into `vdwp.channel`.

## 1. Dead Ends & Abandoned Approaches

- **Naïve trapezoidal tail for continuous transfer operator $\mathcal{K}(\Pi)$**: Using the discrete trapezoidal sum $\Delta\tilde{z} \sum_{m \ge M_c} e^{-\beta\Pi(mc+\delta)}$ introduces an $O(\Delta\tilde{z}^2)$ bias on the pure-exponential ideal tail. Replaced by the exact telescoping bin integral $\frac{2\sinh(\beta\Pi \Delta\tilde{z}/2)}{\beta\Pi} \frac{e^{-\beta\Pi(M_c c + \delta)}}{1 - e^{-\beta\Pi c}}$ (with `expm1`/Taylor guards for small arguments) and exact `[max(lo, sigma), hi]` overlap integrals for hard rods, recovering machine precision (`~1e-15`) for both ideal gas and unaligned Tonks hard rods.
- **Global `allowed_d` pruning for Method B-3D (`transfer_3d.py`)**: Because the Ice XVII helical groove rotates by $120^\circ$ every $c/3 = 2.02\,\mathrm{\AA}$, two $\mathrm{H_2}$ molecules only `1.51 AA` apart axially can have a 3D chord distance of `2.06 AA` (`beta*u < 15 kT`). Global `allowed_d` ignores the angular phase and exploded past `80,000` states at `n_slices=16, n_sub=3`. Replaced by exact per-slice `(t, d, alpha, beta)` state enumeration, reducing `n_slices=16, n_sub=3, r_cut=2.5*sigma, u_prune=40` to `16,020` states (`5,781` at `n_slices=12`).
- **Centroid-only $N_\perp = 1$ reduction (`B1c`) at high pressure**: Collapsing the helical cross-section to a single centroid misses lateral breathing under compression (`+0.027 kJ/mol` bias at `2000 MPa`, `+0.050 kJ/mol` bias at `5000 MPa` relative to `B1b`/A-3D).

## 2. Numerical Pitfalls & Performance Notes

- **SciPy `spline_filter1d` `mode="wrap"` vs. `mode="grid-wrap"` (CRITICAL)**: On a periodic $z$ grid of length `n_z` with spacing `c / n_z` (endpoint NOT duplicated), `mode="wrap"` wraps with period `n_z - 1`, causing a huge **`6.08 kJ/mol`** error near `z = c` (`0.045 kJ/mol` at `z = 0`). Switching to `mode="grid-wrap"` (with explicit 3-layer periodic z-padding for `map_coordinates(..., mode="nearest")`) reduced the accessible-channel RMS error **470x**: `9.32e-2 -> 1.99e-4 kJ/mol` (max `5.57e-4 kJ/mol`; `z=0` error `-5.33e-14 kJ/mol`).
- **Cartesian `xy` quadrature grid vs. $120^\circ$ screw symmetry**: The exact `c0te` $3_2$ screw operation `(-x+y, -x, z+1/3)` is invariant to `< 1e-12 AA` (and exact LJ energy invariant to `< 1e-12 kJ/mol`). Because a square `xy` quadrature grid is not $120^\circ$-rotation invariant, screw-reduced vs. full-pitch Method A-3D shows tiny grid-phase residuals (`8.0e-4` at `h_xy=0.35`, `3.3e-6` at `h_xy=0.25`, `2.1e-5` at `h_xy=0.20`).
- **Virtual environment placement**: Pin `UV_PROJECT_ENVIRONMENT := $(HOME)/.local/share/venvs/M2026M` in `Makefile` so `.venv/` is never created inside the Dropbox-synced repository.
- **Reduced unit convention in 1D core**: Lengths in $\mathrm{\AA}$, dimensionless potentials $\beta w(z)$ and $\beta u(r)$, activity $z$ in $\mathrm{\AA}^{-1}$, spreading pressure $\beta\Pi$ in $\mathrm{\AA}^{-1}$, linear density $\rho$ in $\mathrm{\AA}^{-1}$.
- **Script import path (`make bench-m1`)**: `python scripts/bench_1d_validation.py` puts `scripts/` on `sys.path[0]` rather than the repo root; `Makefile` sets `PYTHONPATH=.` for `bench-m1`.
- **Periodic ideal-gas $O(\Delta\tilde{z}^2)$ convergence in Method A**: With constant $w(z)$ (uniform ideal gas and Tonks hard rods), Method A hits machine precision (`0.00e+00` and `5.77e-16`). With a non-constant periodic cosine $w(z)$ and $u \equiv 0$, the Heaviside cutoff at $z' = z$ yields exact $O(\Delta\tilde{z}^2)$ midpoint-rule convergence (`n_z=16: 1.03e-3`, `32: 2.57e-4`, `64: 6.43e-5`, `128: 1.61e-5`, ratio `4.00`). For smooth repulsive-core potentials (LJ/WCA), $e^{-\beta u(0)} = 0$ removes that endpoint discontinuity.
- **Method B ideal-gas $O(h_z)$ single-slice occupancy bias**: Because each slice holds at most one guest, the non-interacting limit converges as $O(h_z)$ (`n_slices=12: 5.82%`, `24: 3.02%`, `48: 1.54%`, `96: 0.78%`). For hard-core/LJ guests with $\sigma \approx 2.96\,\mathrm{\AA}$, two particles cannot occupy the same slice anyway, so accuracy jumps dramatically (`0.03%` at `n_slices=16`, `0.002%` at `n_slices=24` for LJ NN).
- **Method B compactness & speed**: Pruning pairs with $\beta u > 40$ keeps the transfer state space remarkably small for Ice XVII pitch ($c = 6.05\,\mathrm{\AA}$) and $\mathrm{H_2}$-like diameter ($\sigma = 2.96\,\mathrm{\AA}$):
  - Tonks ($r_{\mathrm{cut}} = \sigma$): `24` states at `n_slices=48` (`3.3 ms`, `err=4.0e-4`).
  - Periodic LJ NN ($r_{\mathrm{cut}} = 1.5\sigma$): `54` states at `n_slices=24` (`1.8 ms`), `90` states at `n_slices=32` (`2.5 ms`).
  - Periodic LJ NNN ($r_{\mathrm{cut}} = 2.5\sigma$): `385` states at `n_slices=24` (`4.7 ms`).

## 3. Parameter-Space Thresholds & Fragile Regimes

### M1 Validation Summary (`data/m1_1d_validation.json`, $c = 6.05\,\mathrm{\AA}, \sigma = 2.96\,\mathrm{\AA}$)

| Case | Exact / GCMC Reference | Method A ($\mathcal{K}$) | Method B ($\mathbf{T}_{\mathrm{slab}}$) | Notes |
| :--- | :--- | :--- | :--- | :--- |
| Ideal gas ($z=0.25$) | $\beta\Pi = 0.25000000$ | `0.25000000` (`err=0.00e+00`) | `0.24805104` (`n=96`, `0.78%`) | $O(h_z)$ single-slice occupancy bias in B |
| Tonks rods ($z=1.2$) | $\beta\Pi = 0.38450235$ | `0.38450235` (`n=128`, `5.8e-16`) | `0.38434798` (`n=48`, `24` states, `4.0e-4`) | Exact sub-cell overlap integral in A |
| Periodic ideal ($V_0=1.2$) | $\beta\Pi = 0.27874512$ | `0.27876303` (`n=64`, `6.4e-5`) | `0.27316404` (`n=64`, `2.0%`) | Exact $O(N_z^{-2})$ scaling in A |
| Periodic LJ NN ($r_c=1.5\sigma, z=0.6$) | GCMC $\rho = 0.16218 \pm 0.00038$; TI $\beta\Pi = 0.30186 \pm 0.00105$ | $\beta\Pi = 0.301464$, $\rho = 0.161995$ (`11.9 ms`) | `n=32`: $\beta\Pi = 0.301474$, $\rho = 0.162000$ (`90` states, `2.5 ms`) | A vs B agree to `3.2e-5`; both within `<0.5 SE` of GCMC |
| Periodic LJ NNN ($r_c=2.5\sigma, z=3.5$) | GCMC $\rho = 0.24214 \pm 0.00099$; TI $\beta\Pi = 0.68312 \pm 0.00183$ | NN: `0.681347`; +lin: `0.682155`; +may: `0.682161` | `n=24`: $\beta\Pi = 0.682009$, $\rho = 0.240465$ (`385` states, `4.7 ms`) | NNN correction shrinks A-vs-B gap 4.5x (`-6.6e-4 -> +1.5e-4`); B within `0.61 SE` of TI and `1.69 SE` of GCMC |

- **Thermodynamic consistency**: Finite-difference $d(\beta\Pi)/d(\ln z)$ matches analytical eigenvector $\rho$ to `< 1e-7` for both Method A and Method B.
- **Note on NNN linear vs. Mayer**: At $z=3.5, \beta\varepsilon=0.6$ (`loading = 1.45` guests/pitch), the NNN correction is small (`+0.00081`, ~`0.12%` of $\beta\Pi$), and Bogoliubov linear and Mayer-cumulant estimates agree closely (`0.000808` vs. `0.000814`). At denser $\mathrm{H_2}$ fillings (`loading ~ 2.5–3.0` guests/pitch), NNN interactions will be much larger and Method B (exact finite-range) will be essential for cross-checking.

### M2 Validation Summary (`data/m2_ice17_h2_validation.json`, Ice XVII `c0te` + `H2_Michels`, $T = 273.15\,\mathrm{K}$)

- Channel geometry: `c0te` ($a=6.177, c=6.054\,\mathrm{\AA}$, $\rho = 0.8972\,\mathrm{g/cm^3}$, $K_H = 6.1489\,\mathrm{\AA}^2$); helical groove minimum `w_min = -6.20 kJ/mol` at $r_\perp \approx 0.92\,\mathrm{\AA}$ (axial corrugation only `0.19 kJ/mol`; cross-section width `< 1.88 AA` at `< +10 kT` so $\mathrm{H_2}$ is strictly single-file).

| $f$ [MPa] | A-3D $\Delta\mu_w$ | A-3D +NNN | $r_A$ | $\langle r_\perp \rangle_A$ [Å] | B-3D (`1c`) | B-3D (`1b`) | B-3D (`3sub`) | GCMC $r$ | GCMC $\langle r_\perp \rangle$ [Å] |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10 | `-0.0363` | `-0.0363` | `0.0155` | `0.967` | `-0.0362` | `-0.0363` | `-0.0363` | — | — |
| 50 | `-0.1631` | `-0.1631` | `0.0632` | `0.971` | `-0.1628` | `-0.1631` | `-0.1630` | `0.0638 ± 0.0010` | `0.970` |
| 200 | `-0.4933` | `-0.4937` | `0.1527` | `0.981` | `-0.4906` | `-0.4934` | `-0.4925` | `0.1550 ± 0.0025` | `0.978` |
| 500 | `-0.8821` | `-0.8836` | `0.2201` | `0.993` | `-0.8744` | `-0.8825` | `-0.8801` | — | — |
| 1000 | `-1.2648` | `-1.2680` | `0.2649` | `1.005` | `-1.2499` | `-1.2652` | `-1.2612` | `0.2678 ± 0.0020` | `1.007` |
| 2000 | `-1.7123` | `-1.7177` | `0.3023` | `1.019` | `-1.6858` | `-1.7121` | `-1.7059` | `0.3080 ± 0.0017` | `1.016` |
| 5000 | `-2.3843` | `-2.3935` | `0.3419` | `1.040` | `-2.3342` | `-2.3814` | `-2.3721` | `0.3388 ± 0.0025` | `1.036` |

- **Independent GCMC-TI at `2000 MPa`**: $\Delta\mu_w^{\mathrm{occ}} = -1.7191 \pm 0.0153\,\mathrm{kJ/mol}$ — matches **A-3D (+NNN)** (`-1.7177`) to `0.0014 kJ/mol` (`0.09 SE`), **B-3D (`boltzmann_avg`)** (`-1.7121`) to `0.46 SE`, and **B-3D (`3sub`)** (`-1.7059`) to `0.86 SE`.
- **Radial breathing**: $\langle r_\perp \rangle$ shifts outward by `+0.073 Å` (`0.967 -> 1.040 Å`, GCMC `1.036 Å`) across `10–5000 MPa` as guests press into the helical wall groove to gain axial packing space.
- **High lattice sensitivity (important for M3/M4 phase diagram!)**: Scaling `c0te` ($a=6.177, c=6.054$) to del Rosso (2016) experimental empty Ice XVII ($a=6.33, c=6.06$, $\rho = 0.853\,\mathrm{g/cm^3}$) deepens $\Delta\mu_w^{\mathrm{occ}}$ by **`-0.146 kJ/mol` at `200 MPa`** (`-0.4937 -> -0.6399`, $r: 0.1527 \to 0.1826$) and **`-0.290 kJ/mol` at `2000 MPa`** (`-1.7177 -> -2.0079`, $r: 0.3023 \to 0.3256$). Cell-parameter choice / compressibility will materially shift the sII–$C_0$–$C_1$ coexistence boundaries.

### M3 Unified $T = 275.0\,\mathrm{K}$ $\mathrm{H_2\text{–}H_2O}$ $P\text{–}x$ Phase Diagram (`data/m3_px_275K_summary.json`, `figures/fig_h2_px_275K.png`)

- **Scope & EOS**: Pure liquid water (`L_w`, pure-water solidification excluded; IAPWS-95 compressible + Tait extrapolation above ~870 MPa, fit RMS `3.94e-3 cm^3/mol`), NIST Leachman (2009) normal-$\mathrm{H_2}$ EOS via `CoolProp` (verified against all 42 entries in `../M2026C/data/h2_leachman2009_fugacity.json`, max rel err **`6.384e-16`**), Murnaghan solid compressibility ($K_0 = 9.0\,\mathrm{GPa}, K' = 4.0$). Stops before $C_1$ (filled ice II).
- **sII Multi-Occupancy (`vdwp.cage`, `data/m3_sii_h2_275K.json`)**:
  - Self-consistent experimental $\mathrm{H_2}$-sII contraction (`a = 17.098 AA`, $v_0 = 22.15\,\mathrm{cm^3/mol}$ vs empty TIP4P/Ice $23.04\,\mathrm{cm^3/mol}$): $f_1^{12}: 146.726 \to 146.771$, $f_2^{12}: 318.056 \to 322.147$, $f_1^{16}: 144.610 \to 144.569$, $f_4^{16}: 608.330 \to 611.088$, $f_5^{16}: 775.736 \to 782.232$, $f_6^{16}: 946.707 \to 955.796\,\mathrm{kJ/mol}$.
  - At $T = 275\,\text{K}$ and $P = 1000\,\text{MPa}$ ($f = 4.53\times 10^5\,\text{MPa}$), uncontracted `sII` reaches $\langle n_{16} \rangle = 4.93$ ($p_5 = 0.517, p_6 = 0.207$) and $\langle n_{12} \rangle = 1.26$; contracted `exp_h2_sii` reaches $\langle n_{16} \rangle \approx 4.30$ and $\langle n_{12} \rangle \approx 1.05$ (`p3 < 1e-4`), confirming that $n \le 6$ in $5^{12}6^4$ and $n \le 2$ in $5^{12}$ are essential.
- **High-Fugacity $C_0$ Validation (`data/m3_c0_h2_275K.json`, $T = 275\,\text{K}$, `c0te`)**:
  - `f = 10,000 MPa`: A-3D(+may) `r=0.3656`, B1b `r=0.3626`, GCMC `r=0.3621 ± 0.0024`.
  - `f = 100,000 MPa`: A-3D(+may) `r=0.4257`, B1b `r=0.4182`, GCMC `r=0.4283 ± 0.0023`.
  - `f = 400,000 MPa` (`P ~ 980 MPa`, GCMC `acc_ins=0.001`): A-3D(+may) `r=0.4529`, B1b `r=0.4434`, GCMC `r=0.4539 ± 0.0048` (**`0.21 SE`!**). Outward radial breathing reaches `<r> = 1.163 Å` at `620,613 MPa` (`+0.197 Å` vs `0.966 Å` at `1 MPa`).
  - Note on `ice17_exp` (`a = 6.33 AA`): wider channel reduces `B1b` `d_first` from `2` to `1` slice at `n_slices=16, u_prune=40`, causing state explosion; solved cleanly with `n_slices=12, u_prune=20`.
- **Key Physical Result — Self-Consistent sII ($v_0=22.15$) vs. Uncontracted sII ($v_0=23.04$)**:
  - Uncontracted empty TIP4P/Ice `sII` ($v_0 = 23.04\,\mathrm{cm^3/mol}$, `SII_PP72` $\Delta\mu_0 = 0.8838\,\mathrm{kJ/mol}$) hits a shallow minimum $\omega_{\mathrm{sII}} = +0.0924\,\mathrm{kJ/mol}$ at `410 MPa` (missing `L_w` by just `0.04 kT`!) and $C_0$ ($v_0 = 20.08$) replaces `L_w` directly at `481.3 MPa`.
  - Self-consistent experimental $\mathrm{H_2}$-sII ($v_0 = 22.15\,\mathrm{cm^3/mol}$, $a = 17.098\,\mathrm{\AA}$) + `c0te` ($\Delta\mu_0^{C_0} = 1.58\,\mathrm{kJ/mol}$) recovers the full `Lw -> sII -> C0 -> F` sequence with two distinct yacht sails:

| Variant | `Lw+sII+F` [MPa] | `sII+C0+F` [MPa] | `Lw+sII+C0` [MPa] | Notes |
| :--- | ---: | ---: | ---: | :--- |
| **Baseline** (`exp_h2_sii` + `c0te`, A-3D+NNN, $\Delta h_0^{C_0}=1.49$) | **`244.8`** ($x_{\mathrm{sII}}=0.207$) | **`540.3`** ($x: 0.247 \to 0.279$) | **`551.5`** ($x: 0, 0.245, 0.276$) | Unified with M4 (`275.0 K`) |
| **Method B-3D** (`boltzmann_avg`, `c0te`) | `244.8` | `549.8` (`+1.74%`) | `560.3` (`+1.58%`) | Dual transfer-matrix agreement `< 1.8%` |
| **Uncontracted sII** (`v0=23.04`) | — | — | (`Lw+C0+F`: `480.0`) | sII misses `Lw` by `+0.092 kJ/mol` |
| **Incompressible solids** ($K_0=\infty$) | — | — | (`Lw+C0+F`: `584.5`) | Solid compressibility strongly favors sII & $C_0$ |
| **`ice17_exp` lattice** (`a=6.33, c=6.06`) | `244.8` | `601.0` | `622.0` | Wider `sII+C0` band (`21.0 MPa`) |
| $\Delta\mu_0(C_0 - \mathrm{sII}) = +0.40\,\mathrm{kJ/mol}$ | `244.8` | `440.4` | `448.4` | Linear shift `~+335 MPa / (kJ/mol)` |
| $\Delta\mu_0(C_0 - \mathrm{sII}) = +0.70\,\mathrm{kJ/mol}$ | `244.8` | `541.6` | `552.8` | Matches baseline (`+0.696 kJ/mol`) |
| $\Delta\mu_0(C_0 - \mathrm{sII}) = +1.00\,\mathrm{kJ/mol}$ | `244.8` | `641.5` | `654.6` | — |

## 4. Adversarial Peer-Review & Revision Audit Log

| Review ID | Reviewer / Model | Finding | Resolution | Verification |
| :--- | :--- | :--- | :--- | :--- |
| R0 | Initial plan | Native-First Phase 2A initialized before premature `claims.yaml`/`CITATION.cff`. | Deferred spec lock-in to Phase 2B after M1–M4 findings stabilize. | `EXPLORATION.md` created |
| R1 | M1 execution | `test_periodic_ideal_gas` initially assumed `rtol=1e-10` for Method A at `n_z=64`, but the asymmetric Heaviside step $\theta(z'-z)$ gives exact $O(\Delta\tilde{z}^2)$ convergence (`6.43e-5` at `n_z=64`, `1.61e-5` at `n_z=128`). | Updated test assertion to verify $O(N_z^{-2})$ scaling (4x error reduction on doubling `n_z`) rather than adding a special-case analytic shortcut. | `tests/test_1d_core.py` |
| R2 | M2 execution | `spline_filter1d(..., mode="wrap")` caused `6.08 kJ/mol` boundary error at `z -> c`; global `allowed_d` pruning exploded B-3D states `> 80,000`. | Switched to `mode="grid-wrap"` (RMS `1.99e-4 kJ/mol`) and exact per-slice `(t, d, alpha, beta)` pruning (`16,020` states at `n_slices=16, n_sub=3`). | `tests/test_3d_ice17.py`, `data/m2_ice17_h2_validation.json` |
| R3 | M3 execution | Uncontracted empty TIP4P/Ice `sII` ($v_0=23.04\,\mathrm{cm^3/mol}$) missed `L_w` by `+0.092 kJ/mol` at `410 MPa`, and first plot draft had hardcoded `Lw+sII`/`sII+F` labels. | Computed self-consistent `exp_h2_sii` ($v_0=22.15\,\mathrm{cm^3/mol}, a=17.098\,\mathrm{\AA}$) ladder in `vdwp.cage`, recovering `Lw -> sII -> C0 -> F` with dynamic labels; kept uncontracted case in sensitivity table. | `tests/test_m3_phase_diagram.py`, `figures/fig_h2_px_275K.png` |
| R4 | Phase 2B Audit A1 | `C0ChannelPhase` paired NNN-corrected free energy `a3d_dmu_nnn_may_kj_mol` with NN-only `a3d_r`, leaving `5.73e-3` Gibbs–Duhem mismatch. | Added `gibbs_duhem_r=True` using exact analytical spline derivative `-d(dmu)/d(RT ln f)`, cutting Gibbs–Duhem error to **`7.19e-10`** and improving `100,000 MPa` GCMC agreement (`-1.18 -> -0.24 SE`; `400,000 MPa`: `+0.26 SE`). | `tests/test_claims.py::test_C4`, `data/phase2b_audit.json` |
| R5 | Phase 2B Audit A2 | Could `±2 SE` SIS sampling noise on `n=3..6` in `5^12 6^4` distort phase boundaries? | Propagated `f_n ± 2 SE` (`n=3..6`): max shift is `1.66 MPa` (`Lw+sII+F`), `2.06 MPa` (`sII+C0+F`), `2.00 MPa` (`C0+Lw+sII`). Negligible vs model/lattice sensitivities. | `tests/test_claims.py::test_C5`, `data/phase2b_audit.json` |
| R6 | Phase 2B Audit A3 | Is `r_cut_gg = 2.5*sigma` (`7.395 AA`) sufficient for guest–guest LJ interactions in `C0`? | Compared `2.5*sigma` vs `3.5*sigma` (`10.353 AA`) in A-3D (+NNN): `-0.00235 kJ/mol` (`0.137%`) at `2,000 MPa` and `-0.00335 kJ/mol` (`0.094%`) at `20,000 MPa`. Tail is negligible. | `tests/test_claims.py::test_C5`, `data/phase2b_audit.json` |
| R7 | `/my-paper-review` referee pass | Major 1–4 (`dh0_ice_C0` mismatch M3 `0.808` vs M4 `1.49`; Fig. 1 `c0te`/`exp`/`Sails`/`Ice XVII` & Fig. 2 `Q2` overlap; missing Methods equations/params & empty-$C_0$ refs; symbol collisions $\alpha,\beta,M,N_z$), Moderate 5–9 (sII charge wording, $P\text{–}T$ exp/Ice III note, full-pitch single-file check up to `300 K` & expanded $C_0$, Intro aim, stale `claims.yaml`), Minor 10–14 (`f` definition in Abstract, `311` vs `312`, Table 2 `P` column, Table 1/5 timing dedup, GenIce/CoolProp/M2026F refs). | Unified `C0ChannelPhase` default `dh0_ice_kj_mol=1.49`; regenerated M3/audit/Fig. 1/Fig. 2; added explicit NNN/1b equations, reproducibility params, `P(f)` at `273.15 K`, full-pitch single-file spans (`1.91–2.16 AA < 2.958 AA`), experimental `Q2` comparison, M2026C-style acknowledgements, and refs `[1]–[17]`; synced `claims.yaml` & `test_claims.py`. | `tests/test_claims.py`, `figures/fig_h2_px_275K.png`, `figures/fig_h2_ptx_250_300K.png` |

### Phase 2B Experimental Benchmark Comparison ($T = 275.0\,\mathrm{K}$, `data/phase2b_audit.json`)

| Observable | Published Experiment | Model (`exp_h2_sii` + `c0te`) | Model (`ice17_exp`) | Assessment |
| :--- | :--- | :--- | :--- | :--- |
| `Lw + sII + F` ($273\text{–}275\,\mathrm{K}$) | `~200–250 MPa` (Dyadin 1999; Mao 2002; Lokshin 2004; Efimchenko 2011) | **`244.8 MPa`** | `244.8 MPa` | Quantitative match |
| `sII` cage occupancies & $r$ | $\langle n_{12}\rangle \approx 1.0$, $\langle n_{16}\rangle = 2\text{–}4$, $r = 0.235\text{–}0.353$ (Lokshin 2004) | $\langle n_{12}\rangle = 0.98\text{–}1.00$, $\langle n_{16}\rangle = 2.48\text{–}3.58$, $r = 0.261\text{–}0.328$ | $r = 0.261\text{–}0.337$ | Quantitative match across stability window |
| `sII -> C0` transition | `~350–400 MPa` (Efimchenko 2011; Strobel 2016; del Rosso 2016) | `541.9 MPa` ($\Delta\mu_0^{C_0-\mathrm{sII}}=+0.70$); `441.9 MPa` ($+0.40$) | `602.9 MPa` | `+140–190 MPa` high (`~0.4–0.5 kJ/mol` effective offset; slope `335 MPa/(kJ/mol)`) |
| `C0` stoichiometry $r$ | nominal ideal 2:1 ($r \le 0.50$; Strobel 2016; del Rosso 2016) | `0.387–0.458` (`542–1000 MPa`) | `0.421–0.481` (`603–1000 MPa`) | Consistent below 0.50; helical breathing drives uptake |
| `sII + C0` coexistence band | not yet resolved (excess-$\mathrm{H_2}$ focus) | **`11.2 MPa`** ($\Delta x = +0.030$) | **`21.0 MPa`** | Testable prediction |

### M4 250–300 K $P\text{–}T$ and 3D $(r, T, P)$ Phase Diagram (`data/m4_ptx_250_300K_summary.json`, `figures/fig_h2_ptx_250_300K.png`)

- **EOS extension**: `scripts/generate_eos_250_300K.py` uses CoolProp `Water` with `DmassT_INPUTS` (skipping the flat VLE plateau via forward `dp/drho > 0.1 MPa/(kg/m^3)`), yielding pure IAPWS-95 liquid water up to `1538–1853 MPa` across all 11 temperatures (`250..300 K`, 5 K steps). `275.0 K` H2 matches M3 to `0.000e+00`; water `pv_integ` (`P<=1000 MPa`) matches M3 to `9.357e-07 kJ/mol`; `v_L(0)` reproduces the ~`277 K` density maximum.
- **Ice Ih & empty $C_0$ enthalpy**: Adds `IceIhPhase` (`v0 = 19.6523 cm^3/mol`, Murnaghan `K0 = 9.0 GPa, K' = 4.0`) and `DEFAULT_DH0_ICE_C0_KJ_MOL = 1.49 kJ/mol` (`SII_PP72.dh0_ice = 0.808` + `M2026F-vop` mW offset `+0.68 kJ/mol`), keeping empty-ice entropy offset near zero (`-0.09 kJ/mol` vs sII `-0.076 kJ/mol`). At `275.0 K`, switching `dh0_ice_C0` from `0.808` (M3) to `1.49 kJ/mol` (M4) shifts `sII+C0+F` slightly from `541.9` to `540.3 MPa` (`-1.5 MPa`).
- **Parallel compute & verification**: `scripts/compute_h2_250_300K.py` (6 workers, `9m48s`; exact reuse of M3 at `275.0 K`). Anchor 3D GCMC checks at `f = 50,000 MPa`: `250 K: r_GD = 0.4146 vs 0.4190 ± 0.0048 (-0.92 SE)`; `300 K: r_GD = 0.4101 vs 0.4091 ± 0.0046 (+0.20 SE)`. Anchor A-3D vs B-3D: `250 K: 1.90% / 1.26%`; `275 K: 1.74% / 1.58%`; `300 K: 1.91%`.
- **Two quadruple points**:
  - `Q1` (`Ih + Lw + sII + F`): **`263.63 K, 103.28 MPa`** (dissociation curve kink where `Ih` melts to `Lw`).
  - `Q2` (`Lw + sII + C0 + F`): **`283.59 K, 549.24 MPa`** (upper thermal limit of `sII`; above `Q2`, `Lw` transforms directly into `C0` from `561.1 MPa` at `285 K` to `689.9 MPa` at `300 K`).
- **`dh0_ice_C0` slope sensitivity (`sII + C0 + F`, `250–280 K`)**: `1.00 kJ/mol -> +1.87 MPa/K` (`493.5 -> 549.6 MPa`), `1.49 kJ/mol -> +1.28 MPa/K` (`507.0 -> 545.5 MPa`), `2.00 kJ/mol -> +0.68 MPa/K` (`521.0 -> 541.3 MPa`).

| $T$ [K] | $P_{\mathrm{melt}}(\mathrm{I_h}\text{–}L_w)$ [MPa] | Key Invariants [MPa] |
| ---: | ---: | :--- |
| 250.0 | `211.7` | `Ih+sII+F=93.7`, `Ih+Lw+sII=211.7`, `sII+C0+F=507.0`, `C0+Lw+sII=551.3` |
| 255.0 | `175.4` | `Ih+sII+F=97.0`, `Ih+Lw+sII=175.4`, `sII+C0+F=513.2`, `C0+Lw+sII=550.3` |
| 260.0 | `135.7` | `Ih+sII+F=100.3`, `Ih+Lw+sII=135.7`, `sII+C0+F=518.2`, `C0+Lw+sII=549.9` |
| 265.0 | `91.0` | `Ih+Lw+F=91.0`, `Lw+sII+F=113.3`, `sII+C0+F=526.7`, `C0+Lw+sII=551.9` |
| 270.0 | `39.0` | `Ih+Lw+F=39.0`, `Lw+sII+F=166.2`, `sII+C0+F=532.2`, `C0+Lw+sII=549.7` |
| 275.0 | — | `Lw+sII+F=244.8`, `sII+C0+F=540.3`, `C0+Lw+sII=551.5` |
| 280.0 | — | `Lw+sII+F=371.8`, `sII+C0+F=545.5`, `C0+Lw+sII=550.4` |
| 285.0 | — | `Lw+C0+F=561.1` |
| 290.0 | — | `Lw+C0+F=603.2` |
| 295.0 | — | `Lw+C0+F=646.1` |
| 300.0 | — | `Lw+C0+F=689.9` |

### Grid Convergence & Computational Speed Benchmarks (same Python/NumPy environment)

- **Method A-3D grid convergence** (`c0te`, $T = 275.0\text{ K}$, $f = 20{,}000\text{ MPa}$, screw-reduced `c/3 = 2.018 AA`, `dw_cutoff_kt = 10.0`):
  - `n_z=6 (dz=0.336 AA), h_xy=0.30 AA` → `165` states (`27.5`/slice): `dmu+NNN = -3.559209 kJ/mol`, `r = 0.386530`, `<r> = 1.07442 AA`, `t = 0.62 s`.
  - **`n_z=8 (dz=0.252 AA), h_xy=0.25 AA` (production)** → **`312` states** (`39.0`/slice): `dmu+NNN = -3.558652 kJ/mol`, `r = 0.386460`, `<r> = 1.07409 AA`, `t = 3.84 s`.
  - `n_z=12 (dz=0.168 AA), h_xy=0.20 AA` → `711` states (`59.2`/slice): `dmu+NNN = -3.558558 kJ/mol`, `r = 0.386447`, `<r> = 1.07403 AA`, `t = 43.69 s`.
  - Difference `312 -> 711` states: `0.000094 kJ/mol` (`0.0026%`), `Δr = 0.000013` while $O(N^3)$ dense eigensolve grows `11.4x`.
- **1D timings** (`data/m1_1d_validation.json`):
  - LJ NN (`r_cut=1.5*sigma`): Method A `15.1 ms`, Method B(`n=32`, `90` states) `3.1 ms` vs 1-pt 1D GCMC `4.89 s`.
  - LJ NNN (`r_cut=2.5*sigma`): Method A `11.9 ms`, Method B(`n=24`, `385` states) `4.7 ms` vs 1-pt 1D GCMC `4.99 s`.
- **3D single-point timings** (`c0te`, $T = 275.0\text{ K}$, $f = 20{,}000\text{ MPa}$):
  - Method A-3D (+NNN, `312` states): `4.08 s` (at `273.15 K, 2000 MPa`: `3.92 s`, `311` states).
  - Method B-3D (`1b`, `25,350` states): `0.96 s` (at `273.15 K, 2000 MPa`: `0.95 s`; `3sub` `16,020` states: `1.03 s`; `1c` `325` states: `0.017 s`).
  - Independent 3D GCMC (1 pt, `200,000` steps, `r` only, `acc_ins = 0.0042`): `9.87 s` (`r = 0.3884 ± 0.0040`).
  - Estimated 12-pt GCMC-TI (1 free-energy point): **`~118.4 s`** (`~29x` slower than A-3D, `~123x` slower than B-3D `1b`), with GCMC acceptance dropping to `0.00087` at `f = 400,000 MPa` while transfer matrices remain noise-free and pressure-independent in runtime.
- **Full 10-new-temperature (250–300 K) parallel campaign** (`scripts/compute_h2_250_300K.py`, 6 workers): **`587.3 s`** (`9m48s`) total wall-clock time (includes `exp_h2_sii` multi-occupancy, 36-pt A-3D isotherms, 2 anchor B-3D isotherms, and 2 anchor 3D GCMC checks).
