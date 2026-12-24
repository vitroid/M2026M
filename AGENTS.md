# AGENTS.md — AI-Agent Entry Point for M2026M

This repository is structured as an **Agent-Native Research Artifact** for:

> **Masakazu Matsumoto**, *Transfer-Matrix Formulation of One-Dimensional Channel Occupancy Free Energy and the 250–300 K $\mathrm{H_2\text{–}H_2O}$ Pressure–Temperature–Composition Phase Diagram* (2026).

- **Permanent Archive (`v1.0`, ISO/IEC 18670 SWHID)**: [`swh:1:rel:a0551ded24b3a56ec35e448add09434c833b2cc4`](https://archive.softwareheritage.org/swh:1:rel:a0551ded24b3a56ec35e448add09434c833b2cc4;origin=https://github.com/vitroid/M2026M;visit=swh:1:snp:f3dacbe95f8a237dc1d0a6dcecaa6ceaea00ae23) (commit `swh:1:rev:e987f88e331128a0350af49ab1cacdfa37d7c7e1`)

## 1. Source-of-Truth Hierarchy

Treat files in the following authority order when inspecting, auditing, or extending this work:

1. **Executable logic & automated assertions**: core package shims in `channel_f/`, benchmark and plotting scripts in `scripts/`, saved JSON outputs in `data/`, automated claim & manuscript-sync tests in `tests/test_claims.py`, and the pinned companion library `vdwp` (`vdwp.channel` / `vdwp.cage` v0.3.1, GitHub `https://github.com/vitroid/vdwp`, commit `7eedccda1727553af1dfe7535202dd26f906d3d3`).
2. **Machine-readable scientific specification**: `claims.yaml` (assumptions `A1`–`A6`, model provenance, quantitative claims `C1`–`C6`, explicit non-claims `NC1`–`NC5`).
3. **Exploration & review record**: `EXPLORATION.md` (dead ends, numerical pitfalls, grid-convergence and speed benchmarks, Phase 2B audit log `R0`–`R7`).
4. **Human-readable manuscript renderings**: `manuscript/M2026M.tex`, `manuscript/M2026M.pdf` (English), `manuscript/M2026M-ja.tex`, `manuscript/M2026M-ja.pdf` (Japanese), synchronized Markdown source `manuscript/channel-f-ja.md`, and the companion beginner guide `manuscript/transfer-matrix-guide-ja.md`.

If any discrepancy is detected between a manuscript and the code/`data/`/`claims.yaml`, **treat it as a bug** and open a `peer-review` Issue or PR.

## 2. Environment & Verification Commands

- Python `>= 3.11` with `numpy`, `scipy`, `matplotlib`, `pyyaml`, and `vdwp` at commit `7eedccda1727553af1dfe7535202dd26f906d3d3` (`CoolProp` is only needed to regenerate the pre-tabulated EOS JSON files via `scripts/generate_eos_*.py`).
- Note: `Makefile` sets `UV_PROJECT_ENVIRONMENT := $(HOME)/.local/share/venvs/M2026M` to keep virtual environments out of synced folders.

```bash
# 1. Verify all unit tests, quantitative claims, and code-vs-manuscript sync
uv run python -m unittest discover -s tests -v

# 2. Fast claims + M3 phase-diagram subset
make test-claims

# 3. Reproduce benchmarks, figures, and PDFs (English + Japanese)
make bench-m1 bench-m2 bench-m3 bench-m4 audit-phase2b
make figs
make pdf
```

## 3. Core Assumptions & Explicit Non-Claims

Read `claims.yaml` (`assumptions` and `non_claims`) before extrapolating or citing:

- **Core assumptions**: Classical rigid-host, spherical-guest LJ Hamiltonian (`A1`); verified single-file ordering for $\mathrm{H_2}$ in Ice XVII (`A2`, full-pitch span `1.91–2.16 AA < 2.958 AA`); guest–guest cutoff `2.5 * sigma_HH` with tail error `< 0.14%` (`A3`); pure liquid water ($a_w = 1$) + hexagonal Ice $\mathrm{I_h}$ below `273.15 K` without high-pressure ices or $C_1$ (`A4`); NIST Leachman (2009) normal-$\mathrm{H_2}$ EOS, IAPWS-95 liquid water, Murnaghan solid compressibility $K_0 = 9.0\,\mathrm{GPa}, K' = 4.0$, zero host thermal expansion (`A5`); classical-only baseline (`A6`).
- **Explicit non-claims (do NOT over-extrapolate)**:
  - `NC1`: Nuclear quantum effects (ZPE, Feynman–Hibbs, 2D transverse subbands) for $\mathrm{H_2}$ are excluded and deferred to a joint 0D+1D follow-up study.
  - `NC2`: $\mathrm{H_2}$ quadrupole electrostatics, Ice XVII proton-disorder electrostatic fluctuations, and host lattice relaxation are excluded.
  - `NC3`: High-pressure pure-water ices (III, V, VI) and filled ices $C_1$/$C_2$ are excluded (`250 K` $\mathrm{I_h}$ melting at `211.7 MPa` lies just above the experimental `Ih–III–Lw` triple point near `~251 K, 210 MPa`).
  - `NC4`: Empty-$C_0$ $\Delta\mu_0^{C_0} = 1.58\,\mathrm{kJ/mol}$ and $\Delta h_0^{C_0} = 1.49\,\mathrm{kJ/mol}$ are **not** fitted to the experimental `350–400 MPa` `sII -> C0` transition pressure.
  - `NC5`: Single-file transfer operators do not apply to wider channels where guest molecules can pass each other.

## 4. Open Extension Hooks (For Forking Agents & Researchers)

1. **Joint 0D+1D nuclear quantum corrections**: Replace bare LJ interactions in both `vdwp.cage` (sII) and `vdwp.channel` ($C_0$) with 2nd/4th-order Feynman–Hibbs effective potentials, validated against 3D Schrödinger eigenstates ($n=1$) and lightweight PIMC.
2. **Quadrupole, proton disorder, and anisotropic elasticity**: Incorporate $\mathrm{H_2}$ quadrupole electrostatics, proton-disordered host configurations from `GenIce3`, and guest-induced cell swelling into the `sII -> C0` transition calculation.
3. **Extension to $C_1$ (filled ice II) and $C_2$ phases**: Add segmented-cage or 1D models for higher-pressure filled ices to capture the `C0 -> C1 + H2` release transition above `1 GPa`.
4. **Non-symmetric 1D channels**: Apply `vdwp.channel.host.ChannelLattice` with `screw_order=1, screw_rot_xy=np.eye(2)` to arbitrary periodic channels without helical symmetry.
5. **Open peer review**: Submit structured verification reports, counterexamples, or critiques using `.github/ISSUE_TEMPLATE/peer-review.yml`.
