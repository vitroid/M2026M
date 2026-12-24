# M2026M — 1D Channel Transfer-Matrix Free Energy & 250–300 K H₂–H₂O Phase Diagram

[![SWH](https://archive.softwareheritage.org/badge/swh:1:rel:a0551ded24b3a56ec35e448add09434c833b2cc4/)](https://archive.softwareheritage.org/swh:1:rel:a0551ded24b3a56ec35e448add09434c833b2cc4;origin=https://github.com/vitroid/M2026M;visit=swh:1:snp:f3dacbe95f8a237dc1d0a6dcecaa6ceaea00ae23)

**Masakazu Matsumoto** (Research Institute for Interdisciplinary Science, Okayama University)

> **Title (JA):** 一次元チャンネル型ハイドレートのゲスト占有自由エネルギーに対する転送行列法の定式化と 250–300 K における水素–水系の圧力–温度–組成相図  
> **Title (EN):** *Transfer-Matrix Formulation of One-Dimensional Channel Occupancy Free Energy and the 250–300 K $\mathrm{H_2\text{–}H_2O}$ Pressure–Temperature–Composition Phase Diagram*

This repository is packaged as an **Agent-Native Research Artifact**: executable code, self-contained datasets, machine-readable scientific claims ([`claims.yaml`](claims.yaml)), automated verification tests ([`tests/test_claims.py`](tests/test_claims.py)), and an exploration/peer-review audit log ([`EXPLORATION.md`](EXPLORATION.md)) serve as the primary source of truth, synchronized with the English and Japanese LaTeX/PDF manuscripts ([`manuscript/M2026M.pdf`](manuscript/M2026M.pdf), [`manuscript/M2026M-ja.pdf`](manuscript/M2026M-ja.pdf)) and companion guide ([`manuscript/transfer-matrix-guide-ja.md`](manuscript/transfer-matrix-guide-ja.md)).

- **AI-Agent & Crawler Index**: [`llms.txt`](llms.txt) | [`AGENTS.md`](AGENTS.md) | [`claims.yaml`](claims.yaml)
- **Pinned Companion Library**: [`vdwp`](https://github.com/vitroid/vdwp) (`vdwp.channel` & `vdwp.cage` v0.3.1, commit `7eedccda1727553af1dfe7535202dd26f906d3d3`)

## Key Verified Findings

- **Dual 1D/3D transfer-matrix solvers (`C1`–`C3`)**: Method A (continuous grand-isobaric operator with $3_2$ screw reduction + Mayer NNN correction) and Method B (pruned micro-slice transfer matrix) match analytical solutions to machine precision (Tonks hard rods `5.77e-16`), agree to `3.24e-5` on 1D LJ NN, and agree with independent 3D GCMC-TI (`273.15 K, f = 2000 MPa / P ≈ 285 MPa`: `-1.7177` vs `-1.7191 ± 0.0153 kJ/mol`, `0.09 SE`) and high-pressure GCMC (`f = 400,000 MPa / P ≈ 980 MPa`: `+0.26 SE`).
- **Outward helical radial breathing (`C3`)**: In rigid Ice XVII ($C_0$), $\mathrm{H_2}$ remains strictly single-file (`1.91–2.16 Å < 2.958 Å` across `273–300 K`) while shifting outward radially by `+0.198 Å` (`0.966 → 1.163 Å`) under compression.
- **Unified 275.0 K $P$–$x$ & 250–300 K $P$–$T$–$r$ phase diagrams (`C4`–`C6`)**: Coupling 0D sII multi-occupancy (`v0 = 22.15 cm^3/mol`) with 1D $C_0$ (`dmu0 = 1.58 kJ/mol`, `dh0_ice = 1.49 kJ/mol`, $K_0 = 9.0\,\mathrm{GPa}$) reproduces `Lw+sII+F` at `244.8 MPa`, yields `sII+C0+F` at `540.3 MPa` and `C0+Lw+sII` at `551.5 MPa` (`11.2 MPa` coexistence band), and identifies two quadruple points: `Q1` (`Ih+Lw+sII+F`: `263.6 K, 103.3 MPa`) and `Q2` (`Lw+sII+C0+F`: `283.6 K, 549.2 MPa`). Method A-3D and B-3D agree within `1.91%` across all invariants (`250, 275, 300 K`).

## Artifact Map

| Path | Role |
| :--- | :--- |
| [`AGENTS.md`](AGENTS.md) | AI-agent entry point, Source-of-Truth Hierarchy, extension hooks |
| [`llms.txt`](llms.txt) | Standardized primary-source index for AI agents and search crawlers |
| [`claims.yaml`](claims.yaml) | Machine-readable assumptions (`A1`–`A6`), models, claims (`C1`–`C6`), and `non_claims` (`NC1`–`NC5`) |
| [`EXPLORATION.md`](EXPLORATION.md) | Dead ends, numerical pitfalls, convergence/speed benchmarks, and peer-review audit log (`R0`–`R7`) |
| [`tests/test_claims.py`](tests/test_claims.py) | Fast automated verification of `claims.yaml`, metadata integrity, and manuscript numeric sync |
| [`CITATION.cff`](CITATION.cff) / [`codemeta.json`](codemeta.json) | CFF 1.2.0 and CodeMeta 3.0 citation metadata |
| [`LICENSE`](LICENSE) | Dual license: **MIT** (code/tests/metadata) + **CC-BY-4.0** (manuscripts/figures/datasets/prose) |
| [`.github/ISSUE_TEMPLATE/peer-review.yml`](.github/ISSUE_TEMPLATE/peer-review.yml) | Structured open peer-review Issue template for humans and AI agents |
| `channel_f/` | Thin package shims re-exporting `vdwp.channel.*` plus `thermo_h2o.py` and `phase_diagram.py` |
| `scripts/` | Reproducible M1–M4 calculation, Phase 2B audit, and figure-generation scripts |
| `data/` | Self-contained EOS tables, validation JSONs, and phase-diagram summaries |
| `figures/` | Publication figures (`fig_h2_px_275K.{png,pdf}`, `fig_h2_ptx_250_300K.{png,pdf}`) |
| `manuscript/M2026M.{tex,pdf}` | English LaTeX manuscript and compiled PDF (`references.bib` shared) |
| `manuscript/M2026M-ja.{tex,pdf}` | Japanese LaTeX manuscript and compiled PDF |
| `manuscript/channel-f-ja.md` | Synchronized Japanese Markdown manuscript |
| `manuscript/transfer-matrix-guide-ja.md` | Beginner companion guide expanding Section 2.1 from $2 \times 2$ matrices |

## Quick Verification & Reproduction

```bash
# 1. Run full test suite (unit tests, claims, metadata, and manuscript sync)
uv run python -m unittest discover -s tests -v

# 2. Reproduce benchmarks, figures, and Japanese PDF
make bench-m1 bench-m2 bench-m3 bench-m4 audit-phase2b
make figs
make pdf
```

## Open Peer Review

Human researchers and AI agents are welcome to submit verification reports, counterexamples, or extension proposals using the [Open Peer Review issue template](.github/ISSUE_TEMPLATE/peer-review.yml). Please consult [`AGENTS.md`](AGENTS.md) and [`claims.yaml`](claims.yaml) first.

## Permanent Archive (Software Heritage)

Tag `v1.0` of this repository is permanently archived in [Software Heritage](https://archive.softwareheritage.org/) (ISO/IEC 18670 SWHID):

- **Release (`v1.0`)**: [`swh:1:rel:a0551ded24b3a56ec35e448add09434c833b2cc4`](https://archive.softwareheritage.org/swh:1:rel:a0551ded24b3a56ec35e448add09434c833b2cc4;origin=https://github.com/vitroid/M2026M;visit=swh:1:snp:f3dacbe95f8a237dc1d0a6dcecaa6ceaea00ae23)
- **Commit (`e987f88`)**: `swh:1:rev:e987f88e331128a0350af49ab1cacdfa37d7c7e1`
- **Snapshot**: `swh:1:snp:f3dacbe95f8a237dc1d0a6dcecaa6ceaea00ae23`

## Citation

> Masakazu Matsumoto, *"Transfer-Matrix Formulation of One-Dimensional Channel Occupancy Free Energy and the 250–300 K $\mathrm{H_2\text{–}H_2O}$ Pressure–Temperature–Composition Phase Diagram"* (2026). Repository: https://github.com/vitroid/M2026M

See [`CITATION.cff`](CITATION.cff) and [`codemeta.json`](codemeta.json) for structured metadata including the verified Software Heritage SWHIDs.

## License

- **Code, scripts, tests, and structured metadata**: [MIT License](LICENSE)
- **Manuscripts, figures, datasets, and prose documentation**: [CC BY 4.0](LICENSE)
