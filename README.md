# Replication files: "Local Agreements, Global Spillovers: The Geometry of Underprovision"

Tomohiro Uchiyama (Soka University), t.uchiyama2170@gmail.com

This repository holds the code and data for every computation in the paper. The theory needs no data. The numerical cases
(Figure 1, Table 5 and the tests in Sections 6 and 7) are in `theory/`. The trade-agreement illustration (Section 9 and
Appendices D and E) is in `trade/`. Table and figure numbers refer to the current version of the paper.

## Data availability

| Data | Source | Used for | Included |
|---|---|---|---|
| DESTA dyadic list of treaties, version 02.03 (`desta_list_of_treaties_02_03_dyads.xlsx`) | Dür, Baccini and Elsig (2014), "The design of international trade agreements: introducing a new dataset", *Review of International Organizations* 9, 353–375; https://www.designoftradeagreements.org/downloads/ | treaty membership (all of `trade/`) | Yes, `trade/data/raw/`, unchanged; redistributed with the permission of the DESTA team (M. Elsig, December 2026). The latest version is on the DESTA website. |
| List of the 80 economies of the OECD Inter-Country Input-Output tables, 2025 edition, without the Rest of the World | OECD | defines the economies | `trade/data/inputs/economies80.csv` (ISO3 and ISO numeric codes) |

Hand-built inputs in `trade/data/inputs/`: `uk_withdrawals.csv` (the United Kingdom leaves 40 EU-linked agreements in 2020) and
`regions5.csv` (five regions, used as a control in the formation test; our own coding).

Derived data in `trade/data/derived/`: `treaty_membership.csv` (made by `01_membership.py`) and `completion_checks.csv` (the 76
checks of the baseline completion, made by `02_architecture_2022.py`).

## Requirements

Python 3.9 or later with numpy, scipy, pandas, matplotlib and openpyxl (`pip install -r requirements.txt`). No GPU is
needed, and any laptop will do. Random draws use fixed seeds, so every output is reproduced exactly. Run times on one
core: under a minute for each script in `theory/`, about 15 minutes for `trade/` in all.

## How to run

```
pip install -r requirements.txt
cd theory
python table5_geometry.py
python figure1_spread.py
python screening_test.py
python additivity_test.py
cd ../trade
sh run_all.sh
```

Each script in `theory/` writes its output next to itself. The scripts in `trade/` write to `trade/output/` and
`trade/data/derived/`. The outputs are also committed, so they can be compared with a fresh run.

## Program-to-output map

| Output in the paper | Script | Output file |
|---|---|---|
| Figure 1, and the relief shares in Appendix C (58 and 26 percent, factor 2.7 per step) | `theory/figure1_spread.py` | `figure1_spread.png` (shares printed) |
| Table 5 (Appendix C), and the values and shares on flat and curved maps quoted in the text | `theory/table5_geometry.py` | `table5_geometry.csv` |
| Screening test (Section 6, Appendix C) | `theory/screening_test.py` | `screening_test.csv` |
| Additivity test (Section 7, Appendix C) | `theory/additivity_test.py` | `additivity_test.csv` |
| Appendix E: memberships and base treaties | `trade/code/01_membership.py` | `data/derived/treaty_membership.csv` |
| Section 9 and Appendix E: links, clustering, checked triangles, uncovered cycles, candidates, baseline completion and its gap; Appendix D: targeted checks versus random | `trade/code/02_architecture_2022.py` | `architecture_2022.csv`, `data/derived/completion_checks.csv`, `targeted_design.csv`, `targeted_checks.csv` |
| The numbers in Appendix D on the decomposition (with medians by decile) | `trade/code/03_values_2022.py` | `values_summary.csv`, `decomposition_deciles.csv`, `candidate_values.csv` |
| Appendix D: the package; Section 9: hold-up (Ukraine, Costa Rica, Germany, France) and the EU-28 | `trade/code/04_package_holdup.py` | `package.csv`, `holdup.csv` |
| Table 4 and the formation results in Section 9 | `trade/code/05_formation.py` | `table4_formation.csv`, `formation_panel.csv` |
| Table 6 and the robustness paragraph in Section 9 (including the weight of the weakest directions) | `trade/code/06_robustness.py` | `table6_robustness.csv`, `weakest_directions.csv` |

`theory/maps.py` holds the shared functions for the numerical cases: the boundary map of a triangulated disk, the response
profile `u = H^{-1} b` of a candidate, and the value `S`, the members' gain and the share `s` from Proposition 1.
`trade/code/common.py` holds the shared functions for the trade data, including the triadic standard errors.

## Constructions

* **Table 5.** In each architecture, a country with three partners is placed at the centre, and the triangle of its
  partners is the candidate (`F = q = 3`). Flat maps are hexagonal patches of the triangular lattice, and Delaunay maps of
  grid points in a disk, each moved uniformly by up to 0.35. Curved maps are the layered {3,7} tiling, and Delaunay maps of
  points spaced 0.9 apart on hyperbolic circles in the Poincare disk. The random draws use `numpy.random.default_rng(1)` in
  the order of the script. The CSV also lists sizes that are not shown in the paper's table.
* **Figure 1.** On a lattice with 817 countries and a hyperbolic Delaunay map with 3,468 countries, the middle triangle is
  left unchecked. Each link is shaded by the unit current from the middle triangle to the border in the network of checks.
* **Screening test.** On the triangular lattice of radius 8, 16, 32 or 64, a country is inserted in the central face, and
  another in each of the three resulting faces. The central triangle, the candidate, then encloses `F = 9` checks, and its
  three sub-triangles are redundant checks. Every other face also receives a country at its centre and is kept as a
  redundant check.
* **Additivity test.** On the triangular lattice of radius 6, 10, 14 or 18, every face is a check. A country with three
  partners is inserted in every upward face with corners `(i,j), (i+1,j), (i,j+1)` with `i` and `j` both even. The three
  faces around it are checks, and the face itself is a candidate.
* **Trade agreements.** Every agreement in force creates a link for each pair of its members and a check for each triple.
  The baseline completion adds, one at a time, the candidate whose boundary has the largest component outside the span of
  the checks already present. In the base years of the formation test, one direction of inconsistency is orthogonal to every
  triangle of links, so no check can detect it and it affects no candidate. `H^{-1}` is therefore computed on the directions
  that checks can detect (eigenvalues above `1e-10`).

The docstring at the top of each script gives the full construction and the formulas used.

## License

The code is released under the MIT License (see `LICENSE`). The DESTA data remain subject to the terms of their authors.
