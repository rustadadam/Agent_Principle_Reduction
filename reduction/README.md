# reduction/

Agent- and game-agnostic reduction code. A file is added here by the PR that builds it.

- `__init__.py` — empty; makes `reduction` a package.
- `stats.py` — per-coordinate mean and SE over episodes, the SE = 0 drop mask, paired differences.
- `stats.py` also holds `z_scores`: delta over SE, infinite when it moved with no spread.
- `fidelity.py` — parses and cumulates reduction steps, applies them to a genome, and gives the within-2-SE fraction, the population step verdict and the last passing step.
- `sensitivity.py` — finite-difference probes, measured Jacobian, Fisher matrix, eigen-analysis, `probe_values`, `fisher_bundle`, the G1 top-direction agreement and `g1_gate`.
- `flips.py` — flip values for switch and banded genes, the paired flip effect, and its rms-z summary.
- `report.py` — Level 1 and emulator tidy tables (spectrum, loadings, Jacobian, flips, fit and noise ceiling, G2 diagnosis), their plots, and `load_level1` / `load_emulator_run`.
- `report_fidelity.py` — the fidelity ladder: `fidelity_table` (genome x step rows from a run), `step_table` (verdict per step), and the ladder and popularity plots.
- `emulator.py` — Sobol-plus-local gene design, and a two-layer tanh JAX MLP (fit, predict, jacobian) on standardized decisions.
- `emulator.py` adds `hold_parameters`: the same network with chosen inputs fixed at the centre, folded into layer one.
- `relevon_files.py` — writes a fitted emulator as Relevon's `model.py`, `parameters.py`, `statistical_configuration.py` and `dataset.py`, and `check_files` loads them with a stub `relevon`.
- `report_performance.py` — the replication of the performance findings: `r2_table`, `single_table`, `gene_drop_table` (from `performance.npz` runs, one per pool), `verdicts` (P1–P3 in the native pool), and the two plots.
- `behaviour.py` — per-phase behaviour summaries, final-round performance, and cross-validated R² (ridge, boosted) overall, per feature group and with each column dropped; `seed` shuffles the folds (0 is the registered split).
- `footprint.py` — population SDs and natural-unit Jacobians, per-knob behaviour and performance effects, the behavioural footprint, principal angles and per-feature energy.
- `report_footprint.py` — natural-unit knob table (`knob_table`, `left_out_genes`), the noise-floor rank (`rank_table`), the footprint's per-feature energy (`footprint_table`, `top_features`), and the two plots.
- `report_principles.py` — does the footprint describe a whole population: weighted population behaviour, F4 against P4 (`angle_table`), variance shares (`variance_table`), R² on direction scores (`performance_table`, `performance_spread`), and the two plots.
- `transform.py` — gene <-> theta (logit) transform and the gene-to-theta Jacobian scaling.
