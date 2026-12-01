# dumbbot_diplomacy/

Everything specific to DumbBot playing Diplomacy. A file is added here by the PR that builds it.

- `__init__.py` — empty; makes `dumbbot_diplomacy` a package.
- `config.py` — the frozen `DumbBotDiplomacyConfig` and its smoke values.
- `behaviour.py` — the decision vector read from issued orders (`phase_matrix`, `year_readings`, `decision_features`) and `centres_at`; keep by the `country` test, a round is one game year.
- `knobs.py` — the 11 free knobs (`KNOBS`: name, kind, default, `DumbWeights` field), the held items (`FIXED`), and `to_theta`, `from_theta`, `perturb` (log for weights, logit for `play_alternative`).
- `simulate.py` — `play_game` and `run_episodes`: the focal DumbBot among six default DumbBots on the real engine, one coin stream per seat; a game is the movement-phase entries `behaviour` reads (`GameRecord`).
- `smoke.py` — the smoke stage: plays each focal seat once and reads the game back through `behaviour`.
- `measure.py` — `play_vector` (one game as a round-major decision vector, with its zero-filled rounds counted) and `measure` (genomes by episodes, optional process pool, injectable `play`).
- `level1.py` — the probe design in θ (`design_points`, `knob_probes`, `probe_ends`, `probe_means`), feeding stage 1's `jacobian_genes`; no I/O.
- `level1_stage.py` — `run_level1`: plays the design, writes `level1.npz` and `eval_level1.jsonl`, tests gate G1.
- `ladder_order.py` — `loading_order`, `load_loading_order`: the knobs least-loaded first, from `level1.npz`'s resolved signal subspace; written to `config.ladder_order` once.
- `controls.py` — the control movement rules (`CONTROLS`: `random`, the arena's, and `always_hurt`); `play_game(..., control=name)` seats one in the focal seat.
- `population.py` — `Prior`, `default_prior`, `design` (the Latin hypercube in θ), and the ladder's reduction (`ladder_constants`, `reduced_theta`) for an order given to it; no I/O.
- `fidelity_stage.py` — `run_dip_fidelity`: plays each sampled genome and its 11 ladder steps on the same games, writes `fidelity.npz` and `eval_fidelity.jsonl`; refuses an empty `ladder_order`.
- `pools.py` — the fresh pools, no I/O: `check_fresh` (refuses a seed the population, Level 1 or the ladder spent), `fresh_design`, `fresh_episodes`, the per-game opponent draw (`draw_indices`), and `play_outcome` (one game as its decision vector then `outcome_labels`: final centres, their share, centres per year).
- `performance_stage.py` — `run_dip_performance`: plays the fresh design in one pool (`opponents` `default` or `drawn`), writes `performance.npz` and `eval_performance.jsonl`.
- `performance.py` — behaviour to performance on a fresh pool: `load_pool`, `frame` (one row per genome), `crossfit` (the primary: behaviour from one seed half, outcome from the other, both ways, with the ceiling matched to each scored half), `spread` (fold-shuffle), `primary` (same-games diagnostic); constant columns dropped and listed.
- `performance_plot.py` — `plot_crossfit`: the cross-fit R² of behaviour and knobs per pool and target, with the matched ceiling and the bootstrap interval.
- `reliability.py` — `single_seed_reliability`, `mean_reliability`: the ceiling for a mean over k seeds, from halves of k1 and k2 seeds.
- `performance_bootstrap.py` — `bootstrap_gap`: a genome bootstrap of the cross-fit R² and gap on out-of-fold errors.
- `performance_table.py` — `comparison` (one row per pool and target: R², ceilings, intervals, diagnostics) and `spread_table`.
- `analysis.py` — Level 1 analysis, no I/O: `level1_table` (spectrum, noise floor, status, top knobs and features), `check_stored_g1`, `feature_loadings` and its plot, and `ladder_order_step` (the order and each knob's loading).
- `fidelity_verdict.py` — the fidelity verdict, no I/O beyond reading a ladder run: `fidelity_frame` (DumbBot's records in `reduction.report_fidelity`'s layout, refusing a step with missing genomes), `fidelity_verdict` (one row per step: held knob, median, descriptive interval, `passes`, `reduced`; checked against the stage's logged verdict). The figure is `reduction.report_fidelity.plot_fidelity_ladder`.
- `footprint_analysis.py` — the footprint in natural units (one population SD of each knob), no I/O: `natural_level1`, `rank_table` (eigenvalues against the noise floor), `footprint_table` (feature energy per direction), `span_table` (principal angles to a pool's own components) and `plot_footprint`.
- `controls_stage.py` — `run_dip_controls`: plays each control in the focal seat on pool A's games against six default DumbBots, writes `controls.npz` and `eval_controls.jsonl`.
- `controls_analysis.py` — where a control sits among the real agents, no I/O: `behaviour_means`, `pairwise_distances`, `placement_table` (nearest and median distance to the real agents as a share of the pairwise distances) and `plot_controls`.
- `style_substance.py` — per knob, no I/O: `style_substance_table` (Level 1's behaviour move via `knob_effects`, and a global performance move from the pool's regression of genome-mean final centres on θ, each with its SE) and `plot_style_substance`.
