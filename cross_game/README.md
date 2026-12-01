# cross_game/

The cross-game test: do hCAB genomes with similar principles in the JHG perform alike in Diplomacy
through the translator hub arm? Hypothesis: they do, once a map links the games; it fails if the
Mantel correlation is no higher than under link-scrambled maps. Everything here is specific to this
test.

- `__init__.py` — empty; makes `cross_game` a package.
- `config.py` — the frozen `CrossGameConfig` and its smoke values; an unknown `help_reading` or `performance` raises at construction.
- `stage.py` — `run_cross_game`: a stub that logs and returns an empty table.
- `distance.py` — `principle_distance` (scaled Euclidean over shared features) and `performance_distance` (gap in mean score), both genome by genome.
- `tests/` — hand-worked tests of the distance matrices.
- `mantel.py` — `mantel_r`, `scrambled_null` (genome labels permuted on one matrix), `genome_bootstrap_ci` (object bootstrap: genomes redrawn with replacement, pairs between copies of one genome left out), `difference_ci` (the null mean is about 0, so it is in practice the CI of r) and `verdict` (r > 0, above the null's 95th percentile, difference CI above 0).
- `tests/test_mantel.py` — the Mantel r worked by hand, the null, the bootstrap and the verdict rule.
- `vocabulary.py` — `SHARED_FEATURES` (retaliation, take_hurt) and `project_footprint`, which reads each game's footprint onto them.
- `tests/test_vocabulary.py` — the pairing of columns per game, worked by hand.

- `pilot.py` — `pilot_plan`: the pilot's (genome, game, seed, seat) cells, seat-fastest, refusing a genome that is not 33 integer fields; no I/O.
- `genomes.py` — `gene_strings` and `read_population`: the stage 1 fresh population rebuilt as gene strings (the medoid's genes with the 16 moved ones set).
- `dip_play.py` — `play_cell`: one Diplomacy game, the focal hCAB genome in one seat and six recorded-pool opponents, through the translator hub arm (`arena`'s `diplomacy` game, `split`, 2 phases a round); a game that raises is marked failed, never dropped.
- `intent_gap.py`, `intent_gap_stage.py`, `intent_gap_plots.py` — exploratory: the primary run's split-half ceiling, the per-genome intent-slot shares from a recorded replay, and the secondary Mantel row under the intent scramble.
- `gate.py` — `split_half_ceiling`: the split-half ceiling of centre share over seed halves, with stage 2's `reliability` functions, and whether it meets the 0.10 floor.
- `pilot_stage.py` — `run_pilot`: plays the pilot, writes `pilot.csv`, logs the cost and the gate to `eval_pilot.jsonl`.
- `tests/test_pilot_plan.py` — the pilot's cell list: one row per game, every genome on the same games.
- `always_defect.py` — `AlwaysDefectAgent` and `play_always_defect`: the control that steals a full slot from every other seat each round, seated as stage 1 seats hCAB so its decision rows read as the same behaviour features.
- `tests/test_always_defect.py` — the hand-worked row, its L1 budget, and the played rows' take share.
- `build_sample.py` — `jhg_footprints`, `build_sample`, `run_build_sample`: draws the fixed 200 hCAB genomes from the fresh population with `config.seed` and writes them, with their `retaliation` and `take_hurt` JHG footprints, to the derived dataset `cross-game-hcab-sample` (`population_row`, `gene_str`, `retaliation`, `take_hurt`); each feature is the genome's mean over the rounds the population run stored.
- `watch.py` — `Watch` and `collect`: play jobs serially or on a pool, in job order, logging progress, games still running past `game_timeout_s`, and the ten slowest; it never drops or stops a game.
- `performance_stage.py` — `run_primary`: reads the derived sample (refusing a hash other than `config.sample_hash`), plays every genome the same 63 games from seed 50,000, writes `games.csv` (one row per game, failures marked), `genome_means.csv` and `sample_manifest.json`.
- `tests/test_performance_run.py` — the hash refusal, the genome means worked by hand, and a slow game logged but kept.
- `control_agents.py` — `make_control` and `play_jhg_random`: the two JHG controls (`jhg-random`, always-defect) as seat-fillers, in the JHG and in Diplomacy.
- `controls_stage.py` — `run_controls`: each control's JHG footprint on the shared features (`control_footprints.csv`) and its Diplomacy games through the translator (`games.csv`, `control_means.csv`), 63 games each from seed 60,000.
- `tests/test_controls_run.py` — the controls' shared games, the focal seat, and the control means.
- `analysis.py` — the registered test: `join_inputs` (counts every drop), `primary_table` (observed and link-scrambled r), `primary_verdict` (one row: r, null mean and 95th percentile, CIs, drops, verdict), `pair_frame` and `binned_pairs` (the scatter and its genome-bootstrap bands).
- `analysis_stage.py` — `run_primary_analysis`: reads the sample and the primary run's `genome_means.csv`, writes `primary_table.csv`, `primary_verdict.csv`, `primary_pairs.csv` and `primary_bins.csv` to the run; a smoke run uses synthetic inputs and never reads the real data.
- `analysis_plots.py` — `load_primary`, `plot_null` and `plot_pairs`: the two figures over those tables.
- `tests/test_analysis.py` — the join's drop counts, the pair and bin means, and the verdict row, worked by hand.
- `control_placement.py` — `real_pairwise_nearest`, `nearest_real_distance`, `placement_table`, `placement_verdict`, `tidy_distances`, `native_footprints`: each control's principle distance to its nearest real genome against the real genomes' own nearest-neighbour distances.
- `control_placement_stage.py` — `run_placement`: reads the sample, the JHG controls' footprints, stage 2's native control run and the primary run's genome means; writes `placement_table.csv`, `placement_distances.csv`, `placement_footprints.csv` and `placement_performance.csv`.
- `control_game_footprints.py` — `jhg_game_footprints` (replays the JHG controls' 63 games each) and `native_game_frames`: each control's footprint game by game with its seed, for the seed-bootstrap intervals.
- `control_placement_plots.py` — `load_placement` and `plot_placement`: the figure over those tables.
- `tests/test_control_placement.py` — the nearest distances, the verdict rule and the native footprint, worked by hand.

Run: `uv run python projects/middle-school-is-enough/principle-reduction/run.py --stage cross-game --smoke`
Pilot: `uv run python projects/middle-school-is-enough/principle-reduction/run.py --stage cross-game-pilot --smoke` (the real pilot, 10 genomes x 63 games, is an ORC job: `--workers <cores>`)
Primary: `uv run python projects/middle-school-is-enough/principle-reduction/run.py --stage cross-game-performance --workers 32 --game_timeout_s 60` (200 genomes x 63 games, an ORC job; `--smoke` plays 4 genomes x 14 games, 2 rounds). Opponents are the same six recorded hCABs per game for every genome; the DumbBot cycle fix in `arena` does not apply, as no DumbBot plays.
Controls: `uv run python projects/middle-school-is-enough/principle-reduction/run.py --stage cross-game-controls --workers 8 --game_timeout_s 60` (under 5 minutes locally; `--smoke` about 40 s). The native controls (always-hurt, random) are stage 2's run `20261126T174010Z-32ea0b80`, not replayed.
Registered test: `uv run python projects/middle-school-is-enough/principle-reduction/run.py --stage cross-game-primary` (seconds, local; reads `config.performance_run`; seeds `seed` for the link scramble, `seed + 1` for the bootstrap, `seed + 2` for the scatter bands)
Placement: `uv run python projects/middle-school-is-enough/principle-reduction/run.py --stage cross-game-placement` (seconds, local; reads `config.controls_run` and `config.native_controls_run`)
Recorded replay (ORC, 12,600 games): `... --stage cross-game-replay-recorded --workers 32 --game_timeout_s 60`; the scramble: `... --stage cross-game-intent-scramble --workers 32 --game_timeout_s 60` (`--scramble_degradation targeting-fixed` for one permutation per game). The recorder (`--record true`, on in both) writes `intent_records.npz`. Analyses: `--stage cross-game-intent-gap --recorded_run <id>` and `--stage cross-game-scramble-secondary --scramble_run <id>`.
Sample: `uv run python projects/middle-school-is-enough/principle-reduction/run.py --stage cross-game-sample` (seconds, local; the Diplomacy run plays exactly this table's genomes)
