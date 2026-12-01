# Agent Principle Reduction

Do game-playing agents that reduce to similar *principles* perform alike across games? This repository
holds the code, figures and notebooks for one research experiment. It reduces two agents to their
behavioural principles, hCAB in the Junior High Game (JHG) and DumbBot in Diplomacy, and then tests
whether those principles predict performance across the two games.

## Overview

**Hypothesis.** Agents that reduce to similar principles perform alike across games once a map links
the games. It is killed if a scrambled map predicts as well, or if control agents look as similar to
real agents as real agents do to each other.

**Key idea.** Principles live in *behaviour space*, not parameter space. An agent's knobs reflect its
designer's choices. What can be compared across agents and games is what the knobs move: giving, taking,
keeping, and whom the agent targets.

**Method: MBAM-style reduction on the real agent**, one agent and game at a time:

1. **Sensitivity.** Measure the Fisher information of per-round behaviour with respect to the knobs by
   finite differences, with common random numbers (`reduction/sensitivity.py`).
2. **Reduction.** Fix the sloppiest knobs one at a time. A step passes if the median agent keeps ≥ 90% of
   its behaviour coordinates within 2 paired SE (`reduction/fidelity.py`).
3. **Behaviour → performance.** On fresh games, use cross-validation to test whether behaviour predicts
   the outcome better than the knobs do (`reduction/report_performance.py`).
4. **Footprint.** The behaviour directions the knobs can reach, with the rank set by a noise floor
   (`reduction/footprint.py`).
5. **Cross-game test.** A Mantel test of JHG principle distance against Diplomacy performance distance,
   compared with 1,000 scrambled pairings (`cross_game/mantel.py`).

**Results at a glance** (details, n and caveats are under [Findings](#findings)):

- **hCAB in the JHG:** reduces from 16 to 9 free parameters. Behaviour predicts final popularity with
  ridge R² 0.965, against 0.750 from the genes, and giving carries it.
- **DumbBot in Diplomacy (exploratory):** reduces from 11 to 2 knobs. Final centres are mostly luck
  (reliability ceiling about 0.16), and behaviour adds nothing over the knobs.
- **Cross-game (registered):** across 200 hCAB genomes, JHG principle similarity predicts Diplomacy
  performance similarity, with Mantel r = 0.122 (95% CI 0.041–0.218) against a scrambled 95th percentile
  of 0.044. The effect is small and conditional on the JHG → Diplomacy translator.

## About this snapshot

This is a snapshot of one experiment from a private research monorepo, published so the code can be
read. It does not run on its own:

- It imports two packages from that monorepo that are not included here: `core`, the plumbing (run
  tracking, paths, seeding, metrics), and `arena`, the game layer (genomes, the Diplomacy board reading,
  the JHG → Diplomacy translator, DumbBot).
- The JHG engine (`jhg2`) is private.
- Diplomacy is adjudicated by the `diplomacy` package (1.1.2).
- Run outputs live outside the repository. `figures/` holds the curated figures and `notebooks/` the
  executed analyses.

All real runs were done on BYU's ORC cluster (SLURM).

**Run** (from the monorepo root): `uv run python projects/middle-school-is-enough/principle-reduction/run.py --stage <stage>`.
Most stages take `--smoke`, an end-to-end check that takes under a minute. Every stage is listed, with
its arguments, in the docstring at the top of `run.py`.

## The framework: reducing any agent in any game

1. **Name each parameter by the decision it controls,** `<module>_<what>`.
2. **Classify every parameter** as continuous, stepped, banded, switch or inert. Only continuous,
   stepped and in-band parameters enter MBAM. Switches are held and reported as flip effects. A
   parameter whose motive is off is dormant.
3. **The data space is the action space per round,** seat-free, as shares of the budget, always
   defined (no conditional ratios). Add one outcome block (relative standing).
4. **Opponents are fixed for a whole reduction;** for an agent family, its own recorded members.
5. **Every coordinate is a mean over episodes with common random numbers; σ = its SE.** Coordinates
   with SE = 0 are dropped and listed.
6. **Level 1 on the real agent** (measured J, Fisher, flips) comes before any emulator.
7. **The emulator must pass G3** before its files go to Relevon (G2 failed and Adam accepted it after the run, 2026-11-19).
8. **Relevon files are generated:** a self-contained JAX `model.py` plus the data files under the
   template names. Adam uploads them.
9. **Every reduced model is validated** against the real agent.
10. **A new agent or game adds one `<agent>_<game>/` folder** (`config`, `genes`, `decisions`,
    `simulate`) and reuses `reduction/`.

## Folder

| Path | What it is |
| --- | --- |
| `README.md` | This file: the framework and the folder map |
| `run.py` | Entry point: `--stage level1`, `emulator`, `relevon-files` (`--emulator_run <run>`), `sweep`, `fidelity` or `performance` (`--level1_run <run>`) |
| `revelon_files_templates/` | Adam's Relevon templates, read and never edited |
| `reduction/` | Agent- and game-agnostic code: transform, stats, sensitivity, flips, emulator, Relevon files, report |
| `dumbbot_diplomacy/` | DumbBot-in-Diplomacy specifics: config (`run.py --stage dip-level1`, `--stage dip-fidelity`), knobs and their transform |
| `hcab_jhg/` | hCAB-in-the-JHG specifics: config, genes, medoid, decisions, simulate, level1, level1_stage |
| `tests/` | `test_reduction_<module>.py` and `test_hcab_jhg_<module>.py` |
| `notebooks/` | Figures and tables; each imports only its report module and defines nothing: `hcab-jhg-principles` (`reduction.report`), `hcab-jhg-fidelity` (`reduction.report_fidelity`), `hcab-jhg-performance` (`reduction.report_performance`), `hcab-jhg-footprint` (`reduction.report_footprint`, with `report` and `report_performance`), `hcab-jhg-principles-population` (`reduction.report_principles`, with `report_footprint` and `report_performance`), `dumbbot-diplomacy-level1` (`dumbbot_diplomacy.analysis`, with `reduction.report`), `dumbbot-diplomacy-fidelity` (`dumbbot_diplomacy.fidelity_verdict`, with `reduction.report_fidelity`), `dumbbot-diplomacy-performance` (`dumbbot_diplomacy.performance_table`, `performance_plot`), `dumbbot-diplomacy-footprint` (`dumbbot_diplomacy.footprint_analysis`, `style_substance`, `controls_analysis`) |
| `figures/` | Small curated figures |

## Findings

**Stage 3 registered test: supported, conditional on the translator (clean run).** JHG take and retaliation similarity predicts translated-Diplomacy performance similarity; the hypothesis is not settled until the intent-slot scramble is run. Across 200 hCAB genomes (19,900 pairs; each genome the mean of 63 Diplomacy games through the translator, 12,600 games, 0 failed), the Mantel r between JHG principle distance (retaliation and take-hurt, each scaled by its sample SD over the 200 genomes) and the gap in genome-mean Diplomacy centre share is **r = 0.122**, 95% genome-bootstrap CI 0.041 to 0.218 (2,000 draws, 0 dropped). The 1,000 link-scrambled nulls have mean -0.0003 and 95th percentile 0.044, and the CI of (r minus the null mean) is 0.041 to 0.218, above 0: the registered rule returns **supported**. Detection is clear (r is about 4.9 null SDs, and no draw of 1,000 reaches it, the smallest p a 1,000-draw null gives); the effect is small (r² about 1.5%), and visible mainly at large principle distances: 7 of 10 equal-count bins are flat at 0.009 to 0.011 centre-share gap, and the rise to 0.013, 0.012 and 0.014 is in the top 3. Why it is conditional: the link scramble only breaks genome identity, so any genome-level pathway passes it. Genome-level Diplomacy centre share correlates with JHG take_hurt (r 0.53) and retaliation (r 0.46), and the translator turns JHG take into hurt slots, so the Mantel r largely measures taking more in the JHG, attacking more in Diplomacy, gaining centres. Run `20261130T193611Z-1be9e28c` (analysis, clean, sha `e90284b`; byte-identical tables to the two earlier dirty runs `20261130T191040Z-c296047d` and `20261130T192030Z-1be9e28c`, now superseded) on primary run `20261130T185046Z-1b2379e6` (clean, sha `c38ce3f`), sample hash `25ca7cfc0a006586`; figures `figures/cross-game-null.png`, `figures/cross-game-pairs.png`; notebook `notebooks/cross-game-primary.ipynb`. Caveats: one agent family (hCAB); Diplomacy is played through the translator; the intent-slot scramble is not yet run (it needs 12,600 new Diplomacy games with shuffled intent slots, an ORC job), and a scramble that permutes targets but keeps the total hurt weight leaves the take-to-attacks-to-centres path intact, so it may not separate the link either (Adam decides); the shared vocabulary is only 2 features (keep dropped before any data); JHG features are means over rounds 2 to 19; the pilot's seed block 50,000 was reused. One registered test; control placement (PR 11) is separate.

**Stage 3 kill condition 2, control placement: survives (registered kill condition; reproduced on the committed tree `12e2571`).** Judged by principle distance (retaliation and take-hurt, each divided by the 200 hCAB genomes' SD), as stage 2 placed its controls: each control's distance to its nearest real genome, against the real genomes' distances to their nearest other real genome (n = 200; 25th percentile 0.0034, median 0.028, 75th percentile 0.110, maximum 0.624). That distribution is zero-inflated (48 genomes have a nearest neighbour at exactly 0; duplicate genomes, and retaliation is 0 for 85), so two further references are given: real pairs (median 1.26, 95th percentile 3.9, maximum 7.0) and distance to the real centroid (median 1.1, maximum 5.9). The plan's rule (killed if a control overlaps the central 50%) is read as: killed if a control is at or below the nearest-neighbour 75th percentile. **The verdict rests on the two JHG controls, which are on the genomes' footing:** always-defect 51.0 (95% interval over its 9 seeds 50.8 to 51.1) and jhg-random 14.6 (14.0 to 15.2), at least 14 SD out and beyond the real pairwise maximum of 7.0 and the centroid maximum of 5.9, so the kill does not fire. The two Diplomacy controls are a descriptive sensitivity: always_hurt 77.4 (70.6 to 86.2) is far outside; random 5.2 (3.8 to 6.9) is an outlier of the real cloud (beyond the pairwise 95th percentile, 3.9) but inside its maximum extent (7.0), and 10.8 from the centroid against a real maximum of 5.9. The verdict is unchanged with or without them. Each control is one point (a 63-game mean; intervals resample the 9 seeds, 7 seats each, so they rest on 9 clusters). Caveats: the Diplomacy controls come from stage 2's run `20261126T174010Z-32ea0b80`, whose opponents were default DumbBots, not hCABs, so their performance is not comparable and they are judged by distance only; their hurt share and retaliation are different quantities from the JHG's take and retaliation, scaled by the JHG genomes' SDs, so their distances are indicative, not calibrated (the round window barely matters: random's retaliation is 0.042 to 0.049 and hurt share 0.131 to 0.147 across rounds 1 to 13, 0 to 14 and 2 to 13). Secondary, descriptive: through the translator both JHG controls out-perform every hCAB genome in Diplomacy: always-defect 0.235 (SE 0.019 over games; 0.017 over the 9 seeds) and jhg-random 0.181 (SE 0.008; 0.006 over seeds), against hCAB genome means 0.118 to 0.155 (mean 0.133; 200 genomes x 63 games; 0 failed); games within a seed are clustered, so the true SE is larger than the per-game one. This bears on the translator caveat above: a possible route (not tested here) is that the translator turns taking more into attacking more, which wins centres, so the controls' lead may be the same pathway and does not show the principles are irrelevant. Run `20261130T205622Z-3d9a69c3` (clean; byte-identical to the superseded dirty runs `20261130T193958Z-efa0b8e0` and `20261130T194841Z-b0b49f43`) on controls run `20261130T193623Z-c96b3dcb`, primary run `20261130T185046Z-1b2379e6`, sample hash `25ca7cfc0a006586`; figure `figures/cross-game-controls.png`; notebook `notebooks/cross-game-controls.ipynb`.

**Stage 3 pilot (instrument check, not a finding about the hypothesis).** hCAB through the translator in Diplomacy (`split`, 15 rounds), run `20261124T182621Z-11c565e0`'s genomes, ORC run `20261130T183137Z-862faa24` (clean, sha `2006e75`): 10 genomes x 63 games, 0 failed; split-half r of genome-mean final centre share 0.963, matched ceiling 0.963 (floor 0.10; stage 2's DumbBot ceiling was about 0.16), reliability of the full mean 0.981; n = 10 genomes, so the reliability is rough. Cost 3.35 s a game mean, 1.00 s median, 11.78 s p95 (the primary run is about 11.7 CPU-hours).

The stage 2 summary and the stage 1 vs stage 2 contrast first, then the stage 2 entries newest first, then the stage 1 summary and
its entries, one line each, with a number in it.

**Stage 2 summary (DumbBot in Diplomacy), exploratory throughout, no prediction registered; the ladder, pool and footprint numbers
reproduced on the committed tree `205aa24`, Level 1 (G1) still provisional until its notebook is re-run.** Level 1 `20261124T221953Z-e9830c09` (G1 failed and was waived), ladder `20261125T025513Z-21bc1884`, pool A `20261125T174546Z-ed7190bb`,
pool B `20261125T171807Z-ce1b2145`, controls `20261126T174010Z-32ea0b80`; the details and their caveats are in the entries below. Level 1 and
the ladder predate the DumbBot livelock fix in `arena` (`bd7dd05`) while the pools and the controls ran on the fixed code, so about 1% of
the games would play differently; the span and style-versus-substance comparisons mix the two. Stage 2 used the `split` help rule; the
broader `split_spread` rule exists and is opt-in, and was not used.
- **The reduced model keeps 2 of 11 knobs free: the fall attack and fall defense weights**, by the registered stop rule (median genome
  keeps 0.977 of Level 1's 44 coordinates within 2 paired SE at step 8, fails at step 9 with 0.841; n = 200 genomes x 63 games). Resolution is
  1/44, so steps 5 to 8 are indistinguishable. G1 was waived, so the ladder order rests on a top direction that does not reproduce to 0.9.
- **Behaviour does not beat the knobs in predicting final centres.** Cross-fit on disjoint seeds, ridge R², behaviour minus knobs: pool A
  +0.006 [-0.016, +0.028], undecided; pool B -0.029 [-0.053, -0.003], the knobs modestly ahead (n = 1,000 genomes x 63 games per pool). The
  design favours the knobs (errors-in-variables attenuation), so the gap leans towards them. Final centres are mostly luck: the matched
  ceiling is about 0.16 to 0.17 and the models reach it or about 85% to 90% of it.
- **The footprint has rank 4** (eigenvalues 3,924 / 594 / 227 / 66 against floors 1,115 / 444 / 169 / 55; the fourth only just clears). The
  directions are mostly retaliation (1 and 3), keep (2) and hurt (4); direction 1 carries 81.6% of the Fisher trace and is the fall attack
  against fall defense weights with `play_alternative`. The leading direction is shared with both pools (cosine 0.96 in A, 0.95 in B); the
  later ones only partly (0.46 / 0.15 in A, 0.59 / 0.11 in B).
- **Style versus substance, on a common base:** per population SD of a knob and per coordinate, behaviour moves 3 to 14 times further than
  performance, though every performance slope but one (alternative diff modifier) is clearly nonzero. The behaviour scope is local (Level 1)
  and the performance scope a global slope over the design, so the scopes differ.
- **Controls fall far outside the real agents:** random's nearest real agent is 275 (9.7 times the largest real nearest-neighbour distance)
  and always-hurt's is 112 (4.0 times). Pairwise distances between real agents mostly measure noise (two 63-game means of one agent
  differ by about 36).
- **DumbBot never helps under `split`:** `help_share`, `reciprocity` and `concentration` are 0 in every game, so behaviour here is hurt, keep
  and retaliation only, and 9 of the 18 behaviour columns are dropped as constant.

**Stage 1 vs stage 2 contrast (exploratory; the games and agents differ, so this sets two findings side by side and tests nothing).** In
the JHG, hCAB's behaviour carries performance on fresh data (behaviour ridge R² 0.965 against genes 0.750, a ridge gap; boosted 0.973
against 0.947) and giving is the side that carries it (best give-side 0.905 against best take-side 0.559). In Diplomacy, DumbBot's
final centres are mostly luck (matched ceiling about 0.16 to 0.17), behaviour adds nothing over the knobs (gap +0.006, undecided, in
pool A; -0.029 in pool B, the knobs ahead), and there is no give side under `split`, so nothing like stage 1's giving direction exists to
carry performance.

**Stage 2 (DumbBot in Diplomacy), behaviour to performance on the fresh pools, exploratory; reproduced on the committed tree `205aa24`** (pool A `20261125T174546Z-ed7190bb`; pool B `20261125T171807Z-ce1b2145`; both
`dirty: False`, sha `bd7dd05`, the fixed DumbBot). Pool A `20261124T230745Z-3eaafd64` ran on the code before the cycle fix and is
superseded (kept, not used). Notebook `notebooks/dumbbot-diplomacy-performance.ipynb`, figure `figures/dumbbot-diplomacy-performance.png`.
- **Pool A: undecided. Pool B: the knobs are modestly ahead.** Behaviour is read from one half of a genome's seeds and the outcome from the
  other (disjoint seeds, 5 and 4 seeds of 7 seats each, so 35 and 28 games; both directions averaged). Ridge R² of final centres,
  behaviour vs knobs (fold seed 0): pool A 0.142 vs 0.136, gap +0.006, 95% genome bootstrap [-0.016, +0.028]; pool B 0.169 vs 0.198, gap
  -0.029, [-0.053, -0.003]. Centre share: A +0.007 [-0.015, +0.029], B -0.028 [-0.052, -0.002]. n = 1,000 genomes x 63 games per pool.
  No prediction was registered. The bootstrap resamples genomes on out-of-fold errors, conditional on the seed split; it leaves out the
  fit's own variability. The fold-shuffle SD over fold seeds 0 to 4 (0.004 for the gap) is not sampling uncertainty.
- **The design favours the knobs.** The knobs enter with no game noise, while behaviour is a 28 to 35-game mean that carries it; that
  errors-in-variables attenuation biases the gap towards the knobs. Pool B's negative gap is consistent with it.
- **Final centres are mostly luck, and the models reach their ceiling.** An R² on an outcome half is capped by that half's reliability
  (matched ceiling, from the split-half correlation 0.159 in A and 0.168 in B, adjusted for halves of 5 and 4 seeds): pool A 0.145 (scored on
  the 4-seed half) and 0.175 (5-seed half), mean 0.160; pool B 0.153 and 0.184, mean 0.169. Pool A's models reach about 85% to 90% of it;
  pool B's knobs reach it (0.198, within the error of a ceiling estimated from one split). The 63-game mean's reliability, 0.276 (A) and
  0.289 (B), is a secondary number that does not match any scored outcome. Between-genome SD is 0.23 and 0.24 centres against about 1.9
  within a genome. Scoring behaviour and outcome on the same games gave a gap of +0.096 in pool A, above the ceiling, so shared luck.
- **DumbBot never helps under `split`:** `help_share`, `reciprocity` and `concentration` are 0 in every game, so 9 of the 18 behaviour
  columns are dropped as constant, and behaviour here is hurt, keep and retaliation only.
- **Padding:** 390 genomes (pool A, 2,062 rounds) and 210 (pool B, 1,221 rounds) have a zero-filled round, 0.22% and 0.13% of rounds.

**Stage 2 (DumbBot in Diplomacy), footprint, span, style versus substance and control placement, exploratory; reproduced on the committed tree `205aa24`
(the Level 1 run it reads is still provisional)** (Level 1 `20261124T221953Z-e9830c09`, G1 waived; pool A `20261125T174546Z-ed7190bb`, pool B
`20261125T171807Z-ce1b2145`; controls `20261126T174010Z-32ea0b80`, clean tree). Level 1 and the ladder predate the DumbBot cycle fix
(about 1% of their games would play differently) while the pools and controls ran on the fixed code, so the span and style-versus-substance
compare pre-fix Level 1 with post-fix pools. Notebook `notebooks/dumbbot-diplomacy-footprint.ipynb`, figures `dumbbot-diplomacy-footprint`,
`-style-substance`, `-controls`.
- **Footprint rank 4** in natural units (one population SD of each knob, 200 genomes), from the noise floor: eigenvalues 3,924 / 594 / 227 / 66
  against floors 1,115 / 444 / 169 / 55 (the fourth only just clears; the fifth, 0.11 against 0.23, does not). Directions carry 81.6%, 12.3%, 4.7%,
  1.4% of the Fisher trace; mostly retaliation (1: 0.58, 3: 0.56), keep (2: 0.48) and hurt (4: 0.32). Level 1 n = 896 games per point.
- **Span:** cosines of the footprint's four directions against each pool's own top four behaviour components: pool A 0.96 / 0.73 / 0.46 / 0.15,
  pool B 0.95 / 0.85 / 0.59 / 0.11. The footprint holds 81.6% (A) and 82.7% (B) of the pool's behaviour variance (first direction alone 55% and
  58%); the pools' own four components hold 95.4% and 95.7%. The leading direction carries over; later ones only partly.
- **Style versus substance**, both axes per population SD of the knob in units of the pool's SE of a 63-game genome mean (the pool's SE is about 3.8
  times Level 1's). Behaviour is Level 1's local Jacobian over 44 coordinates, reported as an RMS per coordinate (the like-for-like partner of one
  performance coordinate; the norm is 6.6 times larger) and compared with its own noise. Performance is a global slope over the design (about +/-0.5
  log units; 1,000 pool A genomes), so the scopes differ. RMS behaviour move against performance move (and centres): play_alternative 2.28 vs
  +0.27 (+0.066 centres, SE 0.006); fall attack 0.89 vs +0.19 (+0.047); fall defense 0.89 vs -0.21 (-0.053); spring attack 0.59 vs +0.18 (+0.043);
  spring defense 0.60 vs -0.13 (-0.031); alternative diff modifier 0.40 vs -0.03 (-0.007, not distinguishable from 0). Slope over its SE is 5.0 to
  10.5 for the five knobs that move performance; their SEs are 0.026 (0.006 centres). Five knobs have no behaviour effect and no slope
  distinguishable from 0. Genome-mean SD of final centres is 0.226 and a 63-game genome mean's SE is 0.247 centres. Behaviour moves 3 to 14 times
  further than performance per coordinate, though every performance slope but one is clearly nonzero. Against its own noise (norm over noise
  norm), the behaviour move is 3.0x for fall attack and fall defense, 1.6x for spring attack and defense, 1.5x for play_alternative and only 1.3x for
  alternative diff modifier; play_alternative also has the widest knob band (SD 0.80 against 0.29 for the weights).
- **Controls** (63 games each on pool A's games; Euclidean distance on 63-game means over Level 1's 44 kept coordinates over SE). References: the
  real agents' nearest-other-agent distance is 7.7 to 28.3 (median 16.2), the pairwise median 48 (95th percentile 204), and two 63-game means of one
  agent differ by about 36 from game noise alone, so pairwise distances mostly measure noise. Random's nearest real agent is 275 (9.7 times the largest
  real nearest-neighbour distance) and always-hurt's is 112 (4.0 times); neither sits among the real agents. Median distance to the real agents: random 313
  (above every pairwise distance), always-hurt 159 (0.85 of pairs at or below). Zero-filled rounds are small (random 56, always-hurt 15 of 945) and
  push all distances the same way; no cycle breaks.

**Stage 2 (DumbBot in Diplomacy), fidelity ladder, exploratory; reproduced on the committed tree `205aa24`
(the run is clean: `dirty: False`, sha `57c1801`, run `20261125T025513Z-21bc1884`).**
- **The reduced model keeps 2 of 11 knobs free (the fall attack and fall defense weights), by the registered stop rule.** The
  median genome keeps at least 0.90 of Level 1's coordinates within 2 paired SE through step 8 (median 0.977, descriptive 95% bootstrap
  0.955 to 0.977; 50 of 200 genomes below 0.90), and fails at step 9 (one knob free: median 0.841, 0.784 to 0.886; 122 of 200 below).
  n = 200 genomes x 63 games per genome and step; 44 coordinates, so fractions move in steps of 1/44 = 0.023 (0.90 needs 40 of 44;
  0.955 is 42, 0.977 is 43). The pass is robust against the step 9 collapse (37 of 44).
- **Steps 5 to 8 are indistinguishable.** Their medians (0.977, 0.955, 0.955, 0.977) differ by one coordinate, and the 44 coordinates are
  three correlated feature series, far fewer than 44 independent pieces of evidence. About 4.5% of coordinates (2 of 44) fall outside
  2 SE by chance, so 0.955 is essentially the noise floor.
- **Steps 0 to 4 keep fraction 1.000: no coordinate moved beyond 2 paired SE with 63 games.** That is not shown to be identical play:
  per-game vectors were not saved, and `identical` in the records compares only theta (all false here).
- **Caveats.** G1 was waived (the ladder order rests on a top direction that does not reproduce to 0.9), and under this board reading
  DumbBot never helps, so the coordinates are only three features and the verdict rests on them. Step 10 (all knobs held) has median 0.886
  (39 of 44, one coordinate under the line), so the default genome alone reproduces 0.886 of a sampled genome's coordinates.
  `notebooks/dumbbot-diplomacy-fidelity.ipynb`, figure `figures/dumbbot-diplomacy-fidelity-ladder.png` (n = 200 genomes, 63 games per
  genome, 44 coordinates, resolution 1/44).

**Stage 2 (DumbBot in Diplomacy), Level 1, exploratory and provisional until the run is cited from a committed tree
(the run is clean: `dirty: False`, sha `99c63b3`, run `20261124T221953Z-e9830c09`).**
- **Gate G1 failed and was waived by Adam (2026-11-24) to proceed.** Top-direction cosine 0.846 across the two seed blocks and
  0.875 across the two step sizes, both under 0.9 (n = 896 games per point, 44 of 90 coordinates kept). The ladder order
  (written into the config) rests on a top direction that does not reproduce to 0.9.
- **Three of eleven directions rise above the finite-difference noise floor** (ranks 1, 2 and 4; rank 3 is just below its floor,
  2,299 against 2,459): eigenvalues 18,303 (75.5% of the trace), 2,876 (11.9%), 2,299 (9.5%), 766 (3.2%). Ranks 5 to 11 are
  noise or zero to round-off. Direction 1 is the fall attack against fall defense weights (opposite signs) and `play_alternative`.
- **Only three behaviour features vary:** `help_share`, `reciprocity` and `concentration` are constant (SE 0) in all 15 rounds
  (45 coordinates), and `retaliation` in round 0, so DumbBot never helps under this board reading (a broader help rule is being built separately). Zero-filled rounds are 3 of 13,440 at the default
  and 39 and 143 of 295,680 per probe block (under 0.05%).

**Stage 1 summary (hCAB in the JHG; the code is uncommitted, so every entry below is provisional until the notebooks are
re-run on the committed tree).**
- **The reduced model has 9 parameters, by a narrow margin.** Under the registered stop rule (a step passes when the median
  fidelity over the 62 recorded genomes is at least 0.90) every step passed, so the ladder never stopped and the reduced
  model is the last step: 16 genes minus 7 fixed (`initialDefense`, `defenseUpdate`, `defendFriendMax=100`,
  `coalitionTarget=100`, `w_centrality`, `w_prosocial`, `w_familiarity`). Its median is 0.911, a pass by 0.011; a descriptive
  genome bootstrap gives 0.841-0.940, which includes 0.90, so the margin is not established. The median hides a tail: 29 of 62
  genomes (47%) are below 0.90 at 9 parameters.
- **P1-P3 were supported in the native pool, as registered, with caveats.** P1: behaviour ridge R² 0.965 against genes
  0.750 (gap 0.215), but the gap is ridge-only (boosted trees: 0.973 against 0.947, gap 0.026). P2: best give-side behaviour
  0.905 against best take-side 0.559 (gap 0.346). P3: dropping `defendFriendMultiplier` costs -0.00004 of R². These are
  within-game associations, not causes: the behaviours and final popularity come from the same games. The spreads over fold
  shuffles are descriptive and understate the uncertainty. The random-gene pool is descriptive only (behaviour ridge 0.872,
  below 0.90).
- **hCAB's footprint has rank 8 (exploratory), and only four directions are worth naming:** (1) giving, mostly how much
  (92.9% of the behaviour variance); (2) the give-versus-take trade-off (3.8%); (3) loyalty, giving and taking along
  the same partners (1.9%); (4) partner choice, how concentrated the giving is (0.6%). Direction 1 has no take-side loading.
  Directions 2-4 mix several features, so a single name overstates how clean they are.
- **Style versus substance (exploratory).** `defendFriendMultiplier` moves behaviour a lot and final popularity a little
  (107.5 SE and 1.55 SE per population SD) with no drop loss: a small popularity move, not "no performance".
- **Next, not done:** the outcome-space analysis (Question 7's resolution) is a separately planned exploratory step.

**Do hCAB's four named directions describe the whole population? (exploratory, provisional until the code is committed and
the notebook re-run).** No prediction registered. The footprint (Level 1 run `20261119T160532Z-4d691435`, rank 8, medoid only)
against the 1,537 fresh genomes of `20261124T182621Z-11c565e0` (native) and `20261124T182621Z-383d4c98` (random-gene,
descriptive); population behaviour weighted by the medoid SE on the same 131 rows and centred. F4 is the footprint's leading 4
directions, P4 the population's own top 4 PCs. `notebooks/hcab-jhg-principles-population.ipynb` shows it.
- **F4 covers almost all the variance but is not the population's own subspace.** Native: F1 holds 96.6% of population behaviour
  variance, F4 97.9%, F8 98.2%, P4 99.6% (the ceiling for 4 dimensions). Principal-angle cosines F4 against P4: 0.995, 0.897,
  0.753, 0.419. Random-gene: 96.9, 98.3, 98.5, 99.6%; cosines 0.997, 0.907, 0.765, 0.231. The medoid SE weighting puts 72.6% of
  the native population variance in 10 of the 131 coordinates, mostly early-round `give` (r02 19.8%, r03 15.1%, r04 11.6%, r01
  7.1%), which are also F1's largest loadings. So the 96.6% share and the 0.995 cosine show that direction 1 is the give
  direction in both and that give dominates the weighted variance; they do not show that it describes take, concentration or the
  late rounds, and the small F4 to P4 gap in variance comes mostly from that dominance. The cosines of directions 3 and 4 (0.753,
  0.419) are the more informative numbers: the footprint's directions 2-4 are only partly the population's, the fourth least.
- **Four scores carry less performance than the 21 summaries, linearly.** Native cross-validated R² of final popularity (seed-0
  folds), ridge / boosted: F4 scores 0.824 / 0.933; P4 scores (PCA inside each fold) 0.826 / 0.948; 21 summaries 0.965 / 0.973.
  Over five fold-shuffle seeds (0-4, descriptive) F4 minus P4 is -0.0018 (SD 0.0007, range -0.0027 to -0.0012) in ridge and
  -0.0184 (SD 0.0027) boosted: F4 is just below P4 and the sign is stable across shuffles, but the shuffles understate the
  uncertainty (one design, one episode list). The 21 summaries stay 0.9654 (SD 0.0002) ridge, so four directions drop about 0.14. Alone: F1 0.784 / 0.816, F2 0.453 / 0.481, F3 0.561
  / 0.619, F4 0.244 / 0.441. Direction 1 (giving) carries most of it; directions 2-4 add 0.04 ridge together.
- **Random-gene pool (descriptive):** F4 0.580 / 0.890, P4 0.540 / 0.923, 21 summaries 0.872 / 0.941; F1 0.477 / 0.752, F2 0.326,
  F3 0.201, F4 0.051 ridge. Here F4 minus P4 over five seeds is +0.041 (SD 0.0014) ridge and -0.028 (SD 0.0032) boosted, so the sign flips with the model here.
- **The target is not a predictor:** 0 of the 131 behaviour rows are `relative_popularity` (the code raises otherwise).
- **Caveats.** Behaviour and performance come from the same games; the footprint is one genome's; directions 2-4 hold only about
  6% of local variance; the verdict split is seed 0 and the five-seed spread is descriptive; the native pool is the `literature` pool (the figures' panel name).

**hCAB's footprint and style versus substance, in natural units (exploratory, provisional until the code is committed and
the notebook re-run).** No prediction registered. One natural unit is one SD (ddof = 1) of a knob across the 62 recorded
genomes; no MBAM gene has SD 0, so none is left out. Level 1 run `20261119T160532Z-4d691435` (medoid, 1,024 episodes,
`dirty: False`, pooled step-5 gene Jacobian) and the native-pool drop losses of `20261124T182621Z-11c565e0`.
`notebooks/hcab-jhg-footprint.ipynb` shows it.
- **The footprint has rank 8.** Of 16 pooled eigenvalues in natural units, 8 exceed their noise floor (directions 1-4, 6-8,
  12); 15 and 16 are numerically zero (4.7e-14 and -3.5e-15: the two threat genes have no effect at the medoid). The
  footprint is the leading 8 directions, not the above-floor set: direction 5 (eigenvalue 981, floor 1,061) is below its
  floor but inside it, and direction 12 (63.2 against 55.2) is above its floor but outside. Column 5 is hatched in the figure.
  The Fisher matrix behind the rank uses all 151 coordinates (as Level 1 does); the footprint itself uses the 131 behaviour
  coordinates. The rank on the 131 behaviour rows alone is also 8, with the same above-floor set (1-4, 6-8, 12).
- **hCAB's behavioural principles, by top features** (energy share of squared loading; share of behaviour variance):
  1. **Give, mostly how much (92.9%):** `give` 0.67, `give_to_last_partners` 0.19, `give_to_last_givers` 0.09; the three
     take-side features are 0.00-0.00-0.00. One direction holds almost all the variance and it is giving, not taking.
  2. **Give versus take trade-off (3.8%):** `give` 0.24, `take` 0.20, `give_to_last_partners` 0.19.
  3. **Loyalty with give and take (1.9%):** `give_to_last_partners` 0.26, `give` 0.21, `take` 0.19.
  4. **Partner choice (0.6%):** `give_concentration` 0.63, `give_to_last_partners` 0.10, `give_to_last_givers` 0.08.
  Directions 5-8 each hold 0.3% or less (5, below its floor, is noise-dominated; 8: `give` 0.52 on 0.1% of the variance).
  From direction 2 down, loadings are spread over several features, so naming them by one feature overstates how clean they
  are. Only directions 1-4 (99.2% of the variance) are worth naming.
- **Style versus substance, per population SD of the knob** (behaviour move and final-popularity move in SE units; the
  popularity move is signed in the table, absolute in the figure; bars are half the gap between the two seed blocks, not
  SEs). `defendFriendMultiplier` moves behaviour 107.5 SE (second only to `minKeep`) and final popularity 1.55 SE, about 8
  times its half-gap of 0.19 and fourth highest of the 14 drawn knobs, so its popularity move is real but small beside the
  other large movers (`minKeep` 20.7, `keep_fear_of_outgroup_attack` 5.0, `keep_caution_per_threat` 2.8). Its drop loss is
  -0.00004: the second-largest behaviour move, a small popularity move, no drop loss. "Far right and low" holds only against
  the other large movers, and `minKeep` is further right. `minKeep` (`keep_floor_share`) moves both, 532.8 behaviour and 20.7
  popularity, drop loss 0.248. `keep_fear_of_outgroup_attack` moves behaviour 69.0 and popularity 5.0 (half-gap 0.63) but its
  drop loss is 0.007, and `keep_caution_per_threat` 87.1, 2.8, 0.059. Of the genes that carry performance across variants,
  `limitingGive` (loss 0.115) moves popularity 1.2 at the medoid and `initialDefense` (loss 0.056) 0, so local effect at the
  medoid and global carrying disagree. `keep_threat_update_rate` and `keep_initial_threat_estimate` have no effect (numerically zero).
- **Limits.** Each number is a first-order slope at one genome (the medoid), scaled to one population SD that is 11-36 genes
  wide, against probe steps of 5. The behaviour norm is a sum of squares over 131 coordinates, so noise inflates it: the noise in a pooled
  behaviour move (half the block difference, same norm) is 5.6 to 33.7 across the knobs (shaded in the figure), so the moves of
  knobs 5-14 (7.1-33.3) are not clearly above it; only `minKeep`, `defendFriendMultiplier`, `keep_caution_per_threat` and
  `keep_fear_of_outgroup_attack` (69-533 against noise 18-23) clearly are. Popularity moves with half-gap as large as the value
  (`alpha`: 0.82, half-gap 1.87; `group_score_weight_group_power`, `give_flat_share_to_group`) are not distinguishable from zero.
  The drop loss is boosted, across the fresh design, in the native pool only.

**Behaviour carries performance on fresh data — registered P1-P3, all three supported in the native pool.** Fresh
design (seed 1, 1,537 distinct genomes x 64 games), final relative popularity, 5-fold cross-validated R².
Runs `20261124T182621Z-11c565e0` (`literature`, the native pool) and `20261124T182621Z-383d4c98` (`random-gene`), clean tree at `6b1bfae`, `dirty: False`. `notebooks/hcab-jhg-performance.ipynb` shows it.
- **P1 supported.** Ridge on the 21 behaviour summaries reaches R² 0.965 (threshold 0.90) and beats ridge on the 16 genes
  (0.750) by 0.215 (threshold 0.05). The stage 1b kill (P1 fails) does not apply. The gap is a ridge gap, as registered:
  boosted trees reach 0.973 from behaviour and 0.947 from genes, a gap of 0.026. So behaviour is *linearly* related to
  performance where the genes are not; behaviour is not a much better predictor in general.
- **P2 supported.** Best give-side behaviour `give_to_last_givers` 0.905 against best take-side `take_from_last_attackers`
  0.559: a gap of 0.346 (threshold 0.20). Next give-side: `give_concentration` 0.880, `give_to_last_partners` 0.821,
  `give` 0.821; take-side: `take` 0.402, `take_from_richer` 0.299.
- **P3 supported.** Dropping `defendFriendMultiplier` from the 16-gene boosted model changes R² by -0.00004
  (threshold: loss < 0.01). Largest drop losses: `minKeep` 0.248, `limitingGive` 0.115, `defensePropensity` 0.059,
  `initialDefense` 0.056, `fixedUsage` 0.036.
- **Random-gene pool (descriptive, no prediction).** Behaviour ridge 0.872, genes ridge 0.572, boosted 0.941 and 0.910;
  best give-side `give` 0.809 against best take-side `take_from_last_attackers` 0.441; `defendFriendMultiplier` loss
  0.0005; largest loss `minKeep` 0.262. Behaviour still beats genes by 0.30 in ridge, but ridge on behaviour is under
  0.90 here.
- **Spread over fold shuffles (descriptive; the verdicts stay at the registered seed 0).** Five shuffles (seeds 0-4;
  twenty would take about sixteen minutes locally), mean, SD, range, native pool: behaviour ridge 0.9654, SD 0.0002
  (0.9653-0.9657); P1 gap 0.2152, SD 0.0010 (0.2135-0.2162); P2 gap 0.3465, SD 0.0024 (0.3443-0.3501), with
  `give_to_last_givers` and `take_from_last_attackers` winning every time; P3 loss 0.0005, SD 0.0003 (-0.00004 to 0.0009).
  Random-gene: behaviour ridge 0.8734 (0.8725-0.8745), P1 gap 0.306, P2 gap 0.368 (`give` against
  `take_from_last_attackers` every time), P3 loss 0.0001 (-0.0010 to 0.0010). These spreads understate the uncertainty:
  the 1,537 genomes share one episode list and 512 are local to the medoid, and random folds ignore that clustering.
- **Association, not cause.** The behaviours and final popularity come from the same games, and the moves partly
  determine popularity mechanically; P1 and P2 show behaviour is associated with performance within one source of data.

**Fidelity ladder on the 62 recorded genomes — registered stop rule.** Run
`20261124T182621Z-a59b9494` (clean tree at `6b1bfae`, `dirty: False`; 1:04:02 on 128 cores).
Each genome played against its own reduced versions on paired episodes (16 seeds x 8 focal seats = 128 per
genome); fidelity is the share of the 151 kept coordinates within 2 paired SE; a step passes when the median
over the 62 genomes is at least 0.90. `notebooks/hcab-jhg-fidelity.ipynb` shows it.

- **Every step passed, so the ladder never stopped: the reduced model is the last step, 9 parameters** (all six
  steps held; seven genes fixed in all: `initialDefense`, `defenseUpdate`, `defendFriendMax=100`,
  `coalitionTarget=100`, `w_centrality`, `w_prosocial`, `w_familiarity`, so 16 - 7 = 9 left). The last step's
  median is 0.911, only just above the line. A descriptive genome bootstrap (10,000 resamples of the 62 genomes, seed 0) gives a 95% interval of 0.841-0.940 for it, which includes 0.90: the margin is not established. The registered verdict is the plain median and stays pass. Descriptive intervals at 12, 11, 10 params: 0.874-0.967, 0.864-0.964, 0.858-0.947.
- Median (IQR), genomes below 0.90, genomes identical to their own: 14 params 1.000 (1.000-1.000), 5, 5; 13 params
  1.000 (0.972-1.000), 11, 0; 12 params 0.924 (0.821-1.000), 28, 0; 11 params 0.934 (0.815-0.987), 28, 0; 10 params
  0.917 (0.808-0.974), 29, 0; 9 params 0.911 (0.758-0.960), 29, 0.
- The median hides the tail: at 9 parameters 29 of 62 genomes (47%) are below 0.90, and the lowest is about 0.24.
  The verdict is a population median, as registered, not a per-genome guarantee.
- Final relative popularity (descriptive): paired z beyond +-2 for 3, 3, 6, 8, 8, 8 of 62 genomes at 14 to 9
  parameters; the median z stays near 0 (-0.25 to 0.27 from 12 down).

**Level 1 on the medoid hCAB — exploratory, no prediction registered, provisional until committed.** Run
`20261119T160532Z-4d691435` (clean tree at `d14a8d0`, `dirty: False`). Directions and
the Jacobian are the pooled estimate (both seed blocks averaged) at `steps[0]` = 5 gene units, in theta
units at the center (the plan's rule); n = 1024 episodes (2 seed blocks x 64 seeds x 8 focal seats, so 512
per block). Numbers come from `level1.npz` and `eval_level1.jsonl`; `notebooks/hcab-jhg-principles.ipynb`
shows them.

- **Medoid:** recorded genome index 55. 151 of 160 coordinates kept; 9 dropped for SE = 0 (round 0 `give`,
  `take`, `give_to_last_givers`, `give_to_last_partners`, `take_from_last_attackers`, `take_from_richer`, and
  round 1 `take`, `take_from_last_attackers`, `take_from_richer`).
- **Dormant and held genes:** 6 dormant (pillage_max_share, pillage_earliest_round,
  pillage_min_gain_per_token, pillage_early_joint_raid_boost, revenge_tokens_per_harm, revenge_max_share);
  11 held: 3 inert (visual trait, homophily, join_coop), 7 switches (keep_before_attacking,
  pillage_on_and_rank, pillage_own_group_allowed, revenge_on_and_rank, defend_friend_on_and_rank,
  defend_friend_hits_good_guys, compare_group_power) and 1 banded (give_tolerance_for_unreturned_gifts).
  16 genes enter MBAM; no probe was dropped at either step.
- **Two MBAM genes have exactly zero sensitivity,** `keep_initial_threat_estimate` and
  `keep_threat_update_rate`: in `jhg/gene_agent.py` (lines 1205-1222) initialDefense and defenseUpdate act
  only through underAttack x `defensePropensity`/50, and defensePropensity (`keep_caution_per_threat`) is 0 at the
  medoid. This is a continuous-gate dormancy the switch-based rule does not catch; MBAM would see two
  unidentifiable parameters. The Fisher matrix has rank 14.
- **G1 passes as defined, and that is weaker than it sounds.** cos_blocks 0.986, cos_steps 0.998, `g1_pass` True.
  G1 tests direction 1 only, and it is not robust to how theta is scaled at edge genes (next item).
- **The top direction depends on the parameterisation at edge genes.** Four MBAM genes sit at 0 or 100 at
  the medoid (`group_target_share_of_popularity` 100; `keep_initial_threat_estimate`, `keep_floor_share`,
  `keep_caution_per_threat` 0), so their probes are one-sided. The plan's rule weights them by the point
  `dg/dtheta` = 0.50; the same probe's own secant is 2.04. Top direction, pooled, step 5:

  | Weights | Top share of trace | Top direction | Step 5 vs 10 cosine |
  | --- | --- | --- | --- |
  | theta, point factor (plan) | 83.7% | defend_friend_tokens_per_harm +0.99 | 0.998 |
  | gene units | 95.5% | keep_floor_share +0.99 | 1.000 |
  | theta, secant factor | 65.1% | defend_friend_tokens_per_harm +0.85, keep_floor_share +0.51 | 0.835 |

  So the leading direction is a shift away from giving toward taking, driven by `defend_friend_tokens_per_harm`
  and the keep floor, with their relative weight set by the parameterisation. It is not "one gene" and not a
  settled leading principle. The point-theta rule is kept because the emulator's Jacobian and G3 use it; the
  secant numbers are a sensitivity check.
- **Resolved at 512 games per block: directions 1 and 2 only.** Half the block difference of the Jacobian has the
  noise variance of the pooled one; its Fisher, projected on the pooled eigenvectors (the grey floor markers on the
  spectrum figure), gives the noise each eigenvalue carries. Eigenvalue vs noise: direction 1 11465 vs 511,
  direction 2 869 vs 130, direction 3 554 vs 612, direction 4 306 vs 160, direction 8 54 vs 57, direction 12 9.05 vs
  24.2, direction 13 0.66 vs 0.63, direction 14 0.047 vs 0.097. Direction 3 (mainly `group_score_weight_cohesion`) and
  everything from direction 8 down are at or below the noise, so the loadings of direction 3 and the span of the tail are
  not resolved. Each block alone needs 3 directions for 90% and the pooled estimate 2; that is the same noise.
- **Spectrum span, with that caveat:** the top direction holds 83.7% of the trace, and 2 directions hold 90.0%
  (cumulative 0.9004 at rank 2; counted with `directions_for_share`, pooled, step 5). The 14 positive eigenvalues run
  from 1.1e4 to 4.7e-2, 5.4 decades (log10 of the largest over the 14th), but the 14th is below its noise
  floor, so the span is not resolved. The last two eigenvalues (3e-15, -1.5e-14) are round-off.
  The diagonal weighting 1/SE^2 counts one shared token shift several times (give, take and keep sum to 1, and a shift
  spreads over about six coordinates), so the trace shares inherit that.
- **Directions 1 and 2 (loadings):** (1) `defend_friend_tokens_per_harm` 0.99 in theta units, `keep_floor_share` 0.99 in
  gene units (see above); (2) `give_cap_vs_receiver_popularity` +0.66 against `keep_floor_share` -0.55 and
  `group_score_weight_cohesion` -0.33. Direction 3, not resolved: `group_score_weight_cohesion` +0.75,
  `give_cap_vs_receiver_popularity` +0.39. Moving along direction 1 lowers every give share and raises every take share,
  peaking at round 7 (about -0.050 and +0.049 per unit theta; the two seed blocks differ by up to about 0.015 there,
  see the band on the figure), and `relative_popularity` rises to about +0.03 by round 15.
- **Largest flip effects (RMS z, SE units):** `group_target_share_of_popularity` to 2 is 29.2 and to 0 is 29.2 (one gene,
  two values); `revenge_on_and_rank` to 75 is 10.1; next `defend_friend_on_and_rank` to 25 is 7.6. Three switches gave
  exactly 0: `pillage_on_and_rank` to 75 (`pillage_max_share` is 0 at the medoid), `pillage_own_group_allowed` to 75
  (pillage is off, pillagePriority 33 < 50), and `keep_before_attacking` to 25 (the guard it sets is about 0 tokens
  because caution and minKeep are both 0). All three are structural zeros, not measurement noise. 11 flip values, one
  run, one medoid: descriptions, not tests.
- **Cost:** 66,560 games, 2:39:58 wall time on 16 ORC cores, MaxRSS 1.9 GB.

**Emulator against real hCAB — exploratory instrument check, no prediction registered.** Run
`20261119T194924Z-01fe0513` (clean tree at `f10daa4`, `dirty: False`), fitted on the Level 1 run
above; 3,073 genomes x 64 games, 615 held out. `notebooks/hcab-jhg-principles.ipynb` shows it.

- **G2 failed, accepted by Adam (2026-11-19, after the run, so post hoc):** 57 of 151 coordinates (37.7%) within 2 SE;
  required 90%. G2 cannot discriminate at 64 games per target for a single measurement: one independent 64-game mean
  differs from Level 1's mean by SD sqrt(1024/64 + 1) = 4.12 Level 1 SE and lands within 2 SE on about 37.2%, and the
  design's own medoid row (one such measurement) on 23.8%. That does not explain the emulator, which pools 3,073
  genomes: its gap at the medoid, a median 2.83 SE (0.0083 of the budget) and max 12.75 SE (0.0764), is unexplained, and
  noise versus bias is not established. Untested candidate: every design genome shares one episode list (seeds
  10000-10007 x 8 seats), so seed-specific error is common to all of them and does not average out.
- **G3 passed:** top-Fisher cosine 0.981 (needs 0.9). It admits the emulator to Relevon, since MBAM follows the
  Jacobian geometry. Emulator and measured sensitivities correlate 0.77 over 2,416 coordinate x gene points, but the emulator's are
  systematically smaller (slope 0.74 through the origin; the largest measured, 0.0497, against 0.0362): G3 compares
  directions and does not see this.
- **Median held-out R² 0.899.** By feature: give_concentration 0.936, relative_popularity 0.823, give 0.925,
  give_to_last_givers 0.941, give_to_last_partners 0.930, take 0.514, take_from_last_attackers 0.562, take_from_richer 0.429.
- **Noise ceiling** (1 - SE²_genome/var(held-out targets), SE²_genome = medoid SE² x 1024/64 for every genome), median
  over rounds: 0.980, 0.937, 0.998, 0.997, 0.997, 0.320, -2.064, -0.124 in the same order. Give-side features sit 0.04-0.07
  below it; early take rounds have ceilings 0.85-0.97 against R² 0.41-0.63. Late take rounds and the two other take
  features have ceilings near or below 0 (not estimable, marked on the figure rather than drawn); 41 coordinates have R²
  above their ceiling. Untested explanations: the medoid's SE overstates the noise at typical genomes, and the shared
  episode list lets common seed noise drop out of the held-out variance.
- **Cost:** about 197k games, 1:27:55 on 128 ORC cores, MaxRSS 15.5 GB.
- Figures: `figures/hcab-jhg-emulator-fit.png`, `figures/hcab-jhg-emulator-jacobian.png`.

### Cap sweep: real hCAB against the geodesic's candidate (exploratory)

Run `20261123T234418Z-ea4565b0` (clean tree at `0e5fd16`, 4:21 on 64 cores, MaxRSS 2.5 GB). Real hCAB with
`defendFriendMax` moved from the medoid's 81 to each value, on Level 1's own 1,024 episodes (paired by seed and seat).
Motivated by Relevon's geodesic proposing `defend_friend_max_share -> +inf`; no prediction was registered. Distances are
in Level 1 SE units over the 151 coordinates; "noise" is what the paired noise alone adds.

| cap | coordinates beyond 2 SE | distance | noise | net (sqrt(d² - noise²)) | emulator cosine / size ratio |
| --- | --- | --- | --- | --- | --- |
| 100 | 17 / 151 | 7.05 | 3.94 | 5.9 | 0.43 / 1.73 |
| 60 | 54 / 151 | 11.86 | 4.81 | 10.8 | 0.13 / 0.10 |
| 40 | 97 / 151 | 31.51 | 6.89 | 30.7 | 0.15 / 0.08 |
| 20 | 112 / 151 | 48.35 | 8.14 | 47.7 | 0.16 / 0.11 |

- **The cap is not slack, but it is much weaker above the medoid.** Per gene step the net move is 0.31 going up to 100 and
  0.51, 0.75 and 0.78 going down to 60, 40 and 20. Going to 100 is a small but detectable change (above its noise, 17
  coordinates beyond 2 SE), not zero. Level 1's step of 5 or 10 gene units sees only the local slope, so it cannot show how
  much stronger the response is below 81.
- **The emulator does not reproduce this gene.** It sees about a tenth of the downward response (size ratio 0.08-0.11,
  cosine 0.13-0.16) and overshoots the upward move (1.73x, cosine 0.43). The geodesic's candidate direction agrees with real
  hCAB in sign and in being the weak side; the emulator's size and shape for it are not trustworthy.
- One gene, one medoid; the z-scores across coordinates are correlated, so the 2 SE counts are descriptive.

### Two more candidates, and the 13-parameter spectrum (exploratory)

Runs `20261124T011609Z-e7971ffe` (`coalitionTarget`, 7:00) and `20261124T011609Z-2416bbd8`
(`defensePropensity`, 3:36), clean tree at `b0fab93`, 64 cores each, same 1,024 paired episodes as the cap
sweep. Motivated by the measured Level 1 spectrum of the 13 parameters left after holding the two threat parameters and the
cap: it spans 5.4 decades (11,430 down to 0.047), ten of 13 eigenvalues exceed 10, and the two weakest directions reproduce
across both seed blocks (cosine 0.96-0.99) and both step sizes. The first is `coalitionTarget` alone, the second is
`defensePropensity` with `fearDefense`. Both genes sit at a range edge in the medoid (gene 100 and gene 0), where theta
compresses sensitivity about 17x. No prediction was registered.

| gene (medoid value) | moved to | beyond 2 SE | net move (SE units) | net per gene step |
| --- | --- | --- | --- | --- |
| `coalitionTarget` (100, adaptive band 80-100) | 90 | 26 / 151 | 2.8 | 0.28 |
| | 80 | 29 / 151 | 6.7 | 0.33 |
| | 60 (leaves the band) | 47 / 151 | 18.5 | 0.46 |
| | 40 | 39 / 151 | 76.3 | 1.27 |
| `defensePropensity` (0) | 10 | 111 / 151 | 46.2 | 4.62 |
| | 30 | 132 / 151 | 89.4 | 2.98 |
| | 60 | 134 / 151 | 140.5 | 2.34 |

- **`coalitionTarget` is weak inside its adaptive band** (6.7 over 20 gene steps, like the cap's 5.9 over 19) and strong
  outside it. Its weakness is real, and fixing it at 100 costs about as much as fixing the cap.
- **`defensePropensity` is the opposite: one of the strongest genes.** Ten gene steps move the decisions 46 SE units. Its
  weak theta-direction is the logit compression at gene 0, not a property of hCAB. Edge genes show a false weak direction in
  theta; a candidate needs a sweep before it is believed.
- **The emulator does not reproduce either gene**: for `coalitionTarget` its cosine with real hCAB is 0.27, 0.50, -0.07,
  -0.06; for `defensePropensity` the direction is right (cosine 0.90-0.93) but the size is 0.26-0.59 of real.
- **Emulator against measured spectrum, 13 parameters:** the emulator spans 14.5 decades, down to 3e-11. Along its sloppiest
  direction the measured Fisher is 298, which is stiff, so a geodesic along it was not expected to reach a boundary, and the
  geodesic and the lattice reading both found none. The lattice reading, `group_score_weight_cohesion^-1`, has confidence
  0.01 and is the largest loading (0.60) of a mixed vector.
- **Confounded pair (screen, not yet tested):** the SE-weighted Jacobian columns of `defensePropensity` and `fearDefense`
  have cosine 0.94 in all four (seed block, step) cases; `minKeep`, `fearDefense`, `limitingGive` and `defensePropensity`
  have |cosine| 0.64-0.73 with each other.
- **Single-parameter stiffness of the 13, in gene units** (SE-weighted Jacobian, pooled step 5; weakest first):
  `w_centrality` 0.14 (gene 13), `w_prosocial` 0.17, `coalitionTarget` 0.28, `w_familiarity` 0.41, `w_modularity` 0.72,
  `alpha` 1.15, `w_collective_strength` 1.63, `limitingGive` 1.95, `fixedUsage` 3.97, `fearDefense` 21, `defensePropensity` 34,
  `defendFriendMultiplier` 42, `minKeep` 1,701. `defendFriendMultiplier` is the top measured eigenvector in theta (loading 0.99,
  eigenvalue 11,434), so it is the stiffest parameter, not a reduction candidate. The 12-parameter geodesic and lattice
  readings (lattice: `w_centrality` +1, confidence 0.00, decision gap 1.300 against a threshold of 1.302, geodesic out of
  steps) are not findings; `w_centrality` is also the third-weakest measured direction (loading 0.94, eigenvalue 9.05).
- **Combination candidates, not yet tested:** the five group-score weights are each weak, and a weighted score may depend only
  on their ratios; `defensePropensity` and `fearDefense` in gene units have a weak direction (0.61, -0.79) 30x weaker than
  their sum (eigenvalues 53 and 1.7).

### Behaviour, not genes, carries performance (exploratory, scratch analysis)

Computed in a scratch script, not a tracked run, from the emulator design data (`20261119T194924Z-01fe0513`: 3,073 hCAB
variants with the 16 genes randomized inside the medoid's bands, 64 games each) and Level 1 (`20261119T160532Z-4d691435`).
Performance is final-round relative popularity (sd 0.267 across variants; noise sd about 0.066). Five-fold cross-validated
R² over variants; behaviours are the seven decision features averaged over early, middle and late rounds. Replicated as a
planned, registered analysis on fresh data by the P1-P3 entry above (behaviour ridge 0.965, `give_to_last_givers` 0.905,
`defendFriendMultiplier` drop loss -0.00004); the numbers below are the scratch ones and are superseded by it.

- **Behaviour predicts performance almost completely, and linearly:** R² 0.967 (ridge) and 0.980 (boosted trees) from
  behaviour, against 0.803 (ridge) and 0.969 (boosted) from the genes. The gene-to-performance map is nonlinear; the
  behaviour-to-performance map is close to linear.
- **Giving carries performance; taking mostly does not.** One behaviour alone: `give_to_last_givers` 0.929,
  `give_concentration` 0.897, `give_to_last_partners` 0.852, `give` 0.844, against `take_from_last_attackers` 0.569, `take`
  0.495, `take_from_richer` 0.365. Across variants, performance correlates +0.89 with giving and -0.89 with keeping. Against
  this opponent pool (recorded hCABs) only.
- **The strongest behavioural knob is mostly style.** `defendFriendMultiplier` moves behaviour 6.5 SE per gene step at the
  medoid but final popularity only 0.09 SE per step, and adds nothing to performance across variants (drop-one loss 0.000).
  `minKeep` moves both (40.7 and 1.58 per step), and across variants the genes that carry performance are `minKeep` (0.155),
  `limitingGive` (0.078), `initialDefense` (0.037), `defensePropensity` (0.032) and `fixedUsage` (0.025).
- **Local is not global.** `initialDefense` is inert at the medoid (its motive is off there) but carries performance
  across variants, where `defensePropensity` varies.
- **Which knob looks stiffest depends on units:** in theta it is `defendFriendMultiplier`, in gene units `minKeep`. The span
  of behaviours the knobs reach (the Jacobian's column space) does not depend on the parameterization.

## Relevon files

`run.py --stage relevon-files --emulator_run <emulator run>` (optionally `--held_params <gene> ...` to fix inputs in the export, each at the medoid or, as `gene=value`, at a gene value, and `--model_id <id>`, written to both `parameters.py` and `parameter_map.py`'s `source_model`; with `--source_model_id <id> --source_held_params <genes>`, `parameter_map.py` is a working map from that source model that drops the parameters this model holds and the source does not) writes five files, named as the platform finds them: the model as `<model_id>.py` (`full.py` by default),
`Parameters.py` (capital P), `statistical_configuration.py`, `parameter_map.py` and `dataset.py`, into `$PHD_RUNS/middle-school-is-enough/principle-reduction/<run>/relevon/hcab_jhg/`, one
folder per agent. `parameter_map.py` is the reduction step MBAM produces, so it is a skeleton: the source model
and the order of the 16 parameters are filled in, and its body raises until the reduction is written. The dataset is also written as flat files, `dataset.npy` (a float64
vector) and `dataset.csv` (one value per line, no header), holding the 151 values of `dataset.py` in the same order; the
record boundaries are `prediction_layout` in `statistical_configuration.py`.
They hold the network weights inline, so they never enter the repo. The stage refuses an emulator run whose `g3_pass`
is false. The dataset is the emulator's own prediction at the medoid and sigma is Level 1's pooled medoid SE, so the
medoid is an exact best fit and `check_files` reports `fraction_within_2_sigma` 1.0 by construction; a fit that
recovers the medoid says nothing about the emulator.

**For Adam: the 16 parameters.** Each is one of the 16 genes MBAM may move (the continuous, stepped and in-band
ones; switches and inert genes are held at the medoid). They are named by their readable name, and the header of
`model.py` gives each one's gene and what it governs (from `hcab_jhg/genes.py`). They fall in three groups: group
finding (`alpha` is the weight on positive ties against negative ties, `coalitionTarget` the share of popularity the
group aims for, and `w_modularity`, `w_centrality`, `w_collective_strength`, `w_familiarity`, `w_prosocial` the weights
that score a candidate group); giving (`fixedUsage` is the flat share split across the group, `limitingGive` caps a
gift by the receiver's relative popularity); and keeping and fighting back (`initialDefense`, `minKeep`,
`defenseUpdate`, `defensePropensity`, `fearDefense` set how many tokens are kept against threat, and
`defendFriendMultiplier` and `defendFriendMax` size the counter-attack for a harmed friend). A parameter is theta, not the
gene: `theta = logit((gene + 0.5) / 101)`, so the gene is `101 * sigmoid(theta) - 0.5` on 0 to 100, and theta 0 is
gene 50. `parameters.py` holds the medoid's theta.
