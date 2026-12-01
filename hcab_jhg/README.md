# hcab_jhg/

Everything specific to hCAB (`GeneAgent3`) playing the JHG. A file is added here by the PR that builds it.

- `__init__.py` — empty; makes `hcab_jhg` a package.
- `config.py` — the frozen `Config` for every stage, its smoke values, and the valid stage names.
- `genes.py` — the 33 genes with readable names, kinds, bands and motives; `mbam_genes` picks the ones MBAM may move.
- `medoid.py` — `medoid_index`: the recorded genome nearest, in L1, to the per-gene median.
- `simulate.py` — `play_one` plays real hCAB for one (seed, seat) episode; `measure` fans genomes × episodes out over workers; `episode_list`, `genome_to_str`.
- `decisions.py` — `decision_rows`: the eight per-round features of the focal seat, as budget shares; `coordinate_labels` names them `r{t:02d}.{feature}`.
- `level1.py` — pure Level 1 helpers: held genes, theta Jacobian, probe means, flip summaries (the Fisher bundle and G1 verdict are in `reduction/sensitivity.py`).
- `level1_stage.py` — `run_level1`: the Level 1 stage and its I/O; the genome loader and `play` are arguments.
- `emulator_stage.py` — `run_emulator`: the emulator stage and its I/O (reads a Level 1 run; loader and `play` are arguments), plus the G2 and G3 gates.
- `sweep.py` — pure: `move_summary` (a moved gene's effect in Level 1 SE units) and `emulator_agreement` (cosine, size ratio, residual of the emulator's move against real hCAB's).
- `sweep_stage.py` — `run_sweep`: plays the medoid with `sweep_gene` at each of `sweep_values` on Level 1's episodes; writes `sweep.npz` and `eval_sweep.jsonl`.
- `fidelity_stage.py` — `run_fidelity`: plays each recorded genome and its reduced versions (`fidelity_steps`) on shared episodes; writes `fidelity.npz` and `eval_fidelity.jsonl`.
- `performance_stage.py` — `run_performance`: plays a fresh design (new design seed and episodes, refused if they reuse earlier data) in one `roster`; writes `performance.npz` and `eval_performance.jsonl`.
- `relevon_stage.py` — `run_relevon_files`: reads an emulator run and its Level 1 run, writes the five template-named Relevon files and the flat `dataset.npy` and `dataset.csv` into `relevon/hcab_jhg/` and checks them.
