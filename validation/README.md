# Validation scripts

Run from the repository root with the project Python. To check the saved Ar/N₂
Phase 4 summary without solving or writing anything, run

```text
python validation/run_ar_n2_phase4_validation.py --check-existing
python validation/run_ar_n2_phase4_validation.py --check-existing path/to/summary.json
```

The command returns 0 on pass and 1 on failure. The 21 required cases must be
present and converged, with no post-finish failures or explicit conservation
failures. Exploratory rows cannot replace required rows. Legacy v1 summaries
lack conservation assessments. Running without the flag runs the campaign
and replaces the saved summary with v2 output, including conditions,
warnings, assessments, provenance and scope gaps.

The 2 Torr cases use Kang ICP geometry and 50% N₂. The SWP case is at 30 Pa.
The v2 campaign explicitly enables V4 dissociation products on two-moment rows.
It rejects missing conservation checks and duplicate required labels. Its
21-case gate does not verify 2–3 Torr SWP.

## Phase 5

Use [the Phase 5 guide](../docs/phase5.md) for the paired 915 MHz study,
pressure/mesh comparisons, 46-level reference, cluster and optical diagnostics.
All Phase 5 scripts write to caller-selected paths. Use a fresh directory.
Look at each numerical gate and warning even if the campaign process succeeded.

## Active scripts

| Area | Scripts |
| --- | --- |
| Ar/N₂ campaign and kinetics | `run_ar_n2_phase4_validation.py`, `ar_n2_kinetics_benchmark.py`, `benchmark_vdf_46level.py`, `diagnose_arm_quenching.py`, `diagnose_s1_physics.py`, `screen_cluster_ions.py` |
| Atomic data, swarm and transport | `argon_levels.py`, `argon_swarm.py`, `argon_xs.py`, `becker_tables.py`, `swarm.py`, `ddan.py`, `drift.py`, `momentum.py` |
| Experimental references and comparisons | `digitize_kang.py`, `digitize_shin.py`, `digitize_yasaka.py`, `icp.py`, `nagatsu.py`, `yasaka.py`, `zapdos.py` |
| Fields, RF and launchers | `fields.py`, `ghz.py`, `longitudinal.py`, `phase4b_em_p2.py`, `pole_table.py`, `rf_fluid.py`, `tuning.py`, `wave_mesh.py`, `window.py` |
| Orbits, sheath and PIC | `edge.py`, `kinetic_pressure.py`, `orbit_mesh.py`, `orbits.py`, `pic_benchmark.py`, `pic_resolution.py`, `pic_transfer.py`, `transit.py` |
| Coupling, convergence and performance | `branch_mesh.py`, `branches.py`, `coupled.py`, `design.py`, `mesh_study.py`, `performance.py` |

## Historical archive at `354cb16~1`

Commit `354cb16` removed the full reports. See
[historical_phase_summary.json](historical_phase_summary.json) for compact metrics.
**Do not regenerate baselines with the current codebase and compare them
against historical regression or performance targets.** For a historical
comparison, use the original files in an isolated checkout. Several scripts
write to the archive filenames themselves.

The table lists deleted JSON inputs relative to `validation/`. A generator
needs no deleted JSON unless a specific mode is listed. Scratch files,
external data and build prerequisites are described in each script.

| Archive script | Required deleted JSON inputs and mode |
| --- | --- |
| `bench_phase1.py` | `phase1_baseline.json` |
| `bench_phase1_2a.py` | `phase1_baseline.json` for all coordinator modes. `suite` also needs `phase1_1_results.json` and three user-supplied build reports. |
| `bench_phase1_2b.py` | `suite` reads `phase1_baseline.json`, `phase1_1_results.json`, `phase1_2a_results.json`. |
| `bench_phase1_3a.py` | `suite` reads `phase1_baseline.json`, `phase1_1_results.json`, `phase1_2a_results.json`, `phase1_2b_results.json`. |
| `bench_phase1_3b.py` | Generator. The suite uses separate JSON and NPZ snapshots from `ac04339`. |
| `phase2a.py` | Generator |
| `phase2b_1.py` | Generator |
| `phase2b_2a.py` | Generator |
| `phase2b_2b.py` | Generator |
| `phase2b_3a.py` | `phase2b_2b_results.json` plus an independent fresh replay |
| `phase2b_3b.py` | Generator |
| `phase2b_3c.py` | Generator |
| `phase2b_4a1.py` | Generator |
| `phase2b_4a2.py` | Generator. Only `--extended` reads and updates `phase2b_4a2_results.json` and requires matching saved HDF5 profiles. |
| `phase2b_4b1.py` | Generator. Gate 1 needs separate `base_E1` and `base_E2` HDF5 and JSON files from `805679d`. |
| `phase2b_4b2.py` | Generator |
| `phase2b_4b2_1.py` | Generator |
| `phase2b_4c1.py` | Generator |
| `phase2b_4c2.py` | Generator |
| `phase4_baseline.py` | `phase2b_4c2_results.json` |
| `phase4a_validate.py` | `all`, `high` and `summarize` need `phase4_baseline.json` and `phase2b_4c2_results.json`. `split`, `standard` and `--isolated-bench` need only `phase4_baseline.json`. `explore` uses the scratch `rise300.json`. |

The archive preflight in [`_historical.py`](_historical.py) prints the restore
commands for every missing input together. For example, to supply the two
default inputs to `phase4a_validate.py`, run these commands from the repository
root using Git Bash or another shell that preserves redirected bytes. Run
only the lines for missing files because redirection replaces existing files.

```sh
git show 354cb16~1:validation/phase4_baseline.json > validation/phase4_baseline.json
git show 354cb16~1:validation/phase2b_4c2_results.json > validation/phase2b_4c2_results.json
```
