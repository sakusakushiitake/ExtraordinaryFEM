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

## Phase 6–10

The offline report can be rebuilt from the tracked summary records without
native modules, external collision files or a solver run. From the project root
use the following command with Python 3.12.

```text
python -m validation.response_report validation runs/review --from-records --zip runs/review.zip
```

Open `runs/review/index.html`. Extract the ZIP before using the CSV links.
The profiles retain the last physical cycle of each pulse. Summary values use
eight significant digits. The full raw HDF5 files remain in the run tree.

For a new campaign build the native module first, use the project Python and
choose a fresh run directory. The examples below use `runs/repeat`. The
longer kinetic, spatial and physical-time studies can take hours. All gas
calculations use the [specified collision inputs](../docs/mixtures.md).
Inspect every convergence, balance and applicability flag in the output.
Failed cases remain in the records and are excluded from physical comparisons.

### Nonlinear response and conditional reaction transport

```text
python -m validation.phase6_waves runs/repeat/phase6/waves
python -m validation.phase6_harmonics runs/repeat/phase6/waves runs/repeat/phase6/harmonics.json
python -m validation.phase6_kinetic runs/repeat/phase6/kinetic runs/repeat/phase6/waves/source.h5
python -m validation.phase6_kinetic runs/repeat/phase6/kinetic-fine runs/repeat/phase6/waves/source.h5 --extended
python -m validation.phase6_kinetic runs/repeat/phase6/wider runs/repeat/phase6/waves/source.h5 --extended --scale .5 --vmax 16
python -m validation.phase6_axis runs/repeat/phase6/axis --source runs/repeat/phase6/waves/source.h5
python -m validation.phase6_axis runs/repeat/phase6/updated
python -m validation.phase6_controls runs/repeat/phase6/updated
python -m validation.phase6_spatial runs/repeat/phase6/spatial runs/repeat/phase6/updated --direct
python -m validation.phase6_spatial runs/repeat/phase6/continued runs/repeat/phase6/updated
python -m validation.phase6_spectra runs/repeat/phase6
python -m validation.phase6_resolution runs/repeat/phase6
python -m validation.phase6_resolution runs/repeat/phase6 --focus --levels 15
python -m validation.phase6_arn runs/repeat/phase6/arn
python -m validation.phase6_tail runs/repeat/phase6/tail-native.json runs/repeat/phase6/arn
python -m validation.phase6_feedback runs/repeat/phase6/arn
python -m validation.phase6_ion_grids runs/repeat/phase6/arn
```

The spatial control compares the direct amplitude iteration with the same
calculation allowing drive continuation. Each grid starts from the last accepted
solution on its path. No negative densities are clipped to continue a sweep.
The resolution study freezes the nonlinear load and tests the fundamental
on nested meshes. The pressure-priority sequence needs a further general
refinement to verify the heating profile. The ion campaign records all
conditional association, conversion and loss coefficients.
See the [interpretation of the local and chamber results](../docs/phase6.md).

### Pulse envelopes

```text
python -m validation.phase7_pulse runs/repeat/phase7 --cases constant unbiased vibrational nonlinear
python -m validation.phase7_pulse runs/repeat/phase7/refined --cases fast ramps shallow slow
python -m validation.phase7_continue runs/repeat/phase7/continued runs/repeat/phase7/refined/slow.h5
python -m validation.phase7_periods runs/repeat/phase7
python -m validation.phase7_verify runs/repeat/phase7
python -m validation.phase7_spatial runs/repeat/phase7/spatial6 runs/repeat/phase7/continued/fine.h5
python -m validation.phase7_replay runs/repeat/phase7
python -m validation.phase7_spatial runs/repeat/phase7/spatial45 runs/repeat/phase7/spatial6/fine.h5 --size .0045 --reuse
python -m validation.phase7_spatial runs/repeat/phase7/spatial3375 runs/repeat/phase7/spatial45/fine.h5 --size .003375 --reuse
```

The checks include the energy recovered from integrating storage, edge-aligned
time intervals, observed time steps versus requested cycles, the pulse duty
limit and the same average-power CW reference. `--verify-only` on
`phase7_periods` checks a saved settling trajectory against its source before
resuming it. `phase7_verify` and `phase7_spatial` support `--resume`
from verified HDF5 and JSON pairs. See [the time-integration guide](../docs/phase7.md).

### Gas transport and collision inputs

```text
python -m validation.phase8_mixtures .cache/phase8 runs/repeat/phase8/mixtures.json --incident runs/repeat/phase8/incident.json
python -m validation.phase8_nitrogen runs/repeat/phase8/helium-nitrogen
python -m validation.phase8_oxygen runs/repeat/phase8/oxygen
python -m validation.phase8_oxygen runs/repeat/phase8/helium-oxygen --template swp_he_o2
python -m validation.phase8_hydrogen runs/repeat/phase8/argon-hydrogen-averaged --template swp_ar_h2
python -m validation.phase8_hydrogen runs/repeat/phase8/helium-hydrogen-averaged --template swp_he_h2
python -m validation.phase8_drive runs/repeat/phase8
python -m validation.phase8_limits runs/repeat/phase8
python -m validation.phase8_hot runs/repeat/phase8
python -m validation.phase8_rich runs/repeat/phase8
python -m validation.phase8_swarm runs/repeat/phase8/swarm-uniform.json --energy-grid uniform
python -m validation.phase8_swarm runs/repeat/phase8/swarm-refined-pairs.json
```

`phase8_oxygen` keeps the original 600-bin control and orders the comparisons
as 600, 1,200, 2,400 and 4,800 bins. The 2,400-bin template has a separate
cold-start row. `phase8_hydrogen` checks time-independent rate moments
against explicit rotational transitions and reports negative-ion balances.
`phase8_nitrogen` compares the molecular Penning source at three coefficients
and includes pure He and pure N₂. The 0D and prescribed-load survey in
`phase8_mixtures` has a separate scope from the coupled discharge runs.
`phase8_hot` checks the upper energy limit separately from energy resolution
and spatial refinement. `phase8_rich` restarts only from accepted states.
`phase8_swarm` uses 219 measured points in the repository. To repeat the
marker extraction, supply `--digitize paper.pdf --reference points.csv`
with PyMuPDF and the exact PDF of [Baghel et al.](https://doi.org/10.1088/1361-6595/ae918a).
The script verifies its digest before reading the marker locations.

### Ammonia reactor and silane SWP

```text
python -m validation.phase9_ammonia runs/repeat/phase9/verified
python -m validation.phase9_silane runs/repeat/phase9/r1/verified
```

The 0D ammonia reactor uses both H₂ and NH₃ collision files. It integrates
gas and surface inventories at fixed temperatures. The R1 SWP cases use
synthetic collision data. `phase9_silane --resume` checks model and solution
identifiers before reusing previous results, including failed controls.
Only certified states can seed later solves. Independent surface data
and device measurements are still required for film predictions.
See [model assumptions and numerical results](../docs/phase9.md).

### Pure Ar and frozen TE elements

```text
python -m validation.phase10_argon runs/repeat/phase10/argon
python -m validation.phase10_orders runs/repeat/phase10
python -m validation.response_report runs/repeat runs/repeat/report --records runs/repeat/records --zip runs/repeat/report.zip
```

The pure Ar comparison uses the Kang ICP at 13.56 MHz. The EM-only
replay builds a local executable with the same MinGW and Eigen locations
as `phase4b_em_p2.py`. Keep the HDF5 files from the Newton runs. Each
conductivity is held constant on its original triangle and all children.
The test restricts both P1 and P2 integrated losses to the original plasma
grid and checks the transfer against the independent coil power ledger.
See [the solver and element comparison](../docs/phase10.md).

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
