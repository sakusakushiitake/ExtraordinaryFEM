# External Benchmark Protocol (COMSOL & Open-Source Plasma/EM Solvers: B0–B5)

**Status:** Phase 4B-1 Engineering Specification (Advisor #5 §12.2)  
**Scope:** Reproducible, apples-to-apples accuracy, runtime, and peak-memory benchmarking of ExtraordinaryFEM against commercial (COMSOL Multiphysics RF / AC/DC / Plasma Modules) and open-source (Elmer FEM, Zapdos/MOOSE, MFEM) solvers.  
**Primary Performance Metric:** **Wall-clock time and isolated peak RSS at EQUAL output error** relative to a verified analytic or mesh-/order-converged reference solution.

> [!IMPORTANT]
> Any external comparison claim (speedup, memory ratio, or accuracy advantage) is **invalid** unless it satisfies all 12 locked fairness requirements in §3 and records a complete JSON benchmark record conforming to §4. Unfair cherry-picking—such as claiming a "100× speedup" by comparing an unconverged coarse mesh against a fine mesh, mismatched thread counts, mismatched tolerances, or omitted solver-server memory—is explicitly prohibited.

---

## 1. Benchmark Philosophy & Primary Metric

Comparing solvers at equal mesh size (`h`) or equal DOF count (`N`) conflates discretization efficiency (e.g., P1 vs P2, Scharfetter–Gummel FV vs stabilized FEM) with linear-algebra speed. Instead, every benchmark stage **B0–B5** MUST be evaluated along an **error–cost Pareto frontier**:

1. Establish an independent **Reference Solution** $u_{\text{ref}}$:
   - Analytic or semi-analytic exact solution (`B0`, analytic `B2`/`B3` subcases), OR
   - High-resolution, high-order verified numerical reference with demonstrated refinement margin $\le 0.1\times$ the tightest target tolerance (`B1`, general `B2`–`B4`), OR
   - Published independent experimental dataset with quantified experimental uncertainty (`B5`).
2. Run each code across a **refinement ladder** (minimum 3–4 mesh/order levels) spanning errors above and below the target accuracy levels (e.g., $1\%$ and $0.1\%$ relative error).
3. Interpolate (log–log on error vs cost, flagging any extrapolation) **wall-clock time** and **isolated peak RSS** at **equal target output error** $\varepsilon_{\text{target}}$.
4. Report **both** cold-start time (end-to-end including mesh/assembly/symbolic analysis/rate-table build) and warm-start time (parameter-sweep or continuation step with cached structures), never mixing cold of one code against warm of another.

---

## 2. Staged Benchmark Ladder (B0 → B5)

Each stage isolates a distinct physics and numerical layer so discrepancies are localized before enabling full multiphysics coupling.

| Stage | Domain & Physics Scope | Reference Type | Target Solvers | Current Readiness Gate |
| :--- | :--- | :--- | :--- | :--- |
| **B0** | Vacuum & dielectric EM analytic cavity / waveguide (TE/TM, dielectric jump, Leontovich wall) | Exact analytic / semi-analytic | COMSOL RF, MFEM, Elmer, EFEM | **Ready** (Phase 4B-1 Cases 1–3) |
| **B1** | Frozen complex-conductivity ICP (13.56 MHz) & SWP/MW (915 MHz / 2.45 GHz) EM | High-order fine P2/Nédélec ref | COMSOL AC/DC & RF, MFEM, Elmer, EFEM | **Ready** (Phase 4B-1 Case 4) |
| **B2** | Isothermal & non-isothermal neutral reacting flow (C4a-1, Stefan flow, MS vs CE diffusion) | Analytic MMS + converged ref | COMSOL CFD/Chem, OpenFOAM, EFEM | **Ready** |
| **B3** | Charged drift-diffusion + Poisson + sheath with **fixed** electron rate coefficients $k_i(T_e)$ | 1D/2D converged SG/FEM ref | COMSOL Plasma, Zapdos (MOOSE), EFEM | **Ready** |
| **B4** | Self-consistent Ar, Ar/O₂, and SiH₄/Ar coupled plasma + PECVD deposition | Cross-code converged ref | COMSOL Plasma, Zapdos, EFEM | **Ar/Ar-O₂ Ready; SiH₄/Ar R1 gated (`L2 = blocked_missing_dataset`)** |
| **B5** | Independent experimental validation (Shin/Kang ICP, Korolov swarm, published PECVD data) | Published measurements + error bars | COMSOL Plasma, Zapdos, EFEM | **N₂/Ar Ready; SiH₄/Ar gated on `L2` dataset** |

### B0 — Vacuum / Dielectric Analytic EM Cavity & Waveguide
- **Subcases:**
  - `B0-a`: PEC cylindrical cavity $\mathrm{TE}_{011}$ ($R = 0.15\text{ m}, H = 0.20\text{ m}$), driven off-resonance + eigenfrequency $f_{011} = \frac{c_0}{2\pi}\sqrt{(\alpha_{11}/R)^2 + (\pi/H)^2}$.
  - `B0-b`: Layered dielectric cylinder ($\varepsilon_{r,1}=1.0$ vacuum, $\varepsilon_{r,2}=3.8$ quartz window at $z_0 = 0.12\text{ m}$), verifying continuous $E_\phi$, exact normal-flux continuity, and dispersion eigenfrequency.
  - `B0-c`: Finite-conductivity Leontovich wall ($\sigma_w = 1.4\times 10^6\text{ S/m}$ stainless steel and $3.5\times 10^7\text{ S/m}$ Al at 13.56 MHz and 2.0 GHz), verifying exact power balance $|\Delta P|/P_{\text{in}} < 10^{-11}$ and $P_{\text{wall}}$ convergence.
  - `B0-d`: Circular & coaxial waveguide TM/TEM modal propagation (port $S$-parameters, reciprocity $|S_{12} - S_{21}| < 10^{-10}$, passivity).
- **Pass criteria:** Verified asymptotic convergence rates ($O(h^2)/O(h^3)$ in $L^2(E)$ for P1/P2; $O(h^2)/O(h^4)$ for cavity resonance & wall power), axis regularity $A_\phi|_{r=0}=0$, power balance $< 10^{-11}$.

### B1 — Frozen Complex-Conductivity ICP / Microwave EM
- **Subcases:**
  - `B1-icp`: 13.56 MHz 4-turn planar ICP (`icp_sih4_ar` geometry: $R=0.200\text{ m}$, plasma $H=0.085\text{ m}$, quartz window $0.018\text{ m}$ with $\varepsilon_r=3.78, \tan\delta=2\times 10^{-4}$, 4-turn coil at $r=\{35,80,125,170\}\text{ mm}$, $10\times 10\text{ mm}$ cross-section) with analytical spatially varying complex Drude conductivity $\sigma_p(r,z) = \frac{n_e(r,z)q^2}{m_e(\nu_m(r,z)+i\omega)}$ spanning skin depth $\delta \approx 1.5\text{–}2.0\text{ cm}$.
  - `B1-swp`: 915 MHz / 2.45 GHz axisymmetric TM SWP (`swp_300mm` / `swp_50ohm`) with fixed complex $\varepsilon(r,z)$ including near-critical plasma density transition (without spatial dispersion first, then optionally with warm electron pressure).
- **Mandatory observables (Advisor #4/#5):**
  1. $\|E - E_{\text{ref}}\|_{L^2,2\pi r} / \|E_{\text{ref}}\|_{L^2,2\pi r}$ (full domain and plasma subdomain)
  2. $\|Q - Q_{\text{ref}}\|_{L^2,2\pi r} / \|Q_{\text{ref}}\|_{L^2,2\pi r}$ where $Q = \frac{1}{2}\operatorname{Re}(\sigma_p)|E|^2$
  3. $|\Delta P_{\text{abs}}| / P_{\text{abs,ref}}$
  4. $|\Delta Z_{\text{coil}}| / |Z_{\text{coil,ref}}|$ (ICP) or $\max_{i,j}|S_{ij} - S_{ij,\text{ref}}|$ (SWP)
  5. Power balance residual $|P_{\text{in}} - (P_{\text{abs}} + P_{\text{diel}} + P_{\text{wall}} + P_{\text{reflected}})| / P_{\text{in}}$
- **Target error benchmarks:** Equal-accuracy time & peak RSS at $1\%$ and $0.1\%$ in $\|Q - Q_{\text{ref}}\|/\|Q_{\text{ref}}\|$.

### B2 — Isothermal / Non-Isothermal Neutral Reacting Flow
- **Subcases:**
  - `B2-a`: Axisymmetric multicomponent diffusion MMS (`diffusion_mms`) and C4a-1 SiH₄/Ar thermal/neutral PECVD flow without plasma (fixed radical source or thermal surface kinetics).
  - `B2-b`: Stefan-flow normal mass-flux boundary coupling at reactive deposition walls (`inlet_bc = total_species_flux`, `outlet_backflow_policy = reject`), comparing Maxwell–Stefan (`maxwell_stefan`) vs Chapman–Enskog (`chapman_enskog`) transport closures.
  - `B2-c`: Non-isothermal gas heating (`gas_heat = true`) with wall temperature jump and slip sensitivity (`slip_length_mfp`, `temperature_jump_mfp`).
- **Mandatory observables:** Deposition rate ($\text{\AA/min}$), area-weighted wafer CV (with `edge_exclusion`), Si utilization $\eta_{\text{actual}}$, global mass balance error, per-element (Si, H, Ar) conservation residual, surface site balance residual.

### B3 — Fixed-Rate Charged Drift-Diffusion + Poisson + Sheath
- **Subcases:**
  - `B3-ar`: Electropositive pure Ar discharge with frozen analytic/tabulated $k_i(T_e)$, $\mu_e(T_e)$, $D_e(T_e)$, testing Poisson + Scharfetter–Gummel vs stabilized FEM, Bohm/sheath drop, and ambipolar-to-sheath transition.
  - `B3-aro2`: Electronegative Ar/O₂ ICP with frozen rate tables, explicitly comparing electronegativity metrics ($\alpha_0, \alpha_{\text{inventory}}, \alpha_s$, core–edge front position) and positivity preservation (zero negative-density clipping artifacts).
- **Mandatory observables:** $\|n_e - n_{e,\text{ref}}\|_{L^2,2\pi r}$, $\|T_e - T_{e,\text{ref}}\|_{L^2,2\pi r}$, $\|\phi - \phi_{\text{ref}}\|_{L^2,2\pi r}$, total ion/electron wall currents, charge conservation residual, electronegative front location.

### B4 — Self-Consistent Coupled Plasma (Ar / Ar-O₂ / SiH₄-Ar)
- **Subcases:**
  - `B4-ar`: Pure Ar ICP/CCP self-consistent coupling.
  - `B4-aro2`: Self-consistent Ar/O₂ ICP (`icp_ar_o2`, IAA-2023 mechanism, two-term EEDF).
  - `B4-sih4`: Self-consistent SiH₄/Ar ICP PECVD (`icp_sih4_ar`, `chemistry_profile = r1_physical`, Maxwell–Stefan/CE neutral transport, surface deposition).

> [!CAUTION]
> **Mandatory `L2 = blocked_missing_dataset` Certification Gate for `B4-sih4`:**  
> ExtraordinaryFEM's SiH₄/Ar R1 PECVD build ships **without** licensed third-party silane electron-impact cross sections. Until the operator supplies an approved external cross-section dataset via `EFEM_COLLISION_REGISTRY` (or `Project.with_collision_dataset` / `with_registered_collisions` pinning `collision_dataset_id`, `collision_dataset_version`, `collision_raw_sha256`, and `collision_normalized_sha256`), `B4-sih4` physical validation status is **strictly `L2 = blocked_missing_dataset`**.  
> - Synthetic placeholder cross sections MUST NEVER be reported as physical `B4-sih4` validation or compared against physical experiments (`B5`).  
> - Code-to-code numerical verification on `B4-sih4` is permitted ONLY if **both** ExtraordinaryFEM and the external solver ingest the **exact same SHA-256-verified cross-section table** and the record explicitly tags `data_fidelity = "synthetic_numerical_only"` or `"licensed_registered"`.

### B5 — Independent Experimental Validation
- **Datasets:**
  - `B5-shin2022`: Shin et al. (2022) N₂ 13.56 MHz planar ICP (`shin_2022` template).
  - `B5-kang2011`: Kang et al. (2011) N₂ 13.56 MHz planar ICP (`kang_2011` template).
  - `B5-swarm`: Korolov / Becker pure Ar swarm transport & planar RF CCP benchmarks (`rf_becker_20pa/40pa/80pa`, `pic_ar_20pa/40pa/80pa`).
  - `B5-pecvd`: Published SiH₄/Ar PECVD deposition rate, wafer uniformity, and precursor utilization datasets (**gated on `L2` licensed collision dataset**).
- **Reporting rule:** Separate (i) numerical discretization error (from mesh refinement), (ii) parameter/closure sensitivity (e.g., sticking $s$, loss $\beta$, wall recombination $\gamma_N$), and (iii) experimental measurement uncertainty.

---

## 3. Locked 12-Point Fairness Checklist

Every external comparison run MUST lock and document all 12 items below. Any deviation invalidates the run as an apples-to-apples benchmark and MUST be flagged in `fairness_deviations`.

| # | Requirement | Locked Specification & Verification Check |
| :-: | :--- | :--- |
| **1** | **Geometry & Boundary Topology** | Exact $(r, z)$ coordinates in metres (`radius`, `wafer_radius`, `gap`, `stage_height`, `window`, `shield_height`, `coil_width/height/standoff`, `rings`, `guard`, `outlet_width`, `inlet_height`). Identical boundary tag partitions (`axis`, `wafer`, `ground`, `inlet`, `exhaust`, `interface`, `insulator`). No undocumented fillets, coil-to-line simplifications, or domain truncations. |
| **2** | **Pressure, Flow, Temperatures & Feed** | Identical operating pressure (Pa), total inlet flow (sccm) and molar composition, inlet gas temperature $T_g$ (K), wall/wafer temperatures $T_w$ (K), `inlet_bc` (`total_species_flux` vs `fixed_mole_fraction`), and `outlet_backflow_policy`. |
| **3** | **Power Reference Plane & RF Convention** | Explicitly lock both the harmonic sign convention ($e^{+i\omega t}$ vs $e^{-i\omega t}$), peak vs RMS field/current phasor normalization (EFEM uses peak phasors, `E_rms` = $|E|/\sqrt{2}$), and exact power reference plane: ICP `icp_power_plane` $\in \{\text{generator}, \text{coil}, \text{absorbed}\}$ with identical `coil_resistance` and `matching_resistance`; SWP/MW `microwave_reference` $\in \{\text{incident}, \text{net}, \text{absorbed}\}$. |
| **4** | **Sheath & Surface Boundary Conditions** | Match wall boundary laws exactly: Bohm ion flux vs drift-diffusion flux, electron thermal/barrier flux, negative-ion barrier, secondary electron emission $\gamma$, wall reflection, surface sticking/loss (`silyl_sticking`, `silyl_loss`, `silyl_non_growth_branch`, `wall_n_recombination`), and active deposition surfaces (`deposition_wall`: `wafer_and_chamber` vs `wafer_only`). |
| **5** | **Identical Cross Sections, Branching & Thermochemistry** | Both codes MUST load identical electron-impact cross sections, heavy-particle reaction rates, stoichiometric branching ratios, Lennard-Jones / transport collision integrals, and NASA/formation enthalpies. Record `collision_raw_sha256` and `collision_normalized_sha256` (and check `L2` gate for SiH₄). Lock EEDF model (`maxwellian` vs `two_term`), energy grid bins, and Coulomb collisions (`off`/`ee`/`ee_ei`). |
| **6** | **Cylindrical $2\pi r$ Integration Weights** | All volume integrals ($\int_\Omega f \, 2\pi r\, dr\, dz$), surface integrals ($\int_\Gamma g \, 2\pi r\, ds$), $L^2$ error norms, power integrals, and species/mass/charge ledgers MUST include the exact axisymmetric Jacobian $2\pi r$. Never compare planar ($dr\,dz$) norms against cylindrical ($2\pi r\,dr\,dz$) norms. |
| **7** | **Wafer Edge Exclusion & Uniformity Formula** | Lock `edge_exclusion` (default $3\text{ mm}$ on $150\text{ mm}$ radius wafer $\Rightarrow r \in [0, 0.147]\text{ m}$) and compute wafer mean deposition $\bar{G}$ and CV ($\sigma_G / \bar{G}$) using **area-weighted** $2\pi r\, dr$ integration on the excluded wafer disk, not unweighted nodal averages. |
| **8** | **Output Observables & Quantitative Tolerances** | Lock the exact list of observables and relative error targets (e.g., $1\%$ and $0.1\%$ for `B0`/`B1`; $1\%$ and $0.5\%$ for `B2`–`B4`) BEFORE running benchmarks. Every run MUST also report conservation audits (EM power balance, global mass, element, charge, and site balance). |
| **9** | **Initial States, Stopping Criteria & Continuation** | Match initial plasma seed (`ne_initial`, `te_initial`), gas state, and nonlinear convergence stopping criterion (explicitly normalize residual definitions across codes—e.g. relative update norm AND discrete PDE residual norm). Disclose any continuation ladder (power ramp, temperature ladder, Anderson history, damping) and include full continuation time in cold-start timing. |
| **10** | **Cold vs Warm Start Accounting** | Report **Cold Start** (clean process start through final converged solution, including meshing, symbolic factorization, EEDF/rate table generation, and continuation) AND **Warm Start** (re-solve from converged checkpoint or cached symbolic/rate structures) as separate fields. Never compare one solver's warm time against another's cold time. |
| **11** | **Memory Measurement Scope** | Measure **isolated process-tree peak RSS** (Windows `PeakWorkingSetSize` across the entire solver process tree, including COMSOL `comsolmphserver` / Java heap + native MUMPS/PARDISO buffers, or Linux `maxrss`/cgroup `memory.peak`). Never report only sparse-matrix array size while omitting direct-solver fill-in or server overhead. |
| **12** | **Hardware, Threads, Solver Backend & Equal-Error Rule** | Run all compared solvers on the **same physical machine**, locked CPU frequency/power plan, locked thread count (`OMP_NUM_THREADS`, MKL/OpenBLAS threads, COMSOL `-np`), disclosing linear solver backend (e.g., SparseLU, MUMPS, PARDISO, SuperLU_DIST, AMG/GMRES), ordering (AMD/ND/METIS), precision (FP64 vs FP32-preconditioned FP64), and iteration counts. **Primary verdict MUST be time & peak RSS at equal output error.** |

### Explicitly Banned Anti-Patterns
- **Banned #1 ("100× at unequal error"):** Claiming speedup from a coarse/loose-tolerance run (e.g., 5% error) against a converged reference run (e.g., 0.1% error).
- **Banned #2 ("Hidden server/warm-up cost"):** Omitting COMSOL LiveLink/server startup, mesh generation, EEDF table construction, or continuation steps from cold-start time or peak RSS.
- **Banned #3 ("Thread/hardware mismatch"):** Running Solver A with 16 OpenMP threads and Solver B single-threaded without explicit thread normalization and single-thread + matched-thread reporting.
- **Banned #4 ("Silent physics downgrade"):** Disabling Maxwell–Stefan diffusion, two-term EEDF, secondary loss channels, or Leontovich walls in one solver to gain speed while keeping them active in the other.
- **Banned #5 ("Unlicensed synthetic claim"):** Reporting `B4-sih4` or `B5-pecvd` physical accuracy using synthetic placeholder cross sections without flagging `L2 = blocked_missing_dataset`.

---

## 4. Machine-Readable External Benchmark JSON Schema

All external benchmark submissions (COMSOL, Elmer, Zapdos, MFEM, and ExtraordinaryFEM) MUST produce a JSON record validated against the schema below.

### 4.1 JSON Schema (Draft 2020-12)

```json
{
  "$schema": "https://json-schema.org/draft/2020-12/schema",
  "$id": "https://extraordinaryfem.local/schemas/external_benchmark_v1.json",
  "title": "ExtraordinaryFEM External Benchmark Record (B0-B5)",
  "type": "object",
  "required": [
    "schema_version",
    "benchmark_id",
    "stage",
    "case_name",
    "timestamp_utc",
    "solver",
    "hardware",
    "fairness_contract",
    "data_fidelity",
    "reference",
    "refinement_runs",
    "equal_error_summary"
  ],
  "additionalProperties": false,
  "properties": {
    "schema_version": { "const": 1 },
    "benchmark_id": { "type": "string", "minLength": 4 },
    "stage": { "enum": ["B0", "B1", "B2", "B3", "B4", "B5"] },
    "case_name": { "type": "string", "minLength": 2 },
    "timestamp_utc": { "type": "string", "format": "date-time" },
    "solver": {
      "type": "object",
      "required": ["name", "version", "discretization", "linear_solver", "precision", "threads"],
      "properties": {
        "name": { "enum": ["ExtraordinaryFEM", "COMSOL", "Elmer", "Zapdos", "MFEM", "Other"] },
        "version": { "type": "string" },
        "git_commit_or_build": { "type": "string" },
        "discretization": { "type": "string" },
        "linear_solver": { "type": "string" },
        "ordering": { "type": "string" },
        "precision": { "enum": ["FP64", "FP64_FP32_PRECOND", "MIXED"] },
        "threads": { "type": "integer", "minimum": 1 }
      }
    },
    "hardware": {
      "type": "object",
      "required": ["os", "cpu_model", "physical_cores", "ram_gb"],
      "properties": {
        "os": { "type": "string" },
        "cpu_model": { "type": "string" },
        "physical_cores": { "type": "integer", "minimum": 1 },
        "ram_gb": { "type": "number", "exclusiveMinimum": 0 },
        "gpu_model": { "type": ["string", "null"] }
      }
    },
    "fairness_contract": {
      "type": "object",
      "required": [
        "geometry_hash_sha256",
        "power_reference_plane",
        "rf_phasor_convention",
        "cylindrical_2pi_r_weights",
        "edge_exclusion_m",
        "memory_scope",
        "cold_vs_warm_separated",
        "checklist_12_verified",
        "fairness_deviations"
      ],
      "properties": {
        "geometry_hash_sha256": { "type": "string", "pattern": "^[0-9a-f]{64}$" },
        "power_reference_plane": { "enum": ["generator", "coil", "absorbed", "incident", "net", "not_applicable"] },
        "rf_phasor_convention": { "enum": ["exp_plus_iwt_peak", "exp_minus_iwt_peak", "exp_plus_iwt_rms", "not_applicable"] },
        "cylindrical_2pi_r_weights": { "const": true },
        "edge_exclusion_m": { "type": "number", "minimum": 0 },
        "sheath_bc_id": { "type": "string" },
        "inlet_bc": { "type": "string" },
        "outlet_backflow_policy": { "type": "string" },
        "memory_scope": { "enum": ["isolated_process_tree_peak_rss_mb"] },
        "cold_vs_warm_separated": { "const": true },
        "checklist_12_verified": { "type": "boolean" },
        "fairness_deviations": { "type": "array", "items": { "type": "string" } }
      }
    },
    "data_fidelity": {
      "type": "object",
      "required": ["l2_gate_status", "collision_dataset_id", "collision_raw_sha256", "collision_normalized_sha256"],
      "properties": {
        "l2_gate_status": { "enum": ["not_applicable", "passed_licensed_registered", "blocked_missing_dataset"] },
        "collision_dataset_id": { "type": ["string", "null"] },
        "collision_dataset_version": { "type": ["string", "null"] },
        "collision_raw_sha256": { "type": ["string", "null"], "pattern": "^[0-9a-f]{64}$" },
        "collision_normalized_sha256": { "type": ["string", "null"], "pattern": "^[0-9a-f]{64}$" }
      }
    },
    "reference": {
      "type": "object",
      "required": ["kind", "description", "values"],
      "properties": {
        "kind": { "enum": ["analytic", "semi_analytic", "high_order_fine_mesh", "experimental"] },
        "description": { "type": "string" },
        "values": { "type": "object", "additionalProperties": { "type": "number" } }
      }
    },
    "refinement_runs": {
      "type": "array",
      "minItems": 1,
      "items": {
        "type": "object",
        "required": [
          "level_id",
          "dofs",
          "nnz",
          "cold_wall_s",
          "warm_wall_s",
          "peak_rss_mb",
          "errors",
          "conservation"
        ],
        "properties": {
          "level_id": { "type": "string" },
          "h_max_m": { "type": "number", "exclusiveMinimum": 0 },
          "elements": { "type": "integer", "minimum": 1 },
          "dofs": { "type": "integer", "minimum": 1 },
          "free_dofs": { "type": "integer", "minimum": 1 },
          "nnz": { "type": "integer", "minimum": 0 },
          "nonlinear_iterations": { "type": "integer", "minimum": 0 },
          "linear_iterations": { "type": "integer", "minimum": 0 },
          "cold_wall_s": { "type": "number", "minimum": 0 },
          "warm_wall_s": { "type": ["number", "null"], "minimum": 0 },
          "sub_timings_s": { "type": "object", "additionalProperties": { "type": "number" } },
          "peak_rss_mb": { "type": "number", "exclusiveMinimum": 0 },
          "observables": { "type": "object", "additionalProperties": { "type": "number" } },
          "errors": { "type": "object", "additionalProperties": { "type": "number" } },
          "conservation": { "type": "object", "additionalProperties": { "type": "number" } }
        }
      }
    },
    "equal_error_summary": {
      "type": "array",
      "items": {
        "type": "object",
        "required": ["metric", "target_rel_err", "dofs", "cold_wall_s", "peak_rss_mb", "extrapolated"],
        "properties": {
          "metric": { "type": "string" },
          "target_rel_err": { "type": "number", "exclusiveMinimum": 0 },
          "dofs": { "type": "number", "exclusiveMinimum": 0 },
          "nnz": { "type": "number", "minimum": 0 },
          "cold_wall_s": { "type": "number", "exclusiveMinimum": 0 },
          "warm_wall_s": { "type": ["number", "null"], "minimum": 0 },
          "peak_rss_mb": { "type": "number", "exclusiveMinimum": 0 },
          "extrapolated": { "type": "boolean" }
        }
      }
    }
  }
}
```

### 4.2 Concrete Template Instance (`B1` Frozen-Plasma ICP Comparison)

External solvers (COMSOL, Elmer, MFEM) submit the identical JSON schema with their own `"solver.name"`, `"solver"`, `"refinement_runs"`, and `"equal_error_summary"` fields populated. Below is an honest example populated from `validation/phase4b_em_p2_results.json` for `ExtraordinaryFEM`:

```json
{
  "schema_version": 1,
  "benchmark_id": "b1-icp-sih4-ar-frozen-2026-12-17",
  "stage": "B1",
  "case_name": "icp_sih4_ar_frozen_drude_13p56mhz",
  "timestamp_utc": "2026-12-17T03:40:00Z",
  "solver": {
    "name": "ExtraordinaryFEM",
    "version": "Phase 4B-1 standalone em_p2.hpp",
    "git_commit_or_build": "87b7851",
    "discretization": "P2 axisymmetric A_phi Lagrange triangles",
    "linear_solver": "Eigen::SparseLU",
    "ordering": "COLAMD",
    "precision": "FP64",
    "threads": 1
  },
  "hardware": {
    "os": "Windows 11 Pro x86_64",
    "cpu_model": "Recorded identically for all compared solvers",
    "physical_cores": 8,
    "ram_gb": 32.0,
    "gpu_model": null
  },
  "fairness_contract": {
    "geometry_hash_sha256": "0000000000000000000000000000000000000000000000000000000000000000",
    "power_reference_plane": "coil",
    "rf_phasor_convention": "exp_plus_iwt_peak",
    "cylindrical_2pi_r_weights": true,
    "edge_exclusion_m": 0.003,
    "sheath_bc_id": "not_applicable_b1_frozen_em",
    "inlet_bc": "not_applicable",
    "outlet_backflow_policy": "not_applicable",
    "memory_scope": "isolated_process_tree_peak_rss_mb",
    "cold_vs_warm_separated": true,
    "checklist_12_verified": true,
    "fairness_deviations": []
  },
  "data_fidelity": {
    "l2_gate_status": "not_applicable",
    "collision_dataset_id": null,
    "collision_dataset_version": null,
    "collision_raw_sha256": null,
    "collision_normalized_sha256": null
  },
  "reference": {
    "kind": "high_order_fine_mesh",
    "description": "ExtraordinaryFEM standalone P2 subdiv=16 (144129 DOFs, |dP|/P_in=1.70e-15)",
    "values": {
      "P_abs_W": 16086.8089,
      "Z_coil_re_ohm": 3.2174,
      "Z_coil_im_ohm": 132.9377
    }
  },
  "refinement_runs": [
    {
      "level_id": "subdiv_1",
      "h_max_m": 0.027528,
      "elements": 280,
      "dofs": 609,
      "free_dofs": 513,
      "nnz": 5341,
      "nonlinear_iterations": 0,
      "linear_iterations": 1,
      "cold_wall_s": 0.002253,
      "warm_wall_s": 0.001969,
      "sub_timings_s": { "assembly": 0.000467, "analyze": 0.000313, "factor": 0.001134, "solve": 0.000055 },
      "peak_rss_mb": 5.79,
      "observables": { "P_abs_W": 16104.923, "Z_coil_re_ohm": 3.2210, "Z_coil_im_ohm": 130.4705 },
      "errors": { "L2_E_plasma_rel": 0.002991, "L2_Q_plasma_rel": 0.004631, "dP_abs_rel": 0.001126, "dZ_coil_rel": 0.018554 },
      "conservation": { "em_power_balance_rel_err": 7.91e-16 }
    }
  ],
  "equal_error_summary": [
    {
      "metric": "L2_Q_plasma_rel",
      "target_rel_err": 0.001,
      "dofs": 1640.5,
      "nnz": 15918.1,
      "cold_wall_s": 0.00795,
      "warm_wall_s": null,
      "peak_rss_mb": 9.22,
      "extrapolated": false
    }
  ]
}
```
