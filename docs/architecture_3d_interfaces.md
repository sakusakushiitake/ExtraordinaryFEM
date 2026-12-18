# 3D Non-Axisymmetric Matrix-Free High-Order FEM Architecture & Interface Specification

**Status:** Phase 4B-1 Architectural Specification (Advisor #5 §12.3)  
**Scope:** Concrete C++20 interface contracts across 8 architectural seams that unify ExtraordinaryFEM's existing 2D axisymmetric kernels (`core/electromagnetics.cpp`, `core/em_p2.hpp`, `core/reacting_domain.hpp`) with a future 3D non-axisymmetric matrix-free high-order FEM solver—without rewriting production 2D code today.

---

## 1. Architectural Motivation & Core Separation

### 1.1 Why 2D Axisymmetric Scalar $A_\phi$ P2 ≠ 3D Vector Maxwell $H(\mathrm{curl})$

In 2D axisymmetry ($m=0$, $\partial_\phi \equiv 0$), the TE polarization decouples cleanly into a **single scalar azimuthal potential** $A_\phi(r, z)$ ($E_\phi = -i\omega A_\phi$), governed by an $H^1_r$-conforming elliptic/Helmholtz weak form with essential axis condition $A_\phi|_{r=0} = 0$ (as implemented in `core/electromagnetics.cpp::Wave::te` for P1 and `core/em_p2.hpp` for P1/P2). Because $\nabla \cdot (A_\phi \hat e_\phi) \equiv 0$ identically by symmetry, standard scalar $C^0$ Lagrange elements ($P_1, P_2$) are exact and spurious-mode-free.

In **3D non-axisymmetric reactors** (azimuthally discrete ICP coil leads/bridges, discrete SWP slot antennas, asymmetric gas injection/pumping ports, eccentric wafer/ring hardware), $\mathbf{E}(x,y,z)$ is a full 3-component vector field satisfying:

$$\nabla \times \left(\mu_r^{-1} \nabla \times \mathbf{E}\right) + i\omega\mu_0 \sigma_{\text{tot}}(\mathbf{x})\, \mathbf{E} = -i\omega\mu_0 \mathbf{J}_{\text{imp}}(\mathbf{x}), \qquad \mathbf{E} \in H(\mathrm{curl}, \Omega).$$

Naive vector $H^1$ Lagrange elements ($[P_p]^3$ or $[Q_p]^3$) **fail fundamentally** on 3D Maxwell curl–curl problems:
1. **Spurious non-physical eigenmodes** pollute the spectrum because the discrete gradient nullspace $\nabla H^1_h$ is not captured inside the element space.
2. **Material interfaces & re-entrant metal corners** require tangential continuity ($\hat n \times \mathbf{E}$ continuous) while permitting **discontinuous normal components** ($\hat n \cdot \mathbf{E}$ jumps across quartz/vacuum/plasma boundaries and diverges at sharp metallic corners—which $C^0$ vector Lagrange artificially suppresses, causing non-convergent fields!).
3. **Preconditioning requires the discrete de Rham sequence:**

$$H^1_h \xrightarrow{\;\nabla\;} H(\mathrm{curl})_h \xrightarrow{\;\nabla\times\;} H(\mathrm{div})_h \xrightarrow{\;\nabla\cdot\;} L^2_h.$$

Accordingly, ExtraordinaryFEM enforces a **strict architectural boundary**:
- **2D axisymmetric TE/TM** remains scalar $H^1_r$ (`P1`/`P2` in `core/em_p2.hpp` and `Wave::te`/`Wave::tm`), whereas
- **3D non-axisymmetric EM** MUST use **Nédélec $H(\mathrm{curl})$ edge elements** (first-kind $ND_p$ on hexahedra/tetrahedra with canonical edge/face orientations, tangential-only DOFs, and Auxiliary-Space Maxwell / Hiptmair–Xu preconditioning).

### 1.2 Where High-Order FEM Helps vs Where Monotone FV/SG Remains Critical

| Physics Subsystem | High-Order Matrix-Free FEM Suitability | Recommended Discretization Strategy |
| :--- | :--- | :--- |
| **3D Vector EM (ICP, SWP, RF cavities)** | **High** — suppresses wave phase dispersion, resolves skin layers & curved quartz windows with far fewer DOFs; sum-factored hex $ND_p$ avoids $O(N^{1.5\text{–}2})$ 3D sparse LU fill-in. | Matrix-free tensor-product hex $ND_p$ ($p=2\text{–}4$) + LOR/AMS + $p$-MG. |
| **2D Axisymmetric EM** | **Moderate (accuracy), Low (coupled R1 speed)** — Phase 4B-1 proves 4.8×–11.4× EM speedup at 1%–0.1% $L^2(Q)$ (with 1% $L^2(Q)$ extrapolated for P2 since `subdiv=1` already reaches 0.463%, and 0.1% strictly bracketed at 11.42×), but EM is only 4–8% of R1 E2 time (Amdahl bound 1.04×–1.08×). | Keep P1 for fast R1 baseline; opt-in P2 when high EM/skin accuracy on coarse transport mesh is needed. |
| **Smooth Thermal Conduction & Elliptic Poisson** | **High** (away from unresolved Debye sheaths). | $Q_p$/$P_p$ FEM or LOR-preconditioned matrix-free $H^1$. |
| **Charged Drift-Diffusion & Electronegative Fronts** | **Poor for naive $C^0$ Lagrange** — steep Ar/O₂ electronegativity fronts ($\alpha_0, \alpha_s$) and exponential sheaths trigger Gibbs undershoots ($n_e < 0, n_- < 0$) that crash Boltzmann/chemistry evaluations. | Retain **monotone Scharfetter–Gummel (SG) FV** or bound-preserving hybridized FV/DG. |
| **Stiff Neutral Reacting Flow (SiH₄ PECVD, MS Diffusion)** | **Poor for unstabilized high-order $C^0$** — must strictly preserve $Y_k \ge 0$, $\sum_k Y_k = 1$, exact element fluxes (Si/H/Ar), Stefan blowing, and surface site conservation $\sum_m \theta_m = 1$. | Retain **conservative finite-volume** transport + Maxwell–Stefan face fluxes (`core/reacting_domain.hpp`). |

The 8 interface seams below are therefore explicitly designed for **hybrid multiphysics coupling**: matrix-free high-order 3D EM coupled conservatively to monotone FV/SG plasma and reacting-flow solvers.

---

## 2. Eight C++20 Architectural Seams

All interfaces reside in a clean future namespace `ef::fem3d` (header-only contracts, C++20 `std::span`, non-owning views in hot kernels, explicit RAII ownership for buffers, zero hidden global state).

```mermaid
flowchart LR
    G["1. Geometry / Mapping"] --> FL["2. FieldLayout"]
    G --> OP["3. Operator (PA / MF)"]
    FL --> OP
    MAT["4. Material / Coefficient"] --> OP
    OP --> PC["6. Preconditioner (LOR / p-MG / AMS)"]
    OP --> TR["5. Transfer (Conservative Projection)"]
    TR --> AU["7. ConservationAudit"]
    EX["8. Execution / Profile"] -.-> OP
    EX -.-> PC
    EX -.-> TR
```

### Seam 1 — `Geometry / Mapping`

**Responsibility:** Encapsulates reference-to-physical coordinate mapping $\mathbf{x}(\boldsymbol{\xi})$, Jacobian $J = \partial \mathbf{x}/\partial\boldsymbol{\xi}$, inverse-transpose $J^{-\top}$ (for covariant Piola mapping of $H(\mathrm{curl})$ and gradients), metric weight $w_q^{\text{phys}}$, and boundary patch geometry. Unifies 2D axisymmetric ($w_q^{\text{phys}} = 2\pi r(\boldsymbol{\xi}_q)\,|\det J|\,w_q$) and 3D Cartesian ($w_q^{\text{phys}} = |\det J|\,w_q$).

**Ownership & Invariants:**
- Owns element geometry factors in Structure-of-Arrays (SoA) layout on the target execution space (`Host` or `Device`).
- Invariant: `detJ > 0` at every quadrature point; for `Axisymmetric2D`, `r_q > 0` at every interior quadrature point (strictly interior Dunavant/Gauss rules, matching `core/em_p2.hpp`).

```cpp
namespace ef::fem3d {

enum class CoordSystem : uint8_t { Axisymmetric2D, Cartesian3D };
enum class CellType    : uint8_t { Tri2D, Quad2D, Tet3D, Hex3D };

struct GeometryFactorsView {
    CoordSystem coord_sys;
    CellType    cell_type;
    int32_t     n_elems;
    int32_t     n_qpts_per_elem;
    int32_t     dim; // 2 or 3
    // SoA views sized [n_elems * n_qpts_per_elem * ...]
    std::span<const double> x_phys;     // [dim, q, e]
    std::span<const double> jac_inv_t;  // [dim, dim, q, e] (J^{-T})
    std::span<const double> weight;     // [q, e]: includes |det J| * w_q (* 2*pi*r in 2D axi)
};

struct BoundaryPatchView {
    int32_t                 patch_tag;
    int32_t                 n_faces;
    int32_t                 n_qpts_per_face;
    std::span<const int32_t> elem_ids;
    std::span<const int8_t>  local_face_ids;
    std::span<const double>  x_phys;    // [dim, fq, f]
    std::span<const double>  normal;    // outward unit normal [dim, fq, f]
    std::span<const double>  area_w;    // includes surface Jacobian * w_fq (* 2*pi*r in 2D axi)
};

struct GeometryMapping {
    virtual ~GeometryMapping() = default;
    virtual CoordSystem coord_system() const noexcept = 0;
    virtual GeometryFactorsView volume_factors(int32_t region_id) const = 0;
    virtual BoundaryPatchView   boundary_patch(int32_t patch_tag) const = 0;
    virtual uint64_t            geometry_hash() const noexcept = 0; // immutable topology/coord digest
};

} // namespace ef::fem3d
```

---

### Seam 2 — `FieldLayout`

**Responsibility:** Defines finite-element space topology, DOF numbering across vertices/edges/faces/cells/quadrature points, canonical orientation signs for vector elements ($H(\mathrm{curl}), H(\mathrm{div})$), essential (Dirichlet) DOF masks, and gather/scatter maps between true global DOFs (`T-vector`), local-process DOFs (`L-vector`), and element-local DOFs (`E-vector`).

**Ownership & Invariants:**
- Owns connectivity and restriction/prolongation index tables; immutable after construction.
- Invariant: for `Hcurl`, every shared edge/face carries an explicit sign $\in \{+1, -1\}$ so global tangential continuity holds identically across element boundaries; `essential_mask[d] == 1` marks axis ($r=0$ in 2D) and PEC DOFs.

```cpp
namespace ef::fem3d {

enum class SpaceFamily : uint8_t { H1_Nodal, Hcurl_Nedelec, Hdiv_RT, L2_DG, Quadrature };

struct FieldLayout {
    SpaceFamily family = SpaceFamily::H1_Nodal;
    int32_t     order  = 1;            // polynomial degree p >= 1
    int32_t     vdim   = 1;            // vector components (1 for scalar H1 or scalar-DOF Hcurl)
    int32_t     n_true_dofs  = 0;      // global unique DOFs (T-vector)
    int32_t     n_free_dofs  = 0;      // T-vector minus essential Dirichlet DOFs
    int32_t     n_elem_dofs  = 0;      // DOFs per element (e.g., 6 for P2 tri, 3*p*(p+1)^2 for hex ND_p)

    // Entity-stratified offsets into T-vector [0..n_true_dofs)
    std::array<int32_t, 5> entity_offsets{}; // [vert, edge, face, cell, end]

    // Element gather map: elem_dofs[e * n_elem_dofs + i] -> T-vector index
    // elem_signs[e * n_elem_dofs + i] -> +1 or -1 (always +1 for H1/L2; canonical orientation for Hcurl/Hdiv)
    std::vector<int32_t> elem_dofs;
    std::vector<int8_t>  elem_signs;
    std::vector<uint8_t> essential_mask; // 1 = constrained (axis / PEC / Dirichlet)

    // Gather T-vector -> E-vector (applying signs) and transpose scatter E-vector -> T-vector
    virtual ~FieldLayout() = default;
    virtual void gather_to_elem(std::span<const double> t_vec, std::span<double> e_vec) const = 0;
    virtual void scatter_add_from_elem(std::span<const double> e_vec, std::span<double> t_vec) const = 0;
};

} // namespace ef::fem3d
```

---

### Seam 3 — `Operator`

**Responsibility:** Evaluates discrete nonlinear residuals, matrix-free linear actions `y = A(x)` (real or complex), and exact Jacobian-vector products `dy = J(x) dx`. Supports **Partial Assembly (PA)** where geometry + material tensors are cached at quadrature points (`q_data`), eliminating $O(p^6)$ global sparse matrix assembly for high-order 3D hex elements while optionally exposing a sparse matrix / LOR assembly hook for low-order direct solves or preconditioners.

**Ownership & Invariants:**
- Borrows `GeometryMapping`, `FieldLayout`, and `MaterialEvaluator`; owns only its `q_data` buffer and scratch element buffers.
- Invariant: `apply` and `jvp` are strictly side-effect-free (thread-safe const calls once `update_state` completes) and enforce homogeneous essential BCs on constrained DOFs identically.

```cpp
namespace ef::fem3d {

template <class Scalar> // double or std::complex<double>
struct Operator {
    virtual ~Operator() = default;
    virtual const FieldLayout& domain_layout() const noexcept = 0;
    virtual const FieldLayout& range_layout()  const noexcept = 0;

    // Refresh quadrature-point PA tensors (q_data) from updated material/state coefficients.
    virtual void update_qdata(const class MaterialEvaluator& mat, double omega_or_dt) = 0;

    // Nonlinear residual r = F(x) (for linear EM: r = A*x - b).
    virtual void residual(std::span<const Scalar> x, std::span<Scalar> r) const = 0;

    // Matrix-free linear operator action y = A * x (and adjoint y = A^H * x).
    virtual void apply(std::span<const Scalar> x, std::span<Scalar> y) const = 0;
    virtual void apply_adjoint(std::span<const Scalar> x, std::span<Scalar> y) const = 0;

    // Exact Jacobian-vector product dy = (dF/dx)|_x * dx.
    virtual void jvp(std::span<const Scalar> x,
                     std::span<const Scalar> dx,
                     std::span<Scalar> dy) const = 0;

    // Optional diagonal extraction (for Jacobi / Chebyshev smoothers).
    virtual void assemble_diagonal(std::span<Scalar> diag) const = 0;
};

} // namespace ef::fem3d
```

---

### Seam 4 — `Material / Coefficient`

**Responsibility:** Provides CPU/GPU-agnostic batched evaluation of pointwise constitutive properties (EM complex conductivity $\sigma_{\text{tot}}$, $\mu_r^{-1}$, surface admittance $Y_s$; neutral mixture transport $\mu, D_{ij}, \lambda, c_p$; plasma rate coefficients) at quadrature points without exposing solver-specific data structures to physics models.

**Ownership & Invariants:**
- Stateless or read-only snapshot of thermodynamic/EEDF/plasma state tables; zero heap allocations inside `eval_*` calls so kernels port directly to OpenMP SIMD or GPU device lambdas.

```cpp
namespace ef::fem3d {

struct EmPointwiseOut {
    std::span<double>               inv_mu_r;   // [n_pts]
    std::span<std::complex<double>> sigma_tot;  // [n_pts]: sigma_p + sigma_c + i*w*eps0*er*(1 - i*tanD)
    std::span<std::complex<double>> j_imp;      // [n_pts * dim] impressed current density
};

struct MaterialEvaluator {
    virtual ~MaterialEvaluator() = default;

    // Batched evaluation at quadrature points for a region (SoA layout).
    virtual void eval_em_volume(int32_t region_id,
                                double omega,
                                std::span<const double> x_phys, // [dim * n_pts]
                                EmPointwiseOut out) const = 0;

    virtual std::complex<double> eval_surface_admittance(int32_t patch_tag,
                                                         double omega) const = 0;
};

} // namespace ef::fem3d
```

---

### Seam 5 — `Transfer` (Conservative Cross-Mesh / Cross-Order / Cross-Physics Projection)

**Responsibility:** Bridges mismatched discretizations: e.g., high-order 3D hex $ND_p$ EM mesh $\leftrightarrow$ monotone FV/SG plasma transport mesh, or 2D P2 EM (`core/em_p2.hpp`) $\leftrightarrow$ 2D P1/FV reacting domain (`core/reacting_domain.hpp::ElectromagneticProvider`).

**Ownership & Invariants:**
- Precomputes sparse mortar / quadrature-coupled transfer operators once per mesh pair.
- **Strict conservation invariants:**
  1. **Total absorbed power invariance:** $\int_{\Omega_{\text{transport}}} Q_{\text{tr}}\, dV = \int_{\Omega_{\text{EM}}} Q_{\text{EM}}\, dV$ to $< 10^{-13}$ relative error (dual-lumped adjoint restriction $V_c Q_c = P^\top V_f Q_f$, generalizing `docs/waves.md` and `core/reacting_domain.hpp::ElectromagneticProvider`).
  2. **Positivity preservation:** $Q_{\text{EM}}(\mathbf{x}) \ge 0 \implies Q_{\text{tr},i} \ge 0$ everywhere (no negative heating from high-order $L^2$ projection overshoot; use positive quadrature weights or flux-corrected/lumped restriction for non-negative sources).
  3. **Conductivity prolongation:** Smoothly maps nodal/cell plasma state $(n_e, \nu_m, T_e)$ onto EM quadrature points while preserving $\operatorname{Re}(\sigma_p) \ge 0$ (passive medium guarantee!).

```cpp
namespace ef::fem3d {

struct TransferAudit {
    double source_integral = 0.0;
    double target_integral = 0.0;
    double rel_conservation_err = 0.0;
    double min_target_value = 0.0;
};

struct FieldTransfer {
    virtual ~FieldTransfer() = default;

    // Prolong plasma state (e.g., ne, nu_m, or complex sigma_p) from transport -> EM quadrature points.
    virtual void prolong_to_em_qpts(std::span<const double> transport_field,
                                    std::span<double> em_qpt_field) const = 0;

    // Conservatively restrict non-negative absorbed power density Q [W/m^3] from EM qpts -> transport cells/nodes.
    // Guarantees integral conservation and non-negativity.
    virtual TransferAudit restrict_power_density(std::span<const double> em_qpt_Q,
                                                 std::span<double> transport_Q) const = 0;
};

// Compatibility adapter to ExtraordinaryFEM's existing core/reacting_domain.hpp seam:
//   struct ElectromagneticProvider {
//       virtual Vec absorbed_W_m3(const DomainGeometry&, const CoupledState&) const = 0;
//   };
// A 2D-P2 or 3D-ND_p EM solver implements ElectromagneticProvider by invoking
// FieldTransfer::prolong_to_em_qpts -> EM solve -> FieldTransfer::restrict_power_density.

} // namespace ef::fem3d
```

---

### Seam 6 — `Preconditioner`

**Responsibility:** Decouples Krylov solvers (GMRES, FGMRES, BiCGStab, MINRES, PCG) from preconditioner construction, update, and reuse across nonlinear plasma iterations and frequency/power continuation steps.

**Supported Algorithmic Families:**
- **LOR (Low-Order-Refined):** Build a spectrally equivalent $p=1$ sparse matrix on the Gauss–Lobatto sub-grid of the high-order $Q_p / ND_p$ mesh (same DOF count, $O(1)$ NNZ per row!), then apply AMG (for $H^1$) or **AMS / Hiptmair–Xu** (for $H(\mathrm{curl})$).
- **$p$-Multigrid ($p$-MG):** Coarsen polynomial order $p \to p/2 \to 1$ using matrix-free Chebyshev/patch smoothers on high levels and LOR-AMG/AMS or direct sparse LU on $p=1$.
- **Block Schur / Auxiliary Space:** Block-triangular or Schur-complement preconditioners for coupled EM–plasma pressure or Poisson–drift-diffusion systems (extending EFEM's existing `schur_amg` and FP32-factored charge preconditioners).

```cpp
namespace ef::fem3d {

enum class ReusePolicy : uint8_t { RebuildAlways, ReuseSymbolic, ReuseNumericUntilStagnation };

template <class Scalar>
struct Preconditioner {
    virtual ~Preconditioner() = default;

    // One-time symbolic setup (mesh topology, LOR graph, discrete gradient G: H1 -> Hcurl for AMS).
    virtual void build(const Operator<Scalar>& op, const FieldLayout& layout) = 0;

    // Refresh numeric entries/smoothers when plasma conductivity or state changes.
    virtual void update(const Operator<Scalar>& op, ReusePolicy policy) = 0;

    // Apply z = M^{-1} r (const, thread-safe).
    virtual void apply(std::span<const Scalar> r, std::span<Scalar> z) const = 0;

    virtual int64_t memory_bytes() const noexcept = 0;
};

} // namespace ef::fem3d
```

---

### Seam 7 — `ConservationAudit`

**Responsibility:** Computes exact, machine-precision global and per-subdomain balance ledgers directly from the discrete operators and oriented boundary faces:
- **EM Power Ledger:** $P_{\text{in}} = -\frac{1}{2}\operatorname{Re}\int \mathbf{E}\cdot\mathbf{J}_{\text{imp}}^*\,dV$ vs $P_{\text{plasma}} + P_{\text{diel}} + P_{\text{cond}} + P_{\text{wall}} + P_{\text{port}}$ (matching `core/em_p2.hpp` where $|\Delta P|/P_{\text{in}} < 10^{-14}$).
- **Mass / Element / Charge / Site Ledgers:** Oriented face fluxes $\sum_{f\in\partial\Omega_k} \mathbf{F}_f\cdot\hat n_f\, A_f$ balanced against volume sources and surface wall reactions (`core/reacting_domain.hpp`).

```cpp
namespace ef::fem3d {

struct LedgerEntry {
    std::string name;      // e.g., "em_power_W", "mass_kg_s", "element_Si_mol_s", "charge_A"
    double      inflow;
    double      outflow;
    double      volume_source;
    double      residual;
    double      rel_error; // |residual| / max(|inflow|, |outflow|, |volume_source|, 1e-30)
};

struct ConservationAudit {
    virtual ~ConservationAudit() = default;
    virtual std::vector<LedgerEntry> audit_all() const = 0;
    virtual bool passes_tolerances(double em_tol = 1.0e-11, double mass_tol = 1.0e-10) const = 0;
};

} // namespace ef::fem3d
```

---

### Seam 8 — `Execution / Profile`

**Responsibility:** Encapsulates execution backend (CPU serial, CPU OpenMP, future single-GPU CUDA/HIP/SYCL), deterministic floating-point reduction policy, granular sub-timing, and isolated OS memory telemetry. Ensures results remain bit-/tolerance-reproducible across parallel thread counts and feeds directly into `docs/external_benchmark_protocol.md` JSON records.

```cpp
namespace ef::fem3d {

enum class ExecBackend    : uint8_t { CpuSerial, CpuOpenMP, GpuSingle };
enum class ReductionMode  : uint8_t { FastUnordered, DeterministicOrdered };

struct ProfileTimers {
    double geometry_ms      = 0.0;
    double qdata_update_ms  = 0.0;
    double op_apply_ms      = 0.0;
    double precond_setup_ms = 0.0;
    double precond_apply_ms = 0.0;
    double transfer_ms      = 0.0;
    double audit_ms         = 0.0;
    int64_t op_apply_calls  = 0;
    int64_t peak_rss_bytes  = 0;
    int64_t device_peak_bytes = 0;
};

struct ExecutionContext {
    ExecBackend   backend        = ExecBackend::CpuSerial;
    ReductionMode reduction_mode = ReductionMode::DeterministicOrdered;
    int32_t       num_threads    = 1;
    int32_t       device_id      = -1;
    ProfileTimers profile{};

    // Deterministic global inner product (host or device) obeying reduction_mode.
    virtual ~ExecutionContext() = default;
    virtual std::complex<double> inner_product(std::span<const std::complex<double>> a,
                                               std::span<const std::complex<double>> b) const = 0;
    virtual void synchronize() const = 0;
};

} // namespace ef::fem3d
```

---

## 3. Hexahedral Matrix-Free High-Order FEM Roadmap

When 3D non-axisymmetric EM becomes a funded milestone (post-Phase 4B), assembling a global sparse matrix for $p \ge 2$ on 3D hexahedra is prohibitive: a single $Q_p$ / $ND_p$ hex element has $O(p^3)$ DOFs, so an element matrix has $O(p^6)$ entries and 3D sparse LU fill-in scales as $O(N^2)$ in FLOPs and $O(N^{4/3})$ in memory. The proven matrix-free roadmap (MFEM / libCEED / deal.II paradigm) eliminates this bottleneck in 5 staged steps:

1. **Tensor-Product Reference Basis & Quadrature:** Use 1D Gauss–Lobatto–Legendre (GLL) nodal bases for $H^1$ ($Q_p$) and paired 1D GLL + Gauss–Legendre (GL) bases for $H(\mathrm{curl})$ ($ND_p$, degree $p-1$ along the component direction and degree $p$ in the two transverse directions), evaluated at $(p+1)^3$ or $(p+2)^3$ tensor-product quadrature points.
2. **Sum Factorization:** Factor 3D element interpolation and curl operations into three sequential 1D contractions along $(\xi, \eta, \zeta)$:
   - Reduces per-element operator cost from $O(p^6)$ to $O(p^4)$ FLOPs — i.e., **$O(p)$ FLOPs per DOF**!
   - Fits element working sets inside CPU L1 cache / GPU shared memory.
3. **Partial Assembly (`PA`):** Store only symmetric $3\times 3$ metric-weighted material tensors at quadrature points (`q_data`, $O(p^3)$ bytes/element instead of $O(p^6)$ sparse entries). Updating $\sigma_{\text{plasma}}(\mathbf{x})$ during a coupled plasma iteration refreshes `q_data` in $O(N)$ memory-bandwidth time without touching any sparse graph!
4. **Spectrally Equivalent Preconditioning ($p$-MG + LOR-AMS):**
   - High-order levels ($p \to 1$): matrix-free $p$-multigrid with Chebyshev-accelerated Jacobi or additive Schwarz patch smoothers.
   - Base level ($p=1$) or full LOR mesh: Low-Order-Refined sparse $ND_1$ matrix on the GLL sub-hexahedra, preconditioned by **Auxiliary-Space Maxwell Solver (AMS / Hiptmair–Xu)** using the exact discrete gradient matrix $G: Q_1 \to ND_1$ and scalar AMG on the nodal Poisson auxiliary space!
5. **Single-GPU Residency (Optional Later Stage):** Keep `T-vector`, `E-vector`, `q_data`, and Krylov basis vectors permanently resident in GPU HBM; fuse `gather -> sum-factorized curl -> q_data contraction -> sum-factorized transpose -> scatter` into one kernel per element batch so host–device PCIe transfers occur only for global scalars and periodic diagnostics.

### Complexity Comparison (3D Hex $ND_p$ Maxwell, $N_{\text{elem}}$ Elements, Degree $p$)

| Strategy | Storage / Element | MatVec FLOPs / Element | Memory Bandwidth / DOF | Preconditioner |
| :--- | :---: | :---: | :---: | :--- |
| **Assembled Sparse Matrix + Direct LU** | $O(p^6)$ + $O(N^{4/3})$ fill | $O(p^6)$ | Prohibitive for $p \ge 2$ in 3D | None (exact) |
| **Assembled Sparse Matrix + AMS** | $O(p^6)$ | $O(p^6)$ | High ($O(p^3)$ entries/DOF) | AMS on $ND_p$ |
| **Matrix-Free PA + Sum Factorization + LOR-AMS** | $O(p^3)$ (`q_data`) | $O(p^4)$ ($O(p)$/DOF) | Minimal ($O(1)$ / DOF) | $p$-MG + LOR-AMS ($O(1)$ iters) |

---

## 4. Explicit Non-Goals (DO NOT Build Now — Advisor #5 §12.3)

To protect engineering focus, verification discipline, and zero-regression stability of ExtraordinaryFEM's validated 2D axisymmetric kernels, the following items are **explicitly out of scope** for Phase 4B and MUST NOT be built prematurely:

1. **NO 2D-to-3D rewrite of existing production kernels:** Do not rewrite `core/electromagnetics.cpp`, `core/reacting_flow.cpp`, `core/electronegative.hpp`, `core/general_plasma.cpp`, `core/coupled_driver.cpp`, or `core/transport.cpp` into 3D or abstract templated frameworks. Existing 2D kernels remain untouched and authoritative for axisymmetric certification.
2. **NO custom GPU compiler, DSL, or JIT code generator:** When GPU execution is eventually added for 3D EM, consume mature upstream libraries (e.g., libCEED, MFEM, or Kokkos) behind Seams 3, 6, and 8 rather than authoring a custom GPU kernel compiler.
3. **NO premature MPI / multi-GPU distributed memory:** Single-node multi-core CPU (and later single-GPU) matrix-free 3D EM easily handles $10^6\text{–}10^7$ DOFs within workstation RAM. Do not introduce MPI halo-exchange complexity before single-node bottlenecks are demonstrably reached on real 3D reactor problems.
4. **NO blanket high-order Lagrange replacement of 2D plasma transport or reacting chemistry:** Steep electronegative fronts, Debye sheaths, and stiff SiH₄ surface/gas kinetics depend on exact positivity and discrete flux conservation provided by Scharfetter–Gummel and monotone finite volumes.
5. **NO premature integration of `core/em_p2.hpp` into coupled 2D R1 PECVD:** Per Phase 4B-1 Case 4 measurements (`validation/phase4b_em_p2_results.json`), EM accounts for only 4–8% of coupled R1 runtime (Amdahl ceiling 1.04×–1.08×), so 2D EM P2 remains a standalone verified prototype until a specific 2D EM accuracy or 3D EM milestone justifies wiring it behind `ElectromagneticProvider`.
