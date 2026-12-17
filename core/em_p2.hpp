#pragma once
// Standalone C++20 2D Axisymmetric TE / Azimuthal Vector Potential (A_phi)
// P1 (3-node linear) and P2 (6-node quadratic) Lagrange FEM prototype.
//
// Physics & conventions match ExtraordinaryFEM (core/electromagnetics.cpp::Wave::te):
//   - Time-harmonic convention: exp(+i * omega * t), peak phasors
//   - E_phi = -i * omega * A_phi
//   - B_r   = -dA_phi/dz,   B_z = dA_phi/dr + A_phi/r = (1/r) d(r A_phi)/dr
//   - Strong form:
//       curl( (1/mu_r) curl(A_phi e_phi) ) + i*omega*mu0*sigma_tot * A_phi e_phi = mu0 * J_phi e_phi
//     where:
//       sigma_tot = sigma_plasma(r,z) + sigma_cond + i*omega*eps0*er*(1 - i*tan_d)
//   - Essential BC: A_phi = 0 on symmetry axis (r = 0) and PEC walls
//   - Leontovich impedance BC on lossy conducting walls (conductivity sigma_w):
//       (1/mu_r)(n_r B_z - n_z B_r) + i*omega*mu0*Y_s * A_phi = 0
//       Z_s = (1 + i) * sqrt(omega * mu0 / (2 * sigma_w)),  Y_s = 1 / Z_s
//   - Strictly interior 12-point degree-6 Dunavant triangle quadrature (all r > 0, w > 0)
//     and 4-point degree-7 Gauss-Legendre edge quadrature so A_phi/r and 2*pi*r weights
//     are exact and regular up to the symmetry axis r = 0.

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-but-set-variable"
#endif
#include <Eigen/Sparse>
#include <Eigen/SparseLU>
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic pop
#endif

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdint>
#include <functional>
#include <limits>
#include <map>
#include <numbers>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ef::em_p2 {

using C = std::complex<double>;

inline constexpr double pi = std::numbers::pi;
inline constexpr double c0 = 299792458.0;
inline constexpr double mu0 = 1.25663706127e-6;
inline constexpr double eps0 = 1.0 / (mu0 * c0 * c0);
inline constexpr double eta0 = mu0 * c0;
inline constexpr double q_e = 1.602176634e-19;
inline constexpr double m_e = 9.1093837139e-31;
inline constexpr C I_unit{0.0, 1.0};

enum class Order : int { P1 = 1, P2 = 2 };

enum class BcKind : int {
    Natural = 0,
    Axis = 1,
    PEC = 2,
    Impedance = 3
};

struct Node {
    double r = 0.0;
    double z = 0.0;
};

struct Tri {
    std::array<int, 3> v{0, 0, 0};
    int region = 0;
};

struct BdEdge {
    int a = 0;
    int b = 0;
    BcKind kind = BcKind::PEC;
    double sigma_w = 0.0;
};

struct RegionMaterial {
    double er = 1.0;
    double tan_d = 0.0;
    double sigma_cond = 0.0;
    double mu_r = 1.0;
    C J_const{0.0, 0.0};
};

// Dunavant (1985) degree-6, 12-point strictly interior symmetric rule on the reference triangle.
// Exact for all polynomials of total degree <= 6 (including P2*P2*r of degree 5).
// All barycentric coordinates are strictly positive => r_q > 0 even on triangles touching r = 0.
inline constexpr std::array<std::array<double, 4>, 12> kDunavant12 = {{
    {0.50142650965817915742, 0.24928674517091042129, 0.24928674517091042129, 0.11678627572637936603},
    {0.24928674517091042129, 0.50142650965817915742, 0.24928674517091042129, 0.11678627572637936603},
    {0.24928674517091042129, 0.24928674517091042129, 0.50142650965817915742, 0.11678627572637936603},
    {0.87382197101699554332, 0.06308901449150222834, 0.06308901449150222834, 0.05084490637020681692},
    {0.06308901449150222834, 0.87382197101699554332, 0.06308901449150222834, 0.05084490637020681692},
    {0.06308901449150222834, 0.06308901449150222834, 0.87382197101699554332, 0.05084490637020681692},
    {0.05314504984481694735, 0.31035245103378440542, 0.63650249912139864723, 0.08285107561837357519},
    {0.05314504984481694735, 0.63650249912139864723, 0.31035245103378440542, 0.08285107561837357519},
    {0.31035245103378440542, 0.05314504984481694735, 0.63650249912139864723, 0.08285107561837357519},
    {0.31035245103378440542, 0.63650249912139864723, 0.05314504984481694735, 0.08285107561837357519},
    {0.63650249912139864723, 0.05314504984481694735, 0.31035245103378440542, 0.08285107561837357519},
    {0.63650249912139864723, 0.31035245103378440542, 0.05314504984481694735, 0.08285107561837357519}
}};

// 4-point Gauss-Legendre on [0, 1], exact up to polynomial degree 7 (exact for P2*P2*r degree 5).
inline constexpr std::array<std::array<double, 2>, 4> kGaussLine4 = {{
    {0.06943184420297371239, 0.17392742256872692869},
    {0.33000947820757186760, 0.32607257743127307131},
    {0.66999052179242813240, 0.32607257743127307131},
    {0.93056815579702628761, 0.17392742256872692869}
}};

struct Mesh2D {
    std::vector<Node> nodes;
    std::vector<Tri> tris;
    std::vector<BdEdge> edges;

    // Optional structured grid metadata for exact nested parent-child evaluation.
    bool is_structured = false;
    std::vector<double> r_grid;
    std::vector<double> z_grid;
    int nr_cells = 0;
    int nz_cells = 0;

    double max_edge_length() const {
        double hmax = 0.0;
        for (const auto& t : tris) {
            for (int k = 0; k < 3; ++k) {
                const auto& a = nodes[t.v[k]];
                const auto& b = nodes[t.v[(k + 1) % 3]];
                hmax = std::max(hmax, std::hypot(b.r - a.r, b.z - a.z));
            }
        }
        return hmax;
    }

    // Build a conforming structured triangular mesh from sorted radial & axial breaklines.
    // Every cell [r_i, r_{i+1}] x [z_j, z_{j+1}] is split along (0,0)-(1,1) into two CCW triangles:
    //   tri 0 (lower-right): (v00, v10, v11)
    //   tri 1 (upper-left) : (v00, v11, v01)
    // Uniform 2x subdivision of r_grid & z_grid produces strictly nested triangles.
    static Mesh2D make_structured(
        const std::vector<double>& r_coords,
        const std::vector<double>& z_coords,
        const std::function<int(double r_mid, double z_mid)>& region_fn,
        const std::function<std::pair<BcKind, double>(int side, double r_mid, double z_mid)>& bc_fn) {
        // side: 0=r_min(axis), 1=r_max, 2=z_min, 3=z_max
        if (r_coords.size() < 2 || z_coords.size() < 2) {
            throw std::invalid_argument("Structured mesh requires >= 2 coordinates per axis");
        }
        Mesh2D m;
        m.is_structured = true;
        m.r_grid = r_coords;
        m.z_grid = z_coords;
        const int nr = static_cast<int>(r_coords.size());
        const int nz = static_cast<int>(z_coords.size());
        m.nr_cells = nr - 1;
        m.nz_cells = nz - 1;

        auto vid = [nr](int ir, int iz) -> int { return iz * nr + ir; };
        m.nodes.resize(static_cast<size_t>(nr) * static_cast<size_t>(nz));
        for (int iz = 0; iz < nz; ++iz) {
            for (int ir = 0; ir < nr; ++ir) {
                m.nodes[vid(ir, iz)] = Node{r_coords[ir], z_coords[iz]};
            }
        }

        m.tris.reserve(static_cast<size_t>(2 * m.nr_cells * m.nz_cells));
        for (int iz = 0; iz < m.nz_cells; ++iz) {
            const double zm = 0.5 * (z_coords[iz] + z_coords[iz + 1]);
            for (int ir = 0; ir < m.nr_cells; ++ir) {
                const double rm = 0.5 * (r_coords[ir] + r_coords[ir + 1]);
                const int reg = region_fn(rm, zm);
                const int v00 = vid(ir, iz);
                const int v10 = vid(ir + 1, iz);
                const int v11 = vid(ir + 1, iz + 1);
                const int v01 = vid(ir, iz + 1);
                m.tris.push_back(Tri{{v00, v10, v11}, reg});
                m.tris.push_back(Tri{{v00, v11, v01}, reg});
            }
        }

        // Boundary edges
        // side 0: r = r_min
        for (int iz = 0; iz < m.nz_cells; ++iz) {
            const double zm = 0.5 * (z_coords[iz] + z_coords[iz + 1]);
            const auto [kind, sw] = bc_fn(0, r_coords.front(), zm);
            m.edges.push_back(BdEdge{vid(0, iz), vid(0, iz + 1), kind, sw});
        }
        // side 1: r = r_max
        for (int iz = 0; iz < m.nz_cells; ++iz) {
            const double zm = 0.5 * (z_coords[iz] + z_coords[iz + 1]);
            const auto [kind, sw] = bc_fn(1, r_coords.back(), zm);
            m.edges.push_back(BdEdge{vid(nr - 1, iz), vid(nr - 1, iz + 1), kind, sw});
        }
        // side 2: z = z_min
        for (int ir = 0; ir < m.nr_cells; ++ir) {
            const double rm = 0.5 * (r_coords[ir] + r_coords[ir + 1]);
            const auto [kind, sw] = bc_fn(2, rm, z_coords.front());
            m.edges.push_back(BdEdge{vid(ir, 0), vid(ir + 1, 0), kind, sw});
        }
        // side 3: z = z_max
        for (int ir = 0; ir < m.nr_cells; ++ir) {
            const double rm = 0.5 * (r_coords[ir] + r_coords[ir + 1]);
            const auto [kind, sw] = bc_fn(3, rm, z_coords.back());
            m.edges.push_back(BdEdge{vid(ir, nz - 1), vid(ir + 1, nz - 1), kind, sw});
        }
        return m;
    }

    static std::vector<double> subdivide_coords(const std::vector<double>& base, int factor) {
        if (factor <= 1) return base;
        std::vector<double> out;
        out.reserve((base.size() - 1) * static_cast<size_t>(factor) + 1);
        for (size_t i = 0; i + 1 < base.size(); ++i) {
            const double a = base[i];
            const double b = base[i + 1];
            for (int k = 0; k < factor; ++k) {
                out.push_back(a + (b - a) * (static_cast<double>(k) / static_cast<double>(factor)));
            }
        }
        out.push_back(base.back());
        return out;
    }
};

struct TriGeom {
    double area = 0.0;
    std::array<double, 3> r{0.0, 0.0, 0.0};
    std::array<double, 3> z{0.0, 0.0, 0.0};
    std::array<double, 3> dlam_dr{0.0, 0.0, 0.0};
    std::array<double, 3> dlam_dz{0.0, 0.0, 0.0};
};

inline TriGeom compute_tri_geom(const Mesh2D& mesh, const Tri& t) {
    TriGeom g;
    for (int k = 0; k < 3; ++k) {
        g.r[k] = mesh.nodes[t.v[k]].r;
        g.z[k] = mesh.nodes[t.v[k]].z;
    }
    const double det = (g.r[1] - g.r[0]) * (g.z[2] - g.z[0]) -
                       (g.z[1] - g.z[0]) * (g.r[2] - g.r[0]);
    if (std::abs(det) <= 1.0e-26) {
        throw std::runtime_error("Degenerate triangle encountered");
    }
    g.area = 0.5 * std::abs(det);
    for (int k = 0; k < 3; ++k) {
        const int k1 = (k + 1) % 3;
        const int k2 = (k + 2) % 3;
        g.dlam_dr[k] = (g.z[k1] - g.z[k2]) / det;
        g.dlam_dz[k] = (g.r[k2] - g.r[k1]) / det;
    }
    return g;
}

struct ShapeEval {
    int n_loc = 0;
    std::array<double, 6> N{};
    std::array<double, 6> dN_dr{};
    std::array<double, 6> dN_dz{};
};

inline ShapeEval eval_shape(Order order, const std::array<double, 3>& lam, const TriGeom& g) {
    ShapeEval s;
    if (order == Order::P1) {
        s.n_loc = 3;
        for (int i = 0; i < 3; ++i) {
            s.N[i] = lam[i];
            s.dN_dr[i] = g.dlam_dr[i];
            s.dN_dz[i] = g.dlam_dz[i];
        }
    } else {
        s.n_loc = 6;
        for (int i = 0; i < 3; ++i) {
            s.N[i] = lam[i] * (2.0 * lam[i] - 1.0);
            const double c = 4.0 * lam[i] - 1.0;
            s.dN_dr[i] = c * g.dlam_dr[i];
            s.dN_dz[i] = c * g.dlam_dz[i];
        }
        // Edge midpoints: 3 -> (0,1), 4 -> (1,2), 5 -> (2,0)
        constexpr std::array<std::pair<int, int>, 3> kPairs = {{{0, 1}, {1, 2}, {2, 0}}};
        for (int e = 0; e < 3; ++e) {
            const int a = kPairs[e].first;
            const int b = kPairs[e].second;
            s.N[3 + e] = 4.0 * lam[a] * lam[b];
            s.dN_dr[3 + e] = 4.0 * (lam[b] * g.dlam_dr[a] + lam[a] * g.dlam_dr[b]);
            s.dN_dz[3 + e] = 4.0 * (lam[b] * g.dlam_dz[a] + lam[a] * g.dlam_dz[b]);
        }
    }
    return s;
}

inline int eval_edge_shape(Order order, double t, std::array<double, 3>& phi) {
    if (order == Order::P1) {
        phi[0] = 1.0 - t;
        phi[1] = t;
        phi[2] = 0.0;
        return 2;
    }
    phi[0] = (1.0 - t) * (1.0 - 2.0 * t);
    phi[1] = t * (2.0 * t - 1.0);
    phi[2] = 4.0 * t * (1.0 - t);
    return 3;
}

struct DofSpace {
    Order order = Order::P1;
    int n_dofs = 0;
    int n_free = 0;
    std::vector<Node> coords;
    std::vector<std::array<int, 6>> tri_dofs;
    std::vector<std::array<int, 3>> edge_dofs;
    std::vector<uint8_t> is_dirichlet;
    std::vector<int> free_index;
    std::vector<int> free_to_global;

    static DofSpace build(const Mesh2D& mesh, Order ord) {
        DofSpace sp;
        sp.order = ord;
        const int n_verts = static_cast<int>(mesh.nodes.size());
        sp.coords = mesh.nodes;
        sp.tri_dofs.resize(mesh.tris.size());
        sp.edge_dofs.resize(mesh.edges.size());

        std::map<std::pair<int, int>, int> edge_mid;
        auto get_mid = [&](int a, int b) -> int {
            if (a > b) std::swap(a, b);
            const auto key = std::make_pair(a, b);
            auto it = edge_mid.find(key);
            if (it != edge_mid.end()) return it->second;
            const int id = static_cast<int>(sp.coords.size());
            sp.coords.push_back(Node{
                0.5 * (mesh.nodes[a].r + mesh.nodes[b].r),
                0.5 * (mesh.nodes[a].z + mesh.nodes[b].z)
            });
            edge_mid.emplace(key, id);
            return id;
        };

        for (size_t e = 0; e < mesh.tris.size(); ++e) {
            const auto& t = mesh.tris[e];
            sp.tri_dofs[e] = {t.v[0], t.v[1], t.v[2], -1, -1, -1};
            if (ord == Order::P2) {
                sp.tri_dofs[e][3] = get_mid(t.v[0], t.v[1]);
                sp.tri_dofs[e][4] = get_mid(t.v[1], t.v[2]);
                sp.tri_dofs[e][5] = get_mid(t.v[2], t.v[0]);
            }
        }

        for (size_t b = 0; b < mesh.edges.size(); ++b) {
            const auto& ed = mesh.edges[b];
            sp.edge_dofs[b] = {ed.a, ed.b, (ord == Order::P2) ? get_mid(ed.a, ed.b) : -1};
        }

        sp.n_dofs = static_cast<int>(sp.coords.size());
        sp.is_dirichlet.assign(static_cast<size_t>(sp.n_dofs), 0);

        // Enforce A_phi = 0 on symmetry axis r = 0
        for (int d = 0; d < sp.n_dofs; ++d) {
            if (sp.coords[d].r <= 1.0e-14) {
                sp.is_dirichlet[d] = 1;
            }
        }
        // Enforce A_phi = 0 on Axis and PEC boundary edges (including P2 midpoint DOFs)
        const int n_ed = (ord == Order::P1) ? 2 : 3;
        for (size_t b = 0; b < mesh.edges.size(); ++b) {
            const auto kind = mesh.edges[b].kind;
            if (kind == BcKind::Axis || kind == BcKind::PEC) {
                for (int k = 0; k < n_ed; ++k) {
                    sp.is_dirichlet[sp.edge_dofs[b][k]] = 1;
                }
            }
        }

        sp.free_index.assign(static_cast<size_t>(sp.n_dofs), -1);
        for (int d = 0; d < sp.n_dofs; ++d) {
            if (!sp.is_dirichlet[d]) {
                sp.free_index[d] = sp.n_free++;
                sp.free_to_global.push_back(d);
            }
        }
        (void)n_verts;
        return sp;
    }
};

using SigmaFn = std::function<C(int region, int tri_idx, double r, double z)>;
using SourceFn = std::function<C(int region, int tri_idx, double r, double z)>;

struct SolveOptions {
    SigmaFn plasma_sigma = nullptr;
    SourceFn current_source = nullptr;
    double coil_I_peak = 0.0; // Peak single-turn current [A] for Z_coil computation
    int plasma_region = 0;
};

struct SolveResult {
    Order order = Order::P1;
    int total_dofs = 0;
    int free_dofs = 0;
    int64_t nnz = 0;
    double assembly_ms = 0.0;
    double analyze_ms = 0.0;
    double factor_ms = 0.0;
    double solve_ms = 0.0;
    double total_ms = 0.0;
    double linear_rel_residual = 0.0;

    // Solutions on all DOFs (Dirichlet DOFs = 0)
    std::vector<C> A_phi;
    std::vector<C> E_phi;

    // Power & circuit audit
    C S_in{0.0, 0.0};
    double P_in = 0.0;
    double P_plasma = 0.0;
    double P_cond = 0.0;
    double P_diel = 0.0;
    double P_wall = 0.0;
    double P_vol = 0.0;
    double power_balance_rel_err = 0.0;
    double W_mag = 0.0;
    C Z_coil{0.0, 0.0};

    // Matrix memory footprint estimate (bytes, CSC matrix + RHS/sol vectors)
    int64_t matrix_bytes = 0;
};

inline SolveResult solve_te(
    const Mesh2D& mesh,
    const DofSpace& space,
    double omega,
    const std::vector<RegionMaterial>& materials,
    const SolveOptions& opts = {}) {
    using Clock = std::chrono::steady_clock;
    const auto t0 = Clock::now();

    SolveResult res;
    res.order = space.order;
    res.total_dofs = space.n_dofs;
    res.free_dofs = space.n_free;
    const int n_loc = (space.order == Order::P1) ? 3 : 6;
    const int n_ed = (space.order == Order::P1) ? 2 : 3;

    using Triplet = Eigen::Triplet<C>;
    std::vector<Triplet> triplets;
    triplets.reserve(mesh.tris.size() * static_cast<size_t>(n_loc * n_loc) +
                     mesh.edges.size() * static_cast<size_t>(n_ed * n_ed));
    Eigen::VectorXcd rhs = Eigen::VectorXcd::Zero(space.n_free);

    // Volume assembly
    for (size_t e = 0; e < mesh.tris.size(); ++e) {
        const auto& t = mesh.tris[e];
        const auto& mat = materials.at(static_cast<size_t>(t.region));
        const TriGeom g = compute_tri_geom(mesh, t);
        const auto& dofs = space.tri_dofs[e];

        std::array<std::array<C, 6>, 6> ke{};
        std::array<C, 6> fe{};
        const double inv_mur = 1.0 / mat.mu_r;
        const C bg_sigma = mat.sigma_cond + I_unit * (omega * eps0 * mat.er) * C(1.0, -mat.tan_d);

        for (const auto& q : kDunavant12) {
            const std::array<double, 3> lam = {q[0], q[1], q[2]};
            const double rq = lam[0] * g.r[0] + lam[1] * g.r[1] + lam[2] * g.r[2];
            const double zq = lam[0] * g.z[0] + lam[1] * g.z[1] + lam[2] * g.z[2];
            const double wq = 2.0 * pi * rq * g.area * q[3];

            const ShapeEval sh = eval_shape(space.order, lam, g);
            const C sig_p = opts.plasma_sigma
                                ? opts.plasma_sigma(t.region, static_cast<int>(e), rq, zq)
                                : C(0.0, 0.0);
            const C sig_tot = bg_sigma + sig_p;
            const C mass_coef = I_unit * (omega * mu0) * sig_tot;
            const C Jq = opts.current_source
                             ? opts.current_source(t.region, static_cast<int>(e), rq, zq)
                             : mat.J_const;

            std::array<double, 6> curl_z{};
            for (int i = 0; i < n_loc; ++i) {
                curl_z[i] = sh.dN_dr[i] + sh.N[i] / rq;
            }

            for (int i = 0; i < n_loc; ++i) {
                if (space.is_dirichlet[dofs[i]]) continue;
                fe[i] += (mu0 * Jq * sh.N[i]) * wq;
                for (int j = 0; j < n_loc; ++j) {
                    if (space.is_dirichlet[dofs[j]]) continue;
                    const double stiff = inv_mur * (curl_z[i] * curl_z[j] + sh.dN_dz[i] * sh.dN_dz[j]);
                    ke[i][j] += (C(stiff, 0.0) + mass_coef * (sh.N[i] * sh.N[j])) * wq;
                }
            }
        }

        for (int i = 0; i < n_loc; ++i) {
            const int fi = space.free_index[dofs[i]];
            if (fi < 0) continue;
            rhs[fi] += fe[i];
            for (int j = 0; j < n_loc; ++j) {
                const int fj = space.free_index[dofs[j]];
                if (fj < 0) continue;
                triplets.emplace_back(fi, fj, ke[i][j]);
            }
        }
    }

    // Leontovich impedance boundary assembly
    for (size_t b = 0; b < mesh.edges.size(); ++b) {
        const auto& ed = mesh.edges[b];
        if (ed.kind != BcKind::Impedance || ed.sigma_w <= 0.0 || omega <= 0.0) continue;
        const Node& na = mesh.nodes[ed.a];
        const Node& nb = mesh.nodes[ed.b];
        const double len = std::hypot(nb.r - na.r, nb.z - na.z);
        const C Zs = C(1.0, 1.0) * std::sqrt(omega * mu0 / (2.0 * ed.sigma_w));
        const C Ys = C(1.0, 0.0) / Zs;
        const C robin = I_unit * (omega * mu0) * Ys;
        const auto& edofs = space.edge_dofs[b];

        std::array<std::array<C, 3>, 3> be{};
        for (const auto& q : kGaussLine4) {
            const double t = q[0];
            const double rq = (1.0 - t) * na.r + t * nb.r;
            const double wq = 2.0 * pi * rq * len * q[1];
            std::array<double, 3> phi{};
            eval_edge_shape(space.order, t, phi);
            for (int i = 0; i < n_ed; ++i) {
                if (space.is_dirichlet[edofs[i]]) continue;
                for (int j = 0; j < n_ed; ++j) {
                    if (space.is_dirichlet[edofs[j]]) continue;
                    be[i][j] += robin * (phi[i] * phi[j] * wq);
                }
            }
        }
        for (int i = 0; i < n_ed; ++i) {
            const int fi = space.free_index[edofs[i]];
            if (fi < 0) continue;
            for (int j = 0; j < n_ed; ++j) {
                const int fj = space.free_index[edofs[j]];
                if (fj < 0) continue;
                triplets.emplace_back(fi, fj, be[i][j]);
            }
        }
    }

    Eigen::SparseMatrix<C> A(space.n_free, space.n_free);
    A.setFromTriplets(triplets.begin(), triplets.end());
    A.makeCompressed();
    const auto t_asm = Clock::now();

    res.nnz = static_cast<int64_t>(A.nonZeros());
    res.matrix_bytes = res.nnz * static_cast<int64_t>(sizeof(C) + sizeof(int)) +
                       static_cast<int64_t>(space.n_free + 1) * static_cast<int64_t>(sizeof(int));

    Eigen::SparseLU<Eigen::SparseMatrix<C>> solver;
    solver.analyzePattern(A);
    const auto t_ana = Clock::now();
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-but-set-variable"
#endif
    solver.factorize(A);
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic pop
#endif
    if (solver.info() != Eigen::Success) {
        throw std::runtime_error("Eigen::SparseLU factorization failed");
    }
    const auto t_fac = Clock::now();
    Eigen::VectorXcd u_free = solver.solve(rhs);
    if (solver.info() != Eigen::Success) {
        throw std::runtime_error("Eigen::SparseLU solve failed");
    }
    const auto t_sol = Clock::now();

    const double rhs_norm = rhs.norm();
    res.linear_rel_residual = (rhs_norm > 0.0) ? ((A * u_free - rhs).norm() / rhs_norm) : 0.0;

    res.assembly_ms = std::chrono::duration<double, std::milli>(t_asm - t0).count();
    res.analyze_ms = std::chrono::duration<double, std::milli>(t_ana - t_asm).count();
    res.factor_ms = std::chrono::duration<double, std::milli>(t_fac - t_ana).count();
    res.solve_ms = std::chrono::duration<double, std::milli>(t_sol - t_fac).count();
    res.total_ms = std::chrono::duration<double, std::milli>(t_sol - t0).count();

    res.A_phi.assign(static_cast<size_t>(space.n_dofs), C(0.0, 0.0));
    res.E_phi.assign(static_cast<size_t>(space.n_dofs), C(0.0, 0.0));
    for (int f = 0; f < space.n_free; ++f) {
        const int gd = space.free_to_global[f];
        res.A_phi[gd] = u_free[f];
        res.E_phi[gd] = -I_unit * omega * u_free[f];
    }

    // Exact power balance & field integral audit using identical quadrature
    for (size_t e = 0; e < mesh.tris.size(); ++e) {
        const auto& t = mesh.tris[e];
        const auto& mat = materials.at(static_cast<size_t>(t.region));
        const TriGeom g = compute_tri_geom(mesh, t);
        const auto& dofs = space.tri_dofs[e];

        for (const auto& q : kDunavant12) {
            const std::array<double, 3> lam = {q[0], q[1], q[2]};
            const double rq = lam[0] * g.r[0] + lam[1] * g.r[1] + lam[2] * g.r[2];
            const double zq = lam[0] * g.z[0] + lam[1] * g.z[1] + lam[2] * g.z[2];
            const double wq = 2.0 * pi * rq * g.area * q[3];
            const ShapeEval sh = eval_shape(space.order, lam, g);

            C Aq{0.0, 0.0};
            C dAdr{0.0, 0.0};
            C dAdz{0.0, 0.0};
            for (int i = 0; i < n_loc; ++i) {
                const C a = res.A_phi[dofs[i]];
                Aq += a * sh.N[i];
                dAdr += a * sh.dN_dr[i];
                dAdz += a * sh.dN_dz[i];
            }
            const C Eq = -I_unit * omega * Aq;
            const C Br = -dAdz;
            const C Bz = dAdr + Aq / rq;
            const double E2 = std::norm(Eq);

            const C Jq = opts.current_source
                             ? opts.current_source(t.region, static_cast<int>(e), rq, zq)
                             : mat.J_const;
            res.S_in += (-0.5) * Eq * std::conj(Jq) * wq;

            const C sig_p = opts.plasma_sigma
                                ? opts.plasma_sigma(t.region, static_cast<int>(e), rq, zq)
                                : C(0.0, 0.0);
            res.P_plasma += 0.5 * sig_p.real() * E2 * wq;
            res.P_cond += 0.5 * mat.sigma_cond * E2 * wq;
            res.P_diel += 0.5 * (omega * eps0 * mat.er * mat.tan_d) * E2 * wq;
            res.W_mag += 0.25 * (std::norm(Br) + std::norm(Bz)) / (mu0 * mat.mu_r) * wq;
        }
    }

    for (size_t b = 0; b < mesh.edges.size(); ++b) {
        const auto& ed = mesh.edges[b];
        if (ed.kind != BcKind::Impedance || ed.sigma_w <= 0.0 || omega <= 0.0) continue;
        const Node& na = mesh.nodes[ed.a];
        const Node& nb = mesh.nodes[ed.b];
        const double len = std::hypot(nb.r - na.r, nb.z - na.z);
        const C Zs = C(1.0, 1.0) * std::sqrt(omega * mu0 / (2.0 * ed.sigma_w));
        const C Ys = C(1.0, 0.0) / Zs;
        const auto& edofs = space.edge_dofs[b];

        for (const auto& q : kGaussLine4) {
            const double t = q[0];
            const double rq = (1.0 - t) * na.r + t * nb.r;
            const double wq = 2.0 * pi * rq * len * q[1];
            std::array<double, 3> phi{};
            eval_edge_shape(space.order, t, phi);
            C Eq{0.0, 0.0};
            for (int i = 0; i < n_ed; ++i) {
                Eq += res.E_phi[edofs[i]] * phi[i];
            }
            res.P_wall += 0.5 * Ys.real() * std::norm(Eq) * wq;
        }
    }

    res.P_in = res.S_in.real();
    res.P_vol = res.P_plasma + res.P_cond + res.P_diel;
    const double P_out = res.P_vol + res.P_wall;
    res.power_balance_rel_err = std::abs(res.P_in - P_out) / std::max(std::abs(res.P_in), 1.0e-30);
    if (opts.coil_I_peak > 0.0) {
        res.Z_coil = (2.0 * res.S_in) / (opts.coil_I_peak * opts.coil_I_peak);
    }

    return res;
}

struct EigenResult {
    Order order = Order::P1;
    int total_dofs = 0;
    int free_dofs = 0;
    int64_t nnz = 0;
    double k0_sq = 0.0;
    double freq_hz = 0.0;
    double eigen_rel_residual = 0.0;
    int iterations = 0;
    double total_ms = 0.0;
    std::vector<double> mode_A;
};

// Shift-and-invert inverse iteration for real lossless TE cavity eigenproblem:
//   K u = k0^2 M u,  with K = curl(1/mu_r curl), M = er * mass.
inline EigenResult solve_te_eigenmode(
    const Mesh2D& mesh,
    const DofSpace& space,
    const std::vector<RegionMaterial>& materials,
    double shift_k0_sq,
    int max_iters = 60,
    double tol = 1.0e-13) {
    using Clock = std::chrono::steady_clock;
    const auto t0 = Clock::now();

    EigenResult out;
    out.order = space.order;
    out.total_dofs = space.n_dofs;
    out.free_dofs = space.n_free;
    const int n_loc = (space.order == Order::P1) ? 3 : 6;

    using Triplet = Eigen::Triplet<double>;
    std::vector<Triplet> k_trips, m_trips;
    k_trips.reserve(mesh.tris.size() * static_cast<size_t>(n_loc * n_loc));
    m_trips.reserve(mesh.tris.size() * static_cast<size_t>(n_loc * n_loc));

    for (size_t e = 0; e < mesh.tris.size(); ++e) {
        const auto& t = mesh.tris[e];
        const auto& mat = materials.at(static_cast<size_t>(t.region));
        const TriGeom g = compute_tri_geom(mesh, t);
        const auto& dofs = space.tri_dofs[e];
        const double inv_mur = 1.0 / mat.mu_r;

        std::array<std::array<double, 6>, 6> ke{}, me{};
        for (const auto& q : kDunavant12) {
            const std::array<double, 3> lam = {q[0], q[1], q[2]};
            const double rq = lam[0] * g.r[0] + lam[1] * g.r[1] + lam[2] * g.r[2];
            const double wq = 2.0 * pi * rq * g.area * q[3];
            const ShapeEval sh = eval_shape(space.order, lam, g);
            std::array<double, 6> curl_z{};
            for (int i = 0; i < n_loc; ++i) curl_z[i] = sh.dN_dr[i] + sh.N[i] / rq;

            for (int i = 0; i < n_loc; ++i) {
                if (space.is_dirichlet[dofs[i]]) continue;
                for (int j = 0; j < n_loc; ++j) {
                    if (space.is_dirichlet[dofs[j]]) continue;
                    ke[i][j] += inv_mur * (curl_z[i] * curl_z[j] + sh.dN_dz[i] * sh.dN_dz[j]) * wq;
                    me[i][j] += mat.er * (sh.N[i] * sh.N[j]) * wq;
                }
            }
        }
        for (int i = 0; i < n_loc; ++i) {
            const int fi = space.free_index[dofs[i]];
            if (fi < 0) continue;
            for (int j = 0; j < n_loc; ++j) {
                const int fj = space.free_index[dofs[j]];
                if (fj < 0) continue;
                k_trips.emplace_back(fi, fj, ke[i][j]);
                m_trips.emplace_back(fi, fj, me[i][j]);
            }
        }
    }

    Eigen::SparseMatrix<double> K(space.n_free, space.n_free);
    Eigen::SparseMatrix<double> M(space.n_free, space.n_free);
    K.setFromTriplets(k_trips.begin(), k_trips.end());
    M.setFromTriplets(m_trips.begin(), m_trips.end());
    K.makeCompressed();
    M.makeCompressed();
    out.nnz = static_cast<int64_t>(K.nonZeros());

    Eigen::SparseMatrix<double> A_shift = K - shift_k0_sq * M;
    A_shift.makeCompressed();
    Eigen::SparseLU<Eigen::SparseMatrix<double>> lu;
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-but-set-variable"
#endif
    lu.compute(A_shift);
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic pop
#endif
    if (lu.info() != Eigen::Success) {
        throw std::runtime_error("Eigen shift-invert SparseLU failed");
    }

    // Smooth deterministic initial seed vector (r * sin(pi*z/H)-like via coordinates)
    Eigen::VectorXd u(space.n_free);
    for (int f = 0; f < space.n_free; ++f) {
        const auto& nd = space.coords[space.free_to_global[f]];
        u[f] = nd.r * (1.0 + 0.13 * std::sin(7.3 * nd.z + 1.1 * nd.r));
    }
    double nrm = std::sqrt(std::max(u.dot(M * u), 1.0e-30));
    u /= nrm;

    double lam = shift_k0_sq;
    double res_rel = 1.0;
    int it = 0;
    for (it = 1; it <= max_iters; ++it) {
        Eigen::VectorXd rhs = M * u;
        Eigen::VectorXd v = lu.solve(rhs);
        const double vMv = v.dot(M * v);
        if (!(vMv > 0.0)) throw std::runtime_error("Invalid M-norm in shift-invert");
        v /= std::sqrt(vMv);
        if (v.dot(M * u) < 0.0) v = -v;
        u = v;
        const Eigen::VectorXd Ku = K * u;
        const Eigen::VectorXd Mu = M * u;
        lam = u.dot(Ku) / u.dot(Mu);
        res_rel = (Ku - lam * Mu).norm() / std::max(std::abs(lam) * Mu.norm(), 1.0e-30);
        if (res_rel < tol) break;
    }

    out.k0_sq = lam;
    out.freq_hz = (lam > 0.0) ? (c0 * std::sqrt(lam) / (2.0 * pi)) : 0.0;
    out.eigen_rel_residual = res_rel;
    out.iterations = it;
    out.total_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();

    out.mode_A.assign(static_cast<size_t>(space.n_dofs), 0.0);
    for (int f = 0; f < space.n_free; ++f) {
        out.mode_A[space.free_to_global[f]] = u[f];
    }
    return out;
}

struct FieldErrors {
    double L2_E_rel = 0.0;
    double energy_B_rel = 0.0;
    double L2_E_abs = 0.0;
    double L2_E_ref = 0.0;
};

// Exact analytic error evaluation (2*pi*r weighted L2(E_phi) and curl/energy norm of A_phi).
// exact_A_fn(r, z) returns {A_phi, dA/dr + A/r (= B_z), -dA/dz (= B_r)}.
inline FieldErrors compute_analytic_errors(
    const Mesh2D& mesh,
    const DofSpace& space,
    const std::vector<C>& A_h,
    double omega,
    const std::vector<RegionMaterial>& materials,
    const std::function<std::array<C, 3>(int region, double r, double z)>& exact_A_Br_Bz) {
    const int n_loc = (space.order == Order::P1) ? 3 : 6;
    double err_E2 = 0.0, ref_E2 = 0.0;
    double err_B2 = 0.0, ref_B2 = 0.0;

    for (size_t e = 0; e < mesh.tris.size(); ++e) {
        const auto& t = mesh.tris[e];
        const auto& mat = materials.at(static_cast<size_t>(t.region));
        const TriGeom g = compute_tri_geom(mesh, t);
        const auto& dofs = space.tri_dofs[e];
        const double inv_mur = 1.0 / mat.mu_r;

        for (const auto& q : kDunavant12) {
            const std::array<double, 3> lam = {q[0], q[1], q[2]};
            const double rq = lam[0] * g.r[0] + lam[1] * g.r[1] + lam[2] * g.r[2];
            const double zq = lam[0] * g.z[0] + lam[1] * g.z[1] + lam[2] * g.z[2];
            const double wq = 2.0 * pi * rq * g.area * q[3];
            const ShapeEval sh = eval_shape(space.order, lam, g);

            C Aq{0.0, 0.0}, dAdr{0.0, 0.0}, dAdz{0.0, 0.0};
            for (int i = 0; i < n_loc; ++i) {
                const C a = A_h[dofs[i]];
                Aq += a * sh.N[i];
                dAdr += a * sh.dN_dr[i];
                dAdz += a * sh.dN_dz[i];
            }
            const C Eq = -I_unit * omega * Aq;
            const C Br = -dAdz;
            const C Bz = dAdr + Aq / rq;

            const auto ex = exact_A_Br_Bz(t.region, rq, zq);
            const C Eq_ex = -I_unit * omega * ex[0];
            const C Br_ex = ex[1];
            const C Bz_ex = ex[2];

            err_E2 += std::norm(Eq - Eq_ex) * wq;
            ref_E2 += std::norm(Eq_ex) * wq;
            err_B2 += inv_mur * (std::norm(Br - Br_ex) + std::norm(Bz - Bz_ex)) * wq;
            ref_B2 += inv_mur * (std::norm(Br_ex) + std::norm(Bz_ex)) * wq;
        }
    }

    FieldErrors fe;
    fe.L2_E_abs = std::sqrt(err_E2);
    fe.L2_E_ref = std::sqrt(ref_E2);
    fe.L2_E_rel = fe.L2_E_abs / std::max(fe.L2_E_ref, 1.0e-30);
    fe.energy_B_rel = std::sqrt(err_B2) / std::max(std::sqrt(ref_B2), 1.0e-30);
    return fe;
}

// Evaluate a field defined on a structured coarse mesh at an arbitrary point (r, z)
// inside coarse cell (ic, jc). Used for exact nested fine-mesh integration.
inline C eval_structured_field(
    const Mesh2D& mesh,
    const DofSpace& space,
    const std::vector<C>& u_dof,
    int ic,
    int jc,
    double r,
    double z) {
    const double r0 = mesh.r_grid[ic];
    const double r1 = mesh.r_grid[ic + 1];
    const double z0 = mesh.z_grid[jc];
    const double z1 = mesh.z_grid[jc + 1];
    const double xi = (r - r0) / (r1 - r0);
    const double eta = (z - z0) / (z1 - z0);
    const int base_tri = 2 * (jc * mesh.nr_cells + ic);

    int tri_idx = base_tri;
    std::array<double, 3> lam{};
    if (xi >= eta) {
        // Lower-right triangle: v00 (0,0), v10 (1,0), v11 (1,1)
        tri_idx = base_tri;
        lam = {1.0 - xi, xi - eta, eta};
    } else {
        // Upper-left triangle: v00 (0,0), v11 (1,1), v01 (0,1)
        tri_idx = base_tri + 1;
        lam = {1.0 - eta, xi, eta - xi};
    }

    const int n_loc = (space.order == Order::P1) ? 3 : 6;
    const auto& dofs = space.tri_dofs[tri_idx];
    std::array<double, 6> N{};
    if (space.order == Order::P1) {
        N[0] = lam[0];
        N[1] = lam[1];
        N[2] = lam[2];
    } else {
        N[0] = lam[0] * (2.0 * lam[0] - 1.0);
        N[1] = lam[1] * (2.0 * lam[1] - 1.0);
        N[2] = lam[2] * (2.0 * lam[2] - 1.0);
        N[3] = 4.0 * lam[0] * lam[1];
        N[4] = 4.0 * lam[1] * lam[2];
        N[5] = 4.0 * lam[2] * lam[0];
    }
    C val{0.0, 0.0};
    for (int i = 0; i < n_loc; ++i) val += u_dof[dofs[i]] * N[i];
    return val;
}

struct NestedRefErrors {
    double L2_E_full_rel = 0.0;
    double L2_E_plasma_rel = 0.0;
    double L2_Q_plasma_rel = 0.0;
};

// Exact comparison of coarse solution against a strictly nested finer structured reference mesh.
inline NestedRefErrors compute_nested_ref_errors(
    const Mesh2D& coarse_mesh,
    const DofSpace& coarse_space,
    const std::vector<C>& E_coarse,
    const Mesh2D& fine_mesh,
    const DofSpace& fine_space,
    const std::vector<C>& E_fine,
    int plasma_region,
    const SigmaFn& plasma_sigma_fn) {
    if (!coarse_mesh.is_structured || !fine_mesh.is_structured) {
        throw std::invalid_argument("Nested comparison requires structured meshes");
    }
    if (fine_mesh.nr_cells % coarse_mesh.nr_cells != 0 ||
        fine_mesh.nz_cells % coarse_mesh.nz_cells != 0) {
        throw std::invalid_argument("Fine mesh must be an integer subdivision of coarse mesh");
    }
    const int sr = fine_mesh.nr_cells / coarse_mesh.nr_cells;
    const int sz = fine_mesh.nz_cells / coarse_mesh.nz_cells;
    const int n_loc_f = (fine_space.order == Order::P1) ? 3 : 6;

    double e_full_err = 0.0, e_full_ref = 0.0;
    double e_pl_err = 0.0, e_pl_ref = 0.0;
    double q_pl_err = 0.0, q_pl_ref = 0.0;

    for (int jf = 0; jf < fine_mesh.nz_cells; ++jf) {
        const int jc = jf / sz;
        for (int if_ = 0; if_ < fine_mesh.nr_cells; ++if_) {
            const int ic = if_ / sr;
            const int base_f = 2 * (jf * fine_mesh.nr_cells + if_);
            for (int sub = 0; sub < 2; ++sub) {
                const int ef = base_f + sub;
                const auto& tf = fine_mesh.tris[ef];
                const TriGeom gf = compute_tri_geom(fine_mesh, tf);
                const auto& dofs_f = fine_space.tri_dofs[ef];

                for (const auto& q : kDunavant12) {
                    const std::array<double, 3> lam = {q[0], q[1], q[2]};
                    const double rq = lam[0] * gf.r[0] + lam[1] * gf.r[1] + lam[2] * gf.r[2];
                    const double zq = lam[0] * gf.z[0] + lam[1] * gf.z[1] + lam[2] * gf.z[2];
                    const double wq = 2.0 * pi * rq * gf.area * q[3];
                    const ShapeEval sh_f = eval_shape(fine_space.order, lam, gf);

                    C Ef{0.0, 0.0};
                    for (int i = 0; i < n_loc_f; ++i) Ef += E_fine[dofs_f[i]] * sh_f.N[i];
                    const C Ec = eval_structured_field(coarse_mesh, coarse_space, E_coarse, ic, jc, rq, zq);

                    const double dE2 = std::norm(Ec - Ef);
                    const double rE2 = std::norm(Ef);
                    e_full_err += dE2 * wq;
                    e_full_ref += rE2 * wq;

                    if (tf.region == plasma_region) {
                        e_pl_err += dE2 * wq;
                        e_pl_ref += rE2 * wq;
                        const double sig_re = plasma_sigma_fn(tf.region, ef, rq, zq).real();
                        const double Qc = 0.5 * sig_re * std::norm(Ec);
                        const double Qf = 0.5 * sig_re * std::norm(Ef);
                        q_pl_err += (Qc - Qf) * (Qc - Qf) * wq;
                        q_pl_ref += Qf * Qf * wq;
                    }
                }
            }
        }
    }

    NestedRefErrors out;
    out.L2_E_full_rel = std::sqrt(e_full_err) / std::max(std::sqrt(e_full_ref), 1.0e-30);
    out.L2_E_plasma_rel = std::sqrt(e_pl_err) / std::max(std::sqrt(e_pl_ref), 1.0e-30);
    out.L2_Q_plasma_rel = std::sqrt(q_pl_err) / std::max(std::sqrt(q_pl_ref), 1.0e-30);
    return out;
}

} // namespace ef::em_p2
