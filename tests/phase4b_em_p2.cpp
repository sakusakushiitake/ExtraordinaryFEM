// Phase 4B-1 Standalone C++20 Axisymmetric TE / A_phi P1 vs P2 Benchmark Driver
// Covers all 4 Advisor #5 §12.1 mandatory benchmark cases + _core cross-check export.
//
// Build (zero warnings, no extra link libs):
//   g++ -O3 -std=c++20 -Wall -Wextra -I. -I.tools/eigen-3.4.0 tests/phase4b_em_p2.cpp -o phase4b_em_p2.exe

#include "validation/em_p2.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <psapi.h>
#endif

using namespace ef::em_p2;

namespace {

// First positive root of J_1(x) = 0
constexpr double kAlpha11 = 3.831705970207512315614435886308;

double get_peak_rss_mb() {
#ifdef _WIN32
    using Fn = BOOL(WINAPI*)(HANDLE, PPROCESS_MEMORY_COUNTERS, DWORD);
    static Fn fn = reinterpret_cast<Fn>(
        reinterpret_cast<void*>(GetProcAddress(GetModuleHandleA("kernel32.dll"), "K32GetProcessMemoryInfo")));
    if (fn) {
        PROCESS_MEMORY_COUNTERS pmc{};
        if (fn(GetCurrentProcess(), &pmc, sizeof(pmc))) {
            return static_cast<double>(pmc.PeakWorkingSetSize) / (1024.0 * 1024.0);
        }
    }
#endif
    return 0.0;
}

double get_current_rss_mb() {
#ifdef _WIN32
    using Fn = BOOL(WINAPI*)(HANDLE, PPROCESS_MEMORY_COUNTERS, DWORD);
    static Fn fn = reinterpret_cast<Fn>(
        reinterpret_cast<void*>(GetProcAddress(GetModuleHandleA("kernel32.dll"), "K32GetProcessMemoryInfo")));
    if (fn) {
        PROCESS_MEMORY_COUNTERS pmc{};
        if (fn(GetCurrentProcess(), &pmc, sizeof(pmc))) {
            return static_cast<double>(pmc.WorkingSetSize) / (1024.0 * 1024.0);
        }
    }
#endif
    return 0.0;
}

std::string fmt_d(double v) {
    if (!std::isfinite(v)) return "null";
    std::ostringstream oss;
    oss << std::setprecision(16) << v;
    return oss.str();
}

// ============================================================================
// Case 1: Analytic Cylindrical Cavity TE_011 (PEC cylinder)
// ============================================================================
void run_case1(std::ostream& out) {
    const double R = 0.15;
    const double H = 0.20;
    const double kr = kAlpha11 / R;
    const double kz = pi / H;
    const double k011_sq = kr * kr + kz * kz;
    const double f011_exact = c0 * std::sqrt(k011_sq) / (2.0 * pi);

    // Driven off-resonance inhomogeneous problem with slight bulk conductivity so P_in > 0
    const double f_drive = 1.15 * f011_exact;
    const double w_drive = 2.0 * pi * f_drive;
    const double k_drive = w_drive / c0;
    const double sigma_bulk = 0.05; // S/m
    const double A0 = 1.0e-6;       // T*m

    std::vector<RegionMaterial> mats_lossless(1);
    mats_lossless[0] = RegionMaterial{1.0, 0.0, 0.0, 1.0, {0.0, 0.0}};

    std::vector<RegionMaterial> mats_driven(1);
    mats_driven[0] = RegionMaterial{1.0, 0.0, sigma_bulk, 1.0, {0.0, 0.0}};

    auto exact_A_Br_Bz = [=](int /*reg*/, double r, double z) -> std::array<C, 3> {
        const double j1 = std::cyl_bessel_j(1, kr * r);
        const double j0 = std::cyl_bessel_j(0, kr * r);
        const double sz = std::sin(kz * z);
        const double cz = std::cos(kz * z);
        const C A = C(A0 * j1 * sz, 0.0);
        const C Br = C(-A0 * kz * j1 * cz, 0.0);
        const C Bz = C(A0 * kr * j0 * sz, 0.0);
        return {A, Br, Bz};
    };

    const C src_factor = C(k011_sq - k_drive * k_drive, w_drive * mu0 * sigma_bulk) / mu0;
    SourceFn src_fn = [=](int /*reg*/, int /*tri*/, double r, double z) -> C {
        const double j1 = std::cyl_bessel_j(1, kr * r);
        const double sz = std::sin(kz * z);
        return src_factor * (A0 * j1 * sz);
    };

    const std::vector<int> grid_n = {4, 8, 16, 32, 64};

    out << "  \"case1_cavity_te011\": {\n";
    out << "    \"R\": " << fmt_d(R) << ", \"H\": " << fmt_d(H)
        << ", \"alpha_11\": " << fmt_d(kAlpha11)
        << ", \"f011_exact_hz\": " << fmt_d(f011_exact)
        << ", \"f_drive_hz\": " << fmt_d(f_drive) << ",\n";

    for (int oi = 0; oi < 2; ++oi) {
        const Order ord = (oi == 0) ? Order::P1 : Order::P2;
        out << "    \"" << (oi == 0 ? "p1" : "p2") << "\": [\n";
        for (size_t gi = 0; gi < grid_n.size(); ++gi) {
            const int n = grid_n[gi];
            const auto r_coords = Mesh2D::subdivide_coords({0.0, R}, n);
            const auto z_coords = Mesh2D::subdivide_coords({0.0, H}, n);
            auto mesh = Mesh2D::make_structured(
                r_coords, z_coords,
                [](double, double) { return 0; },
                [](int side, double, double) -> std::pair<BcKind, double> {
                    return {side == 0 ? BcKind::Axis : BcKind::PEC, 0.0};
                });
            auto space = DofSpace::build(mesh, ord);

            // Eigenvalue test (shift = 0.92 * exact k011^2)
            auto eig = solve_te_eigenmode(mesh, space, mats_lossless, 0.92 * k011_sq);
            const double freq_rel_err = std::abs(eig.freq_hz - f011_exact) / f011_exact;

            // Driven solve test
            SolveOptions opts;
            opts.current_source = src_fn;
            auto sol = solve_te(mesh, space, w_drive, mats_driven, opts);
            auto errs = compute_analytic_errors(mesh, space, sol.A_phi, w_drive, mats_driven, exact_A_Br_Bz);

            // Axis regularity check: max |A_phi| on r = 0 and B_z near (r->0+, H/2)
            double max_axis_A = 0.0;
            for (int d = 0; d < space.n_dofs; ++d) {
                if (space.coords[d].r <= 1.0e-14) {
                    max_axis_A = std::max(max_axis_A, std::abs(sol.A_phi[d]));
                }
            }
            const double r_probe = 0.25 * (R / static_cast<double>(n));
            const C A_probe = eval_structured_field(mesh, space, sol.A_phi, 0, n / 2, r_probe, 0.5 * H);
            const double ratio_near_axis = std::abs(A_probe) / r_probe;
            const double exact_ratio_axis = 0.5 * A0 * kr; // lim_{r->0} J_1(kr*r)/r = kr/2
            const double axis_slope_rel_err = std::abs(ratio_near_axis - exact_ratio_axis) / exact_ratio_axis;

            out << "      {"
                << "\"n\": " << n
                << ", \"h\": " << fmt_d(mesh.max_edge_length())
                << ", \"dofs\": " << sol.total_dofs
                << ", \"free_dofs\": " << sol.free_dofs
                << ", \"nnz\": " << sol.nnz
                << ", \"L2_E_rel\": " << fmt_d(errs.L2_E_rel)
                << ", \"energy_B_rel\": " << fmt_d(errs.energy_B_rel)
                << ", \"freq_hz\": " << fmt_d(eig.freq_hz)
                << ", \"freq_rel_err\": " << fmt_d(freq_rel_err)
                << ", \"eigen_residual\": " << fmt_d(eig.eigen_rel_residual)
                << ", \"power_balance_rel_err\": " << fmt_d(sol.power_balance_rel_err)
                << ", \"max_axis_A\": " << fmt_d(max_axis_A)
                << ", \"axis_slope_rel_err\": " << fmt_d(axis_slope_rel_err)
                << ", \"total_ms\": " << fmt_d(sol.total_ms)
                << "}" << (gi + 1 < grid_n.size() ? "," : "") << "\n";
        }
        out << "    ]" << (oi == 0 ? "," : "") << "\n";
    }
    out << "  },\n";
}

// ============================================================================
// Case 2: Layered Dielectric Interface (er1 = 1.0, er2 = 3.8 quartz window)
// ============================================================================
double solve_layered_dispersion_k0(double R, double H, double z0, double er1, double er2) {
    const double kr = kAlpha11 / R;
    const double d2 = H - z0;
    // Fundamental trapped TE_011 mode: er1*k0^2 < kr^2 < er2*k0^2
    // Dispersion: tanh(gamma1 * z0)/gamma1 + tan(beta2 * d2)/beta2 = 0
    // with beta2 * d2 in (pi/2, pi).
    const double b2_lo = 0.5 * pi / d2 + 1.0e-6;
    const double b2_hi = std::min(pi / d2 - 1.0e-6, std::sqrt((er2 / er1 - 1.0) * kr * kr) - 1.0e-6);

    auto f = [&](double b2) -> double {
        const double k0_sq = (kr * kr + b2 * b2) / er2;
        const double g1 = std::sqrt(kr * kr - er1 * k0_sq);
        return std::tanh(g1 * z0) / g1 + std::tan(b2 * d2) / b2;
    };

    double lo = b2_lo;
    double hi = b2_hi;
    double flo = f(lo);
    if (flo >= 0.0) {
        throw std::runtime_error("Layered dispersion bracket lower bound invalid");
    }
    for (int it = 0; it < 100; ++it) {
        const double mid = 0.5 * (lo + hi);
        const double fm = f(mid);
        if (fm < 0.0) lo = mid;
        else hi = mid;
        if (hi - lo < 1.0e-15 * std::max(1.0, mid)) break;
    }
    const double b2 = 0.5 * (lo + hi);
    return std::sqrt((kr * kr + b2 * b2) / er2);
}

void run_case2(std::ostream& out) {
    const double R = 0.15;
    const double H = 0.20;
    const double z0 = 0.12;
    const double er1 = 1.0;
    const double er2 = 3.8;
    const double kr = kAlpha11 / R;

    const double k0_eig = solve_layered_dispersion_k0(R, H, z0, er1, er2);
    const double f_eig = c0 * k0_eig / (2.0 * pi);
    const double g1 = std::sqrt(kr * kr - er1 * k0_eig * k0_eig);
    const double b2 = std::sqrt(er2 * k0_eig * k0_eig - kr * kr);
    const double sh1 = std::sinh(g1 * z0);
    const double sn2 = std::sin(b2 * (H - z0));

    // Driven off-resonance frequency
    const double f_drive = 0.85 * f_eig;
    const double w_drive = 2.0 * pi * f_drive;
    const double k_drive = w_drive / c0;
    const double A0 = 1.0e-6;

    std::vector<RegionMaterial> mats(2);
    mats[0] = RegionMaterial{er1, 0.0, 0.0, 1.0, {0.0, 0.0}};
    mats[1] = RegionMaterial{er2, 0.0, 0.0, 1.0, {0.0, 0.0}};

    auto exact_Z_dZ = [=](int reg, double z) -> std::pair<double, double> {
        if (reg == 0) {
            return {std::sinh(g1 * z) / sh1, g1 * std::cosh(g1 * z) / sh1};
        }
        return {std::sin(b2 * (H - z)) / sn2, -b2 * std::cos(b2 * (H - z)) / sn2};
    };

    auto exact_A_Br_Bz = [=](int reg, double r, double z) -> std::array<C, 3> {
        const double j1 = std::cyl_bessel_j(1, kr * r);
        const double j0 = std::cyl_bessel_j(0, kr * r);
        const auto [Z, dZ] = exact_Z_dZ(reg, z);
        return {C(A0 * j1 * Z, 0.0), C(-A0 * j1 * dZ, 0.0), C(A0 * kr * j0 * Z, 0.0)};
    };

    // Exact source: mu0*J_phi = (k0_eig^2 - k_drive^2) * er(z) * A_exact
    SourceFn src_fn = [=](int reg, int /*tri*/, double r, double z) -> C {
        const double er = (reg == 0) ? er1 : er2;
        const double j1 = std::cyl_bessel_j(1, kr * r);
        const auto [Z, dZ] = exact_Z_dZ(reg, z);
        (void)dZ;
        return C((k0_eig * k0_eig - k_drive * k_drive) * er * A0 * j1 * Z / mu0, 0.0);
    };

    // Conforming base grid with interface z0 = 0.12 exact
    const std::vector<double> r_base = {0.0, 0.0375, 0.075, 0.1125, 0.15};
    const std::vector<double> z_base = {0.0, 0.04, 0.08, 0.12, 0.16, 0.20};
    const std::vector<int> subdivs = {1, 2, 4, 8, 16};

    out << "  \"case2_layered_dielectric\": {\n";
    out << "    \"R\": " << fmt_d(R) << ", \"H\": " << fmt_d(H) << ", \"z0\": " << fmt_d(z0)
        << ", \"er1\": " << fmt_d(er1) << ", \"er2\": " << fmt_d(er2)
        << ", \"f_eig_exact_hz\": " << fmt_d(f_eig)
        << ", \"f_drive_hz\": " << fmt_d(f_drive)
        << ", \"gamma1\": " << fmt_d(g1) << ", \"beta2\": " << fmt_d(b2)
        << ", \"dZ_continuity_check\": " << fmt_d(std::abs(exact_Z_dZ(0, z0).second - exact_Z_dZ(1, z0).second))
        << ",\n";

    for (int oi = 0; oi < 2; ++oi) {
        const Order ord = (oi == 0) ? Order::P1 : Order::P2;
        out << "    \"" << (oi == 0 ? "p1" : "p2") << "\": [\n";
        for (size_t si = 0; si < subdivs.size(); ++si) {
            const int s = subdivs[si];
            const auto r_coords = Mesh2D::subdivide_coords(r_base, s);
            const auto z_coords = Mesh2D::subdivide_coords(z_base, s);
            auto mesh = Mesh2D::make_structured(
                r_coords, z_coords,
                [z0](double, double zm) { return zm < z0 ? 0 : 1; },
                [](int side, double, double) -> std::pair<BcKind, double> {
                    return {side == 0 ? BcKind::Axis : BcKind::PEC, 0.0};
                });
            auto space = DofSpace::build(mesh, ord);

            auto eig = solve_te_eigenmode(mesh, space, mats, 0.92 * k0_eig * k0_eig);
            const double freq_rel_err = std::abs(eig.freq_hz - f_eig) / f_eig;

            SolveOptions opts;
            opts.current_source = src_fn;
            auto sol = solve_te(mesh, space, w_drive, mats, opts);
            auto errs = compute_analytic_errors(mesh, space, sol.A_phi, w_drive, mats, exact_A_Br_Bz);

            // Interface E_phi accuracy along z = z0 (and continuity across interface)
            double iface_max_err = 0.0;
            double iface_ref_max = 0.0;
            for (int d = 0; d < space.n_dofs; ++d) {
                if (std::abs(space.coords[d].z - z0) < 1.0e-12) {
                    const double r = space.coords[d].r;
                    const C E_ex = -I_unit * w_drive * C(A0 * std::cyl_bessel_j(1, kr * r), 0.0);
                    iface_max_err = std::max(iface_max_err, std::abs(sol.E_phi[d] - E_ex));
                    iface_ref_max = std::max(iface_ref_max, std::abs(E_ex));
                }
            }
            const double iface_rel_err = iface_max_err / std::max(iface_ref_max, 1.0e-30);

            out << "      {"
                << "\"subdiv\": " << s
                << ", \"h\": " << fmt_d(mesh.max_edge_length())
                << ", \"dofs\": " << sol.total_dofs
                << ", \"free_dofs\": " << sol.free_dofs
                << ", \"nnz\": " << sol.nnz
                << ", \"L2_E_rel\": " << fmt_d(errs.L2_E_rel)
                << ", \"energy_B_rel\": " << fmt_d(errs.energy_B_rel)
                << ", \"interface_E_rel_err\": " << fmt_d(iface_rel_err)
                << ", \"freq_hz\": " << fmt_d(eig.freq_hz)
                << ", \"freq_rel_err\": " << fmt_d(freq_rel_err)
                << ", \"total_ms\": " << fmt_d(sol.total_ms)
                << "}" << (si + 1 < subdivs.size() ? "," : "") << "\n";
        }
        out << "    ]" << (oi == 0 ? "," : "") << "\n";
    }
    out << "  },\n";
}

// ============================================================================
// Case 3: Finite-Conductivity Lossy Wall (Leontovich Impedance BC)
//   3a: 13.56 MHz Stainless Steel (sigma_w = 1.4e6 S/m), analytic sidewall
//   3b: 2.0 GHz Stainless Steel (sigma_w = 1.4e6 S/m), analytic sidewall
//   3c: 13.56 MHz Aluminum (sigma_w = 3.5e7 S/m), ALL-3-WALLS Leontovich
// ============================================================================
void run_case3_analytic_subcase(
    std::ostream& out,
    const std::string& label,
    double freq_hz,
    double sigma_w) {
    const double R = 0.15;
    const double H = 0.20;
    const double w = 2.0 * pi * freq_hz;
    const double k0 = w / c0;
    const double kr = kAlpha11 / R;
    const double kz = pi / H;
    const double J0 = 1.0e4;

    const C Zs = C(1.0, 1.0) * std::sqrt(w * mu0 / (2.0 * sigma_w));
    const C Ys = C(1.0, 0.0) / Zs;

    // Particular solution A_p(r,z) = A_p0 * J_1(kr*r) * sin(kz*z)
    const double A_p0 = (mu0 * J0) / (kr * kr + kz * kz - k0 * k0);
    const bool evanescent = (k0 < kz);
    const double kap = evanescent ? std::sqrt(kz * kz - k0 * k0) : std::sqrt(k0 * k0 - kz * kz);

    auto phi_fn = [=](double r) -> double {
        return evanescent ? std::cyl_bessel_i(1, kap * r) : std::cyl_bessel_j(1, kap * r);
    };
    auto psi_fn = [=](double r) -> double {
        // (1/r) d(r * phi)/dr = kap * I_0 or kap * J_0
        return evanescent ? (kap * std::cyl_bessel_i(0, kap * r)) : (kap * std::cyl_bessel_j(0, kap * r));
    };

    const double j0_a11 = std::cyl_bessel_j(0, kAlpha11);
    const C Ch = (-A_p0 * kr * j0_a11) / (C(psi_fn(R), 0.0) + I_unit * (w * mu0) * Ys * phi_fn(R));
    const C E_wall_peak = -I_unit * w * (Ch * phi_fn(R));
    const double P_wall_exact = 0.5 * Ys.real() * std::norm(E_wall_peak) * (2.0 * pi * R) * (0.5 * H);

    std::vector<RegionMaterial> mats(1);
    mats[0] = RegionMaterial{1.0, 0.0, 0.0, 1.0, {0.0, 0.0}};

    SourceFn src_fn = [=](int, int, double r, double z) -> C {
        return C(J0 * std::cyl_bessel_j(1, kr * r) * std::sin(kz * z), 0.0);
    };

    auto exact_A_Br_Bz = [=](int, double r, double z) -> std::array<C, 3> {
        const double j1 = std::cyl_bessel_j(1, kr * r);
        const double j0 = std::cyl_bessel_j(0, kr * r);
        const double sz = std::sin(kz * z);
        const double cz = std::cos(kz * z);
        const C Ar = C(A_p0 * j1, 0.0) + Ch * phi_fn(r);
        const C Bzr = C(A_p0 * kr * j0, 0.0) + Ch * psi_fn(r);
        return {Ar * sz, -kz * Ar * cz, Bzr * sz};
    };

    const std::vector<int> grid_n = {4, 8, 16, 32, 64};

    out << "    \"" << label << "\": {\n";
    out << "      \"freq_hz\": " << fmt_d(freq_hz)
        << ", \"sigma_w\": " << fmt_d(sigma_w)
        << ", \"P_wall_exact_W\": " << fmt_d(P_wall_exact) << ",\n";

    for (int oi = 0; oi < 2; ++oi) {
        const Order ord = (oi == 0) ? Order::P1 : Order::P2;
        out << "      \"" << (oi == 0 ? "p1" : "p2") << "\": [\n";
        for (size_t gi = 0; gi < grid_n.size(); ++gi) {
            const int n = grid_n[gi];
            const auto r_coords = Mesh2D::subdivide_coords({0.0, R}, n);
            const auto z_coords = Mesh2D::subdivide_coords({0.0, H}, n);
            auto mesh = Mesh2D::make_structured(
                r_coords, z_coords,
                [](double, double) { return 0; },
                [sigma_w](int side, double, double) -> std::pair<BcKind, double> {
                    if (side == 0) return {BcKind::Axis, 0.0};
                    if (side == 1) return {BcKind::Impedance, sigma_w};
                    return {BcKind::PEC, 0.0};
                });
            auto space = DofSpace::build(mesh, ord);
            SolveOptions opts;
            opts.current_source = src_fn;
            auto sol = solve_te(mesh, space, w, mats, opts);
            auto errs = compute_analytic_errors(mesh, space, sol.A_phi, w, mats, exact_A_Br_Bz);
            const double pwall_rel_err = std::abs(sol.P_wall - P_wall_exact) / std::max(P_wall_exact, 1.0e-30);

            out << "        {"
                << "\"n\": " << n
                << ", \"h\": " << fmt_d(mesh.max_edge_length())
                << ", \"dofs\": " << sol.total_dofs
                << ", \"nnz\": " << sol.nnz
                << ", \"P_in_W\": " << fmt_d(sol.P_in)
                << ", \"P_wall_W\": " << fmt_d(sol.P_wall)
                << ", \"P_wall_rel_err\": " << fmt_d(pwall_rel_err)
                << ", \"power_balance_rel_err\": " << fmt_d(sol.power_balance_rel_err)
                << ", \"L2_E_rel\": " << fmt_d(errs.L2_E_rel)
                << ", \"energy_B_rel\": " << fmt_d(errs.energy_B_rel)
                << ", \"total_ms\": " << fmt_d(sol.total_ms)
                << "}" << (gi + 1 < grid_n.size() ? "," : "") << "\n";
        }
        out << "      ]" << (oi == 0 ? "," : "") << "\n";
    }
    out << "    }";
}

void run_case3_all_walls(std::ostream& out) {
    const double R = 0.15;
    const double H = 0.20;
    const double freq_hz = 13.56e6;
    const double w = 2.0 * pi * freq_hz;
    const double sigma_w = 3.5e7; // Aluminum
    const double kr = kAlpha11 / R;
    const double kz = pi / H;
    const double J0 = 1.0e4;

    std::vector<RegionMaterial> mats(1);
    mats[0] = RegionMaterial{1.0, 0.0, 0.0, 1.0, {0.0, 0.0}};
    SourceFn src_fn = [=](int, int, double r, double z) -> C {
        return C(J0 * std::cyl_bessel_j(1, kr * r) * std::sin(kz * z), 0.0);
    };

    // High-res P2 reference (n=64)
    auto make_m = [&](int n) {
        return Mesh2D::make_structured(
            Mesh2D::subdivide_coords({0.0, R}, n),
            Mesh2D::subdivide_coords({0.0, H}, n),
            [](double, double) { return 0; },
            [sigma_w](int side, double, double) -> std::pair<BcKind, double> {
                if (side == 0) return {BcKind::Axis, 0.0};
                return {BcKind::Impedance, sigma_w};
            });
    };
    auto ref_mesh = make_m(64);
    auto ref_space = DofSpace::build(ref_mesh, Order::P2);
    SolveOptions opts;
    opts.current_source = src_fn;
    auto ref_sol = solve_te(ref_mesh, ref_space, w, mats, opts);

    out << "    \"all_walls_al_13p56mhz\": {\n";
    out << "      \"freq_hz\": " << fmt_d(freq_hz)
        << ", \"sigma_w\": " << fmt_d(sigma_w)
        << ", \"P_wall_ref_W\": " << fmt_d(ref_sol.P_wall)
        << ", \"ref_power_balance_rel_err\": " << fmt_d(ref_sol.power_balance_rel_err) << ",\n";

    const std::vector<int> grid_n = {4, 8, 16, 32};
    for (int oi = 0; oi < 2; ++oi) {
        const Order ord = (oi == 0) ? Order::P1 : Order::P2;
        out << "      \"" << (oi == 0 ? "p1" : "p2") << "\": [\n";
        for (size_t gi = 0; gi < grid_n.size(); ++gi) {
            const int n = grid_n[gi];
            auto mesh = make_m(n);
            auto space = DofSpace::build(mesh, ord);
            auto sol = solve_te(mesh, space, w, mats, opts);
            const double pwall_rel = std::abs(sol.P_wall - ref_sol.P_wall) / std::max(ref_sol.P_wall, 1.0e-30);
            out << "        {"
                << "\"n\": " << n
                << ", \"h\": " << fmt_d(mesh.max_edge_length())
                << ", \"dofs\": " << sol.total_dofs
                << ", \"P_in_W\": " << fmt_d(sol.P_in)
                << ", \"P_wall_W\": " << fmt_d(sol.P_wall)
                << ", \"P_wall_rel_err\": " << fmt_d(pwall_rel)
                << ", \"power_balance_rel_err\": " << fmt_d(sol.power_balance_rel_err)
                << "}" << (gi + 1 < grid_n.size() ? "," : "") << "\n";
        }
        out << "      ]" << (oi == 0 ? "," : "") << "\n";
    }
    out << "    }\n";
}

void run_case3(std::ostream& out) {
    out << "  \"case3_lossy_wall\": {\n";
    run_case3_analytic_subcase(out, "sidewall_ss_13p56mhz", 13.56e6, 1.4e6);
    out << ",\n";
    run_case3_analytic_subcase(out, "sidewall_ss_2ghz", 2.0e9, 1.4e6);
    out << ",\n";
    run_case3_all_walls(out);
    out << "  },\n";
}

// ============================================================================
// Case 4: Frozen-Plasma ICP Complex Conductivity (13.56 MHz, icp_sih4_ar geom)
// ============================================================================
struct IcpSetup {
    double R = 0.200;
    double H_plasma = 0.085;
    double z_win_top = 0.103;    // window thickness 0.018
    double z_coil_bot = 0.108;   // standoff 0.005
    double z_coil_top = 0.118;   // coil_height 0.010
    double z_top = 0.153;        // shield_height 0.050 above window
    std::array<double, 4> coil_r = {0.035, 0.080, 0.125, 0.170};
    double coil_w = 0.010;
    double coil_h = 0.010;
    double J_coil = 1.0e6;       // A/m^2 peak
    double freq_hz = 13.56e6;
    double omega = 2.0 * pi * 13.56e6;
    double wall_sigma = 0.0;     // 0 => PEC (matches icp_sih4_ar default)

    // Smooth spatially varying complex plasma conductivity (strong skin effect, delta ~ 1.6 cm)
    double ne_bg = 5.0e15;
    double ne_peak = 2.5e17;
    double nu_0 = 8.0e7;

    std::vector<double> r_base = {
        0.0, 0.015, 0.030, 0.040, 0.0575, 0.075, 0.085, 0.1025,
        0.120, 0.130, 0.1475, 0.165, 0.175, 0.1875, 0.200
    };
    std::vector<double> z_base = {
        0.0, 0.02125, 0.0425, 0.06375, 0.085, 0.094, 0.103, 0.108, 0.118, 0.1355, 0.153
    };

    int classify_region(double r, double z) const {
        if (z < H_plasma) return 0; // Plasma
        if (z < z_win_top) return 1; // Quartz window
        if (z > z_coil_bot && z < z_coil_top) {
            for (double rc : coil_r) {
                if (std::abs(r - rc) < 0.5 * coil_w) return 3; // Coil
            }
        }
        return 2; // Air / vacuum enclosure
    }

    std::vector<RegionMaterial> materials() const {
        return {
            RegionMaterial{1.0, 0.0, 0.0, 1.0, {0.0, 0.0}},             // 0: Plasma
            RegionMaterial{3.78, 0.0002, 0.0, 1.0, {0.0, 0.0}},         // 1: Quartz
            RegionMaterial{1.0, 0.0, 0.0, 1.0, {0.0, 0.0}},             // 2: Vacuum/air
            RegionMaterial{1.0, 0.0, 0.0, 1.0, {J_coil, 0.0}}           // 3: 4-turn coil
        };
    }

    double eval_ne(double r, double z) const {
        const double cr = std::cos(0.5 * pi * r / R);
        const double sz = std::sin(pi * z / H_plasma);
        const double dz = (z - 0.68 * H_plasma) / (0.20 * H_plasma);
        const double peak = 0.4 + 0.6 * std::exp(-0.5 * dz * dz);
        return ne_bg + ne_peak * (cr * cr) * std::max(0.0, sz) * peak;
    }

    double eval_nu(double /*r*/, double z) const {
        return nu_0 * (1.0 + 0.35 * std::clamp(z / H_plasma, 0.0, 1.0));
    }

    C eval_sigma(int region, double r, double z) const {
        if (region != 0) return C(0.0, 0.0);
        const double ne = eval_ne(r, z);
        const double nu = eval_nu(r, z);
        return (ne * q_e * q_e / m_e) / C(nu, omega);
    }

    Mesh2D make_mesh(int subdiv, double sw = 0.0) const {
        return Mesh2D::make_structured(
            Mesh2D::subdivide_coords(r_base, subdiv),
            Mesh2D::subdivide_coords(z_base, subdiv),
            [this](double rm, double zm) { return classify_region(rm, zm); },
            [sw](int side, double, double) -> std::pair<BcKind, double> {
                if (side == 0) return {BcKind::Axis, 0.0};
                if (sw > 0.0) return {BcKind::Impedance, sw};
                return {BcKind::PEC, 0.0};
            });
    }
};

void run_case4(std::ostream& out, int ref_subdiv) {
    IcpSetup icp;
    const auto mats = icp.materials();
    SigmaFn sig_fn = [&icp](int reg, int /*tri*/, double r, double z) -> C {
        return icp.eval_sigma(reg, r, z);
    };

    SolveOptions opts;
    opts.plasma_sigma = sig_fn;
    opts.coil_I_peak = icp.J_coil * icp.coil_w * icp.coil_h; // 100 A peak per turn
    opts.plasma_region = 0;

    // Reference high-res P2 solve
    auto ref_mesh = icp.make_mesh(ref_subdiv, 0.0);
    auto ref_space = DofSpace::build(ref_mesh, Order::P2);
    auto ref_sol = solve_te(ref_mesh, ref_space, icp.omega, mats, opts);

    // Also run a lossy-wall check (Aluminum sigma_w = 3.5e7 S/m) at subdiv=4 to audit P_wall + P_plasma + P_diel
    auto lossy_mesh = icp.make_mesh(4, 3.5e7);
    auto lossy_space = DofSpace::build(lossy_mesh, Order::P2);
    auto lossy_sol = solve_te(lossy_mesh, lossy_space, icp.omega, mats, opts);

    out << "  \"case4_icp_frozen_plasma\": {\n";
    out << "    \"freq_hz\": " << fmt_d(icp.freq_hz)
        << ", \"R\": " << fmt_d(icp.R)
        << ", \"H_plasma\": " << fmt_d(icp.H_plasma)
        << ", \"coil_I_peak_A\": " << fmt_d(opts.coil_I_peak)
        << ", \"ref_subdiv\": " << ref_subdiv
        << ", \"ref_dofs\": " << ref_sol.total_dofs
        << ", \"ref_free_dofs\": " << ref_sol.free_dofs
        << ", \"ref_nnz\": " << ref_sol.nnz
        << ", \"ref_total_ms\": " << fmt_d(ref_sol.total_ms)
        << ", \"ref_P_in_W\": " << fmt_d(ref_sol.P_in)
        << ", \"ref_P_abs_W\": " << fmt_d(ref_sol.P_plasma)
        << ", \"ref_P_diel_W\": " << fmt_d(ref_sol.P_diel)
        << ", \"ref_Z_coil_re_ohm\": " << fmt_d(ref_sol.Z_coil.real())
        << ", \"ref_Z_coil_im_ohm\": " << fmt_d(ref_sol.Z_coil.imag())
        << ", \"ref_power_balance_rel_err\": " << fmt_d(ref_sol.power_balance_rel_err)
        << ", \"lossy_wall_check_P_wall_W\": " << fmt_d(lossy_sol.P_wall)
        << ", \"lossy_wall_check_balance_err\": " << fmt_d(lossy_sol.power_balance_rel_err)
        << ",\n";

    const std::vector<int> p1_subdivs = {1, 2, 4, 8, 16};
    const std::vector<int> p2_subdivs = {1, 2, 4, 8};

    for (int oi = 0; oi < 2; ++oi) {
        const Order ord = (oi == 0) ? Order::P1 : Order::P2;
        const auto& all_subdivs = (oi == 0) ? p1_subdivs : p2_subdivs;
        std::vector<int> subdivs;
        for (int s : all_subdivs) {
            if (s <= ref_subdiv && !(oi == 1 && s == ref_subdiv)) subdivs.push_back(s);
        }
        out << "    \"" << (oi == 0 ? "p1" : "p2") << "\": [\n";
        for (size_t si = 0; si < subdivs.size(); ++si) {
            const int s = subdivs[si];
            auto mesh = icp.make_mesh(s, 0.0);
            auto space = DofSpace::build(mesh, ord);
            auto sol = solve_te(mesh, space, icp.omega, mats, opts);
            auto nerr = compute_nested_ref_errors(
                mesh, space, sol.E_phi,
                ref_mesh, ref_space, ref_sol.E_phi,
                0, sig_fn);

            const double dP_rel = std::abs(sol.P_plasma - ref_sol.P_plasma) / std::max(ref_sol.P_plasma, 1.0e-30);
            const double dZ_rel = std::abs(sol.Z_coil - ref_sol.Z_coil) / std::max(std::abs(ref_sol.Z_coil), 1.0e-30);

            out << "      {"
                << "\"subdiv\": " << s
                << ", \"tris\": " << mesh.tris.size()
                << ", \"h\": " << fmt_d(mesh.max_edge_length())
                << ", \"dofs\": " << sol.total_dofs
                << ", \"free_dofs\": " << sol.free_dofs
                << ", \"nnz\": " << sol.nnz
                << ", \"matrix_bytes\": " << sol.matrix_bytes
                << ", \"assembly_ms\": " << fmt_d(sol.assembly_ms)
                << ", \"analyze_ms\": " << fmt_d(sol.analyze_ms)
                << ", \"factor_ms\": " << fmt_d(sol.factor_ms)
                << ", \"solve_ms\": " << fmt_d(sol.solve_ms)
                << ", \"total_ms\": " << fmt_d(sol.total_ms)
                << ", \"linear_rel_residual\": " << fmt_d(sol.linear_rel_residual)
                << ", \"P_in_W\": " << fmt_d(sol.P_in)
                << ", \"P_abs_W\": " << fmt_d(sol.P_plasma)
                << ", \"P_diel_W\": " << fmt_d(sol.P_diel)
                << ", \"Z_coil_re_ohm\": " << fmt_d(sol.Z_coil.real())
                << ", \"Z_coil_im_ohm\": " << fmt_d(sol.Z_coil.imag())
                << ", \"power_balance_rel_err\": " << fmt_d(sol.power_balance_rel_err)
                << ", \"L2_E_full_rel\": " << fmt_d(nerr.L2_E_full_rel)
                << ", \"L2_E_plasma_rel\": " << fmt_d(nerr.L2_E_plasma_rel)
                << ", \"L2_Q_plasma_rel\": " << fmt_d(nerr.L2_Q_plasma_rel)
                << ", \"dP_abs_rel\": " << fmt_d(dP_rel)
                << ", \"dZ_coil_rel\": " << fmt_d(dZ_rel)
                << "}" << (si + 1 < subdivs.size() ? "," : "") << "\n";
        }
        out << "    ]" << (oi == 0 ? "," : "") << "\n";
    }
    out << "  }\n";
}

// Isolated single Case 4 run for unpolluted OS-level peak RSS & cold timing
void run_single_case4(Order ord, int subdiv) {
    IcpSetup icp;
    const auto mats = icp.materials();
    SigmaFn sig_fn = [&icp](int reg, int /*tri*/, double r, double z) -> C {
        return icp.eval_sigma(reg, r, z);
    };
    SolveOptions opts;
    opts.plasma_sigma = sig_fn;
    opts.coil_I_peak = icp.J_coil * icp.coil_w * icp.coil_h;
    opts.plasma_region = 0;

    auto mesh = icp.make_mesh(subdiv, 0.0);
    auto space = DofSpace::build(mesh, ord);
    auto sol = solve_te(mesh, space, icp.omega, mats, opts);
    const double peak_rss = get_peak_rss_mb();
    const double cur_rss = get_current_rss_mb();

    std::cout << "{"
              << "\"order\": \"" << (ord == Order::P1 ? "p1" : "p2") << "\""
              << ", \"subdiv\": " << subdiv
              << ", \"dofs\": " << sol.total_dofs
              << ", \"free_dofs\": " << sol.free_dofs
              << ", \"nnz\": " << sol.nnz
              << ", \"matrix_bytes\": " << sol.matrix_bytes
              << ", \"assembly_ms\": " << fmt_d(sol.assembly_ms)
              << ", \"analyze_ms\": " << fmt_d(sol.analyze_ms)
              << ", \"factor_ms\": " << fmt_d(sol.factor_ms)
              << ", \"solve_ms\": " << fmt_d(sol.solve_ms)
              << ", \"total_ms\": " << fmt_d(sol.total_ms)
              << ", \"peak_rss_mb\": " << fmt_d(peak_rss)
              << ", \"current_rss_mb\": " << fmt_d(cur_rss)
              << ", \"P_abs_W\": " << fmt_d(sol.P_plasma)
              << ", \"Z_coil_re_ohm\": " << fmt_d(sol.Z_coil.real())
              << ", \"Z_coil_im_ohm\": " << fmt_d(sol.Z_coil.imag())
              << "}\n";
}

// Exact P1 element-averaged sigma solve matching core/electromagnetics.cpp::Wave::te
// so Python can cross-check directly against extraordinaryfem._core.Mesh.field("te", ...).
void run_core_crosscheck(int subdiv) {
    IcpSetup icp;
    const auto mats = icp.materials();
    auto mesh = icp.make_mesh(subdiv, 0.0);
    auto space = DofSpace::build(mesh, Order::P1);

    // Precompute nodal Drude sigma (at every vertex) and triangle-average sigma matching Wave::te
    std::vector<C> nodal_sigma(mesh.nodes.size(), C(0.0, 0.0));
    for (size_t i = 0; i < mesh.nodes.size(); ++i) {
        nodal_sigma[i] = icp.eval_sigma(0, mesh.nodes[i].r, mesh.nodes[i].z);
    }
    std::vector<C> tri_sigma(mesh.tris.size(), C(0.0, 0.0));
    for (size_t e = 0; e < mesh.tris.size(); ++e) {
        if (mesh.tris[e].region == 0) {
            const auto& v = mesh.tris[e].v;
            tri_sigma[e] = (nodal_sigma[v[0]] + nodal_sigma[v[1]] + nodal_sigma[v[2]]) / 3.0;
        }
    }

    SolveOptions opts;
    opts.plasma_sigma = [&tri_sigma](int reg, int tri_idx, double, double) -> C {
        return (reg == 0) ? tri_sigma[static_cast<size_t>(tri_idx)] : C(0.0, 0.0);
    };
    opts.coil_I_peak = icp.J_coil * icp.coil_w * icp.coil_h;
    auto sol = solve_te(mesh, space, icp.omega, mats, opts);

    // Output compact JSON with mesh geometry + P1 solution for direct _core comparison
    std::cout << "{\n";
    std::cout << "  \"subdiv\": " << subdiv << ",\n";
    std::cout << "  \"freq_hz\": " << fmt_d(icp.freq_hz) << ",\n";
    std::cout << "  \"P_in_W\": " << fmt_d(sol.P_in) << ",\n";
    std::cout << "  \"P_abs_W\": " << fmt_d(sol.P_plasma) << ",\n";
    std::cout << "  \"P_diel_W\": " << fmt_d(sol.P_diel) << ",\n";
    std::cout << "  \"W_mag_J\": " << fmt_d(sol.W_mag) << ",\n";
    std::cout << "  \"Z_coil_re_ohm\": " << fmt_d(sol.Z_coil.real()) << ",\n";
    std::cout << "  \"Z_coil_im_ohm\": " << fmt_d(sol.Z_coil.imag()) << ",\n";
    std::cout << "  \"power_balance_rel_err\": " << fmt_d(sol.power_balance_rel_err) << ",\n";
    std::cout << "  \"total_ms\": " << fmt_d(sol.total_ms) << ",\n";

    std::cout << "  \"r_grid\": [";
    for (size_t i = 0; i < mesh.r_grid.size(); ++i) {
        std::cout << fmt_d(mesh.r_grid[i]) << (i + 1 < mesh.r_grid.size() ? "," : "");
    }
    std::cout << "],\n  \"z_grid\": [";
    for (size_t i = 0; i < mesh.z_grid.size(); ++i) {
        std::cout << fmt_d(mesh.z_grid[i]) << (i + 1 < mesh.z_grid.size() ? "," : "");
    }
    std::cout << "],\n  \"A_re\": [";
    for (size_t i = 0; i < sol.A_phi.size(); ++i) {
        std::cout << fmt_d(sol.A_phi[i].real()) << (i + 1 < sol.A_phi.size() ? "," : "");
    }
    std::cout << "],\n  \"A_im\": [";
    for (size_t i = 0; i < sol.A_phi.size(); ++i) {
        std::cout << fmt_d(sol.A_phi[i].imag()) << (i + 1 < sol.A_phi.size() ? "," : "");
    }
    std::cout << "]\n}\n";
}

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc >= 4 && std::string(argv[1]) == "--single-case4") {
            const Order ord = (std::string(argv[2]) == "p2") ? Order::P2 : Order::P1;
            const int subdiv = std::atoi(argv[3]);
            run_single_case4(ord, subdiv);
            return 0;
        }
        if (argc >= 2 && std::string(argv[1]) == "--crosscheck-core") {
            const int subdiv = (argc >= 3) ? std::atoi(argv[2]) : 4;
            run_core_crosscheck(subdiv);
            return 0;
        }

        int ref_subdiv = 16;
        if (argc >= 3 && std::string(argv[1]) == "--ref-subdiv") {
            ref_subdiv = std::atoi(argv[2]);
        }

        std::cout << "{\n";
        run_case1(std::cout);
        run_case2(std::cout);
        run_case3(std::cout);
        run_case4(std::cout, ref_subdiv);
        std::cout << "}\n";
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "ERROR: " << ex.what() << "\n";
        return 1;
    }
}
