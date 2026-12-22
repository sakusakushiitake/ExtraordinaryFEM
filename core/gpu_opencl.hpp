#pragma once
// Dynamic runtime OpenCL GPU loader (zero compile-time SDK dependency).
// Automatically detects NVIDIA, AMD, and Intel GPUs via OpenCL.dll / libOpenCL.so.1
// and falls back transparently to multi-core OpenMP CPU whenever no FP64 GPU is present.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <new>
#include <string>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace ef::gpu {

struct DeviceInfo {
    std::string name;
    std::string vendor;
    std::string platform;
    uint32_t compute_units = 0;
    uint64_t vram_mb = 0;
    bool fp64 = false;
    bool discrete = false;
    int platform_index = -1;
    int device_index = -1;
};

struct BenchmarkResult {
    bool available = false;
    std::string device;
    int n = 0;
    double gpu_ms = 0.0;
    double max_abs_error = 0.0;
    std::string message;
};

namespace detail {
using cl_int = int32_t;
using cl_uint = uint32_t;
using cl_ulong = uint64_t;
using cl_bitfield = uint64_t;
using cl_platform_id = void*;
using cl_device_id = void*;
using cl_context = void*;
using cl_command_queue = void*;
using cl_mem = void*;
using cl_program = void*;
using cl_kernel = void*;

constexpr cl_int CL_SUCCESS = 0;
constexpr cl_bitfield CL_DEVICE_TYPE_GPU = (1ULL << 2);
constexpr cl_uint CL_PLATFORM_NAME = 0x0902;
constexpr cl_uint CL_DEVICE_MAX_COMPUTE_UNITS = 0x1002;
constexpr cl_uint CL_DEVICE_GLOBAL_MEM_SIZE = 0x1010;
constexpr cl_uint CL_DEVICE_NAME = 0x102B;
constexpr cl_uint CL_DEVICE_VENDOR = 0x102C;
constexpr cl_uint CL_DEVICE_DOUBLE_FP_CONFIG = 0x1032;
constexpr cl_bitfield CL_MEM_READ_WRITE = (1ULL << 0);
constexpr cl_bitfield CL_MEM_WRITE_ONLY = (1ULL << 1);
constexpr cl_bitfield CL_MEM_READ_ONLY = (1ULL << 2);
constexpr cl_bitfield CL_MEM_COPY_HOST_PTR = (1ULL << 5);

using fn_GetPlatformIDs = cl_int (*)(cl_uint, cl_platform_id*, cl_uint*);
using fn_GetPlatformInfo = cl_int (*)(cl_platform_id, cl_uint, size_t, void*, size_t*);
using fn_GetDeviceIDs = cl_int (*)(cl_platform_id, cl_bitfield, cl_uint, cl_device_id*, cl_uint*);
using fn_GetDeviceInfo = cl_int (*)(cl_device_id, cl_uint, size_t, void*, size_t*);
using fn_CreateContext = cl_context (*)(const intptr_t*, cl_uint, const cl_device_id*, void*, void*, cl_int*);
using fn_CreateCommandQueue = cl_command_queue (*)(cl_context, cl_device_id, cl_bitfield, cl_int*);
using fn_CreateBuffer = cl_mem (*)(cl_context, cl_bitfield, size_t, void*, cl_int*);
using fn_CreateProgramWithSource = cl_program (*)(cl_context, cl_uint, const char**, const size_t*, cl_int*);
using fn_BuildProgram = cl_int (*)(cl_program, cl_uint, const cl_device_id*, const char*, void*, void*);
using fn_CreateKernel = cl_kernel (*)(cl_program, const char*, cl_int*);
using fn_SetKernelArg = cl_int (*)(cl_kernel, cl_uint, size_t, const void*);
using fn_EnqueueNDRangeKernel = cl_int (*)(cl_command_queue, cl_kernel, cl_uint, const size_t*, const size_t*, const size_t*, cl_uint, const void*, void*);
using fn_EnqueueReadBuffer = cl_int (*)(cl_command_queue, cl_mem, cl_uint, size_t, size_t, void*, cl_uint, const void*, void*);
using fn_EnqueueWriteBuffer = cl_int (*)(cl_command_queue, cl_mem, cl_uint, size_t, size_t, const void*, cl_uint, const void*, void*);
using fn_Finish = cl_int (*)(cl_command_queue);
using fn_ReleaseMemObject = cl_int (*)(cl_mem);
using fn_ReleaseKernel = cl_int (*)(cl_kernel);
using fn_ReleaseProgram = cl_int (*)(cl_program);
using fn_ReleaseCommandQueue = cl_int (*)(cl_command_queue);
using fn_ReleaseContext = cl_int (*)(cl_context);

inline bool contains_ci(const std::string& hay, const char* needle) {
    std::string a = hay, b = needle;
    for (auto& c : a) if (c >= 'A' && c <= 'Z') c = char(c - 'A' + 'a');
    for (auto& c : b) if (c >= 'A' && c <= 'Z') c = char(c - 'A' + 'a');
    return a.find(b) != std::string::npos;
}

static const char* kBenchmarkSource = R"CL(
#pragma OPENCL EXTENSION cl_khr_fp64 : enable
__kernel void fma_fp64(__global const double* a, __global const double* b,
                       __global const double* c, __global double* out, const int n) {
    int i = get_global_id(0);
    if (i < n) out[i] = fma(a[i], b[i], c[i]);
}
)CL";

static const char* kIonTraceSource = R"CL(
#pragma OPENCL EXTENSION cl_khr_fp64 : enable

// Mirrors ef::kinetic::ion_trace (core/ions.cpp) and IonGas (core/kinetic.hpp)
// operation by operation, including the random-number consumption order of
// every history, so GPU tallies are statistically identical to the CPU.
inline ulong sm64_next(ulong* s) {
    ulong z = (*s += 0x9e3779b97f4a7c15UL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9UL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebUL;
    return z ^ (z >> 31);
}

// Open interval (0,1), identical to Random::uniform(): never log(0).
inline double rng_u(ulong* s) {
    return ((double)(sm64_next(s) >> 12) + 0.5) * (1.0 / 4503599627370496.0);
}

inline double rng_exp(ulong* s) {
    return -log(rng_u(s));
}

// Random::gaussian2 and, for the third component, Random::normal().
inline void rng_gauss2(ulong* s, double* g0, double* g1) {
    double r = sqrt(2.0 * rng_exp(s));
    double a = 6.28318530717958647692 * rng_u(s);
    *g0 = r * cos(a);
    *g1 = r * sin(a);
}

inline double field_at(__global const double* pot, int k, int stride, int idx, double dj, double scale) {
    __global const double* p = pot + k * stride + idx;
    return ((p[1] - p[0]) + dj * (p[2] - 2.0 * p[1] + p[0])) * scale;
}

// Profile::field(x, time): half-cell shifted derivative of the linear
// potential, linear in RF phase unless the profile is time independent.
inline double field_eval(__global const double* pot, int n_phase, int segments, int fixed,
                         double scale, double x, double ph) {
    double j = clamp(x * scale - 0.5, 0.0, (double)segments - 1.0000000001);
    int idx = (int)j;
    double dj = j - (double)idx;
    int stride = segments + 1;
    if (fixed) return field_at(pot, 0, stride, idx, dj, scale);
    int k = (int)ph;
    double f = ph - (double)k;
    k %= n_phase;
    int k1 = (k + 1 == n_phase) ? 0 : (k + 1);
    return (1.0 - f) * field_at(pot, k, stride, idx, dj, scale) + f * field_at(pot, k1, stride, idx, dj, scale);
}

__kernel void trace_ions_fp64(
    __global const double* pot,
    const int n_phase, const int segments, const int count, const int max_steps,
    const int fixed, const int phelps_ar,
    const double L, const double scale_m, const double qm, const double vs,
    const double thermal, const double A_max, const double period, const double freq,
    const double freq_nphase, const double max_dx, const double max_dt,
    const double N_ar, const double m_ar, const double th_ar, const double iso_ar, const double cx_ar,
    const double iso_rate_ar, const double fac_ar,
    const double N_n2, const double m_n2, const double th_n2, const double iso_n2, const double cx_n2,
    const double fac_n2, const ulong seed,
    __global double* out)
{
    const int i = get_global_id(0);
    if (i >= count) return;
    const double rad2deg = 180.0 / 3.14159265358979323846;
    ulong st = seed + 0xd1b54a32d192ed03UL * (ulong)(i + 1);
    double t = period * rng_u(&st);
    const double t0 = t;
    double x = 0.0;
    double vx = 0.0, vy = 0.0, vz = vs;
    if (thermal != 0.0) {
        double g0, g1;
        rng_gauss2(&st, &g0, &g1);
        vx = g0 * thermal;
        vy = g1 * thermal;
    }
    double depth = rng_exp(&st);
    double cxc = 0.0, isoc = 0.0, stat = 0.0, used = 0.0;
    double en = 0.0, ang = 0.0, flt = 0.0, phs = 0.0;
    const double Ntot = N_ar + N_n2;

    for (int step = 0; step < max_steps; ++step) {
        used = (double)(step + 1);
        double a0 = qm * field_eval(pot, n_phase, segments, fixed, scale_m, x, t * freq_nphase);
        double dt = fmin(max_dt, 2.0 * max_dx / (fabs(vz) + sqrt(vz * vz + 2.0 * (a0 + 1.0e-8 * A_max) * max_dx)));
        double rate = 0.0, rar = 0.0;
        int collision = 0;
        if (Ntot > 0.0) {
            double vmax = sqrt(vx * vx + vy * vy + vz * vz) + A_max * dt;
            // IonGas::bound(): majorant at the relative speed vmax + 7 sigma.
            rar = phelps_ar ? N_ar * (iso_rate_ar + 5.3e-19 * (vmax + 7.0 * th_ar))
                            : N_ar * ((iso_ar + cx_ar) * (vmax + 7.0 * th_ar));
            rate = rar + N_n2 * ((iso_n2 + cx_n2) * (vmax + 7.0 * th_n2));
            if (depth < rate * dt) {
                dt = depth / rate;
                collision = 1;
            } else {
                depth -= rate * dt;
            }
        }
        double mid_x = x + 0.5 * dt * (vz + 0.25 * dt * a0);
        double a = qm * field_eval(pot, n_phase, segments, fixed, scale_m, mid_x, (t + 0.5 * dt) * freq_nphase);
        double xnew = x + dt * (vz + 0.5 * dt * a);
        if (xnew >= L) {
            double dz = L - x;
            dt = 2.0 * dz / (vz + sqrt(vz * vz + 2.0 * a * dz));
            a = qm * field_eval(pot, n_phase, segments, fixed, scale_m, x + 0.5 * dt * (vz + 0.25 * dt * a), (t + 0.5 * dt) * freq_nphase);
            vz = sqrt(vz * vz + 2.0 * a * dz);
            t += dt;
            en = 0.5 * (vx * vx + vy * vy + vz * vz) / qm;
            ang = atan2(hypot(vx, vy), vz) * rad2deg;
            flt = t - t0;
            phs = 360.0 * (t * freq - floor(t * freq));
            stat = 1.0;
            break;
        }
        t += dt;
        vz += a * dt;
        x = xnew;
        if (x < 0.0) {
            stat = -1.0;
            break;
        }
        if (collision) {
            // IonGas::candidate() of the selected target.
            const int first = (rate * rng_u(&st) < rar) ? 1 : 0;
            const double bound = first ? rar : rate - rar;
            const double Ni = first ? N_ar : N_n2;
            const double mg = first ? m_ar : m_n2;
            const double thg = first ? th_ar : th_n2;
            const double fac = first ? fac_ar : fac_n2;
            double g0, g1, g2, g3;
            rng_gauss2(&st, &g0, &g1);
            rng_gauss2(&st, &g2, &g3);
            const double ux = g0 * thg, uy = g1 * thg, uz = g2 * thg;
            const double rx = vx - ux, ry = vy - uy, rz = vz - uz;
            const double g = sqrt(rx * rx + ry * ry + rz * rz);
            double elastic_rate, cx_rate;
            if (first && phelps_ar) {
                // Phelps Ar+/Ar fit: COM energy M g^2 / (4 e) in eV.
                double e = fmax(1.0e-14, mg * g * g / (4.0 * 1.602176634e-19));
                elastic_rate = iso_rate_ar;
                cx_rate = g * 52.0e-20 / (pow(e, 0.08) * (1.0 + 0.08 / e) * pow(1.0 + 0.001 * e, 0.3));
            } else {
                elastic_rate = g * (first ? iso_ar : iso_n2);
                cx_rate = g * (first ? cx_ar : cx_n2);
            }
            const double u = bound * rng_u(&st);
            if (u < Ni * cx_rate) {
                vx = ux; vy = uy; vz = uz;
                cxc += 1.0;
            } else if (u < Ni * (cx_rate + elastic_rate)) {
                // elastic(): isotropic relative velocity in the COM frame.
                double cs = 2.0 * rng_u(&st) - 1.0;
                double sn = sqrt(1.0 - cs * cs);
                double phi = 6.28318530717958647692 * rng_u(&st);
                vx += (sn * cos(phi) * g - rx) * fac;
                vy += (sn * sin(phi) * g - ry) * fac;
                vz += (cs * g - rz) * fac;
                isoc += 1.0;
            }
            depth = rng_exp(&st);
        }
    }
    out[i] = en;
    out[count + i] = ang;
    out[2 * count + i] = flt;
    out[3 * count + i] = phs;
    out[4 * count + i] = cxc;
    out[5 * count + i] = isoc;
    out[6 * count + i] = used;
    out[7 * count + i] = stat;
}
)CL";

class Runtime {
public:
    bool loaded = false;
    std::vector<DeviceInfo> devs;
    int selected = -1;
    std::mutex mu;

    fn_GetPlatformIDs pGetPlatformIDs = nullptr;
    fn_GetPlatformInfo pGetPlatformInfo = nullptr;
    fn_GetDeviceIDs pGetDeviceIDs = nullptr;
    fn_GetDeviceInfo pGetDeviceInfo = nullptr;
    fn_CreateContext pCreateContext = nullptr;
    fn_CreateCommandQueue pCreateCommandQueue = nullptr;
    fn_CreateBuffer pCreateBuffer = nullptr;
    fn_CreateProgramWithSource pCreateProgramWithSource = nullptr;
    fn_BuildProgram pBuildProgram = nullptr;
    fn_CreateKernel pCreateKernel = nullptr;
    fn_SetKernelArg pSetKernelArg = nullptr;
    fn_EnqueueNDRangeKernel pEnqueueNDRangeKernel = nullptr;
    fn_EnqueueReadBuffer pEnqueueReadBuffer = nullptr;
    fn_EnqueueWriteBuffer pEnqueueWriteBuffer = nullptr;
    fn_Finish pFinish = nullptr;
    fn_ReleaseMemObject pReleaseMemObject = nullptr;
    fn_ReleaseKernel pReleaseKernel = nullptr;
    fn_ReleaseProgram pReleaseProgram = nullptr;
    fn_ReleaseCommandQueue pReleaseCommandQueue = nullptr;
    fn_ReleaseContext pReleaseContext = nullptr;

    std::vector<cl_device_id> handles;
    cl_context ctx = nullptr;
    cl_command_queue queue = nullptr;
    cl_program prog_bench = nullptr;
    cl_kernel kern_bench = nullptr;
    cl_program prog_ions = nullptr;
    cl_kernel kern_ions = nullptr;
    // Persistent ion-trace device buffers, grown on demand and reused by
    // warm calls (guarded by mu like every other queue operation).
    cl_mem bpot = nullptr;
    size_t pot_cap = 0;
    cl_mem bout = nullptr;
    size_t out_cap = 0;
    // Host staging for the coalesced [8][count] readback; caller outputs are
    // only written after the whole transaction has succeeded.
    std::vector<double> host_stage;

    Runtime() { init(); }

    ~Runtime() {
        release_buffer(bout, out_cap);
        release_buffer(bpot, pot_cap);
        if (kern_ions && pReleaseKernel) pReleaseKernel(kern_ions);
        if (prog_ions && pReleaseProgram) pReleaseProgram(prog_ions);
        if (kern_bench && pReleaseKernel) pReleaseKernel(kern_bench);
        if (prog_bench && pReleaseProgram) pReleaseProgram(prog_bench);
        if (queue && pReleaseCommandQueue) pReleaseCommandQueue(queue);
        if (ctx && pReleaseContext) pReleaseContext(ctx);
    }

    bool ensure_context() {
        if (selected < 0 || !loaded) return false;
        if (ctx && queue) return true;
        cl_int err = 0;
        cl_device_id dev = handles[selected];
        ctx = pCreateContext(nullptr, 1, &dev, nullptr, nullptr, &err);
        if (err != CL_SUCCESS || !ctx) { ctx = nullptr; return false; }
        queue = pCreateCommandQueue(ctx, dev, 0, &err);
        if (err != CL_SUCCESS || !queue) {
            pReleaseContext(ctx); ctx = nullptr; queue = nullptr;
            return false;
        }
        return true;
    }

    cl_kernel ensure_kernel(cl_program& prog, cl_kernel& kern, const char* src, const char* name) {
        if (kern) return kern;
        if (!ensure_context()) return nullptr;
        cl_int err = 0;
        size_t len = std::strlen(src);
        prog = pCreateProgramWithSource(ctx, 1, &src, &len, &err);
        if (err != CL_SUCCESS || !prog) { prog = nullptr; return nullptr; }
        cl_device_id dev = handles[selected];
        err = pBuildProgram(prog, 1, &dev, nullptr, nullptr, nullptr);
        if (err != CL_SUCCESS) { pReleaseProgram(prog); prog = nullptr; return nullptr; }
        kern = pCreateKernel(prog, name, &err);
        if (err != CL_SUCCESS || !kern) { pReleaseProgram(prog); prog = nullptr; kern = nullptr; return nullptr; }
        return kern;
    }

    void release_buffer(cl_mem& buf, size_t& cap) {
        if (buf && pReleaseMemObject) pReleaseMemObject(buf);
        buf = nullptr;
        cap = 0;
    }

    // Reuse buf if it holds at least bytes; otherwise release it (the queue
    // must be idle, which every caller guarantees with a final clFinish)
    // and allocate a new one. On failure buf is null and false is returned.
    bool ensure_buffer(cl_mem& buf, size_t& cap, size_t bytes, cl_bitfield flags) {
        if (buf && cap >= bytes) return true;
        release_buffer(buf, cap);
        if (!ensure_context() || bytes == 0) return false;
        cl_int err = 0;
        cl_mem fresh = pCreateBuffer(ctx, flags, bytes, nullptr, &err);
        if (err != CL_SUCCESS || !fresh) {
            if (fresh) pReleaseMemObject(fresh);
            return false;
        }
        buf = fresh;
        cap = bytes;
        return true;
    }

private:
    void init() {
#ifdef _WIN32
        HMODULE lib = LoadLibraryA("OpenCL.dll");
        if (!lib) return;
        auto sym = [&](const char* s) -> void* { return reinterpret_cast<void*>(GetProcAddress(lib, s)); };
#else
        void* lib = dlopen("libOpenCL.so.1", RTLD_LAZY);
        if (!lib) lib = dlopen("libOpenCL.so", RTLD_LAZY);
        if (!lib) return;
        auto sym = [&](const char* s) -> void* { return dlsym(lib, s); };
#endif
        pGetPlatformIDs = reinterpret_cast<fn_GetPlatformIDs>(sym("clGetPlatformIDs"));
        pGetPlatformInfo = reinterpret_cast<fn_GetPlatformInfo>(sym("clGetPlatformInfo"));
        pGetDeviceIDs = reinterpret_cast<fn_GetDeviceIDs>(sym("clGetDeviceIDs"));
        pGetDeviceInfo = reinterpret_cast<fn_GetDeviceInfo>(sym("clGetDeviceInfo"));
        pCreateContext = reinterpret_cast<fn_CreateContext>(sym("clCreateContext"));
        pCreateCommandQueue = reinterpret_cast<fn_CreateCommandQueue>(sym("clCreateCommandQueue"));
        pCreateBuffer = reinterpret_cast<fn_CreateBuffer>(sym("clCreateBuffer"));
        pCreateProgramWithSource = reinterpret_cast<fn_CreateProgramWithSource>(sym("clCreateProgramWithSource"));
        pBuildProgram = reinterpret_cast<fn_BuildProgram>(sym("clBuildProgram"));
        pCreateKernel = reinterpret_cast<fn_CreateKernel>(sym("clCreateKernel"));
        pSetKernelArg = reinterpret_cast<fn_SetKernelArg>(sym("clSetKernelArg"));
        pEnqueueNDRangeKernel = reinterpret_cast<fn_EnqueueNDRangeKernel>(sym("clEnqueueNDRangeKernel"));
        pEnqueueReadBuffer = reinterpret_cast<fn_EnqueueReadBuffer>(sym("clEnqueueReadBuffer"));
        pEnqueueWriteBuffer = reinterpret_cast<fn_EnqueueWriteBuffer>(sym("clEnqueueWriteBuffer"));
        pFinish = reinterpret_cast<fn_Finish>(sym("clFinish"));
        pReleaseMemObject = reinterpret_cast<fn_ReleaseMemObject>(sym("clReleaseMemObject"));
        pReleaseKernel = reinterpret_cast<fn_ReleaseKernel>(sym("clReleaseKernel"));
        pReleaseProgram = reinterpret_cast<fn_ReleaseProgram>(sym("clReleaseProgram"));
        pReleaseCommandQueue = reinterpret_cast<fn_ReleaseCommandQueue>(sym("clReleaseCommandQueue"));
        pReleaseContext = reinterpret_cast<fn_ReleaseContext>(sym("clReleaseContext"));
        if (!pGetPlatformIDs || !pGetDeviceIDs || !pGetDeviceInfo || !pCreateContext ||
            !pCreateCommandQueue || !pCreateBuffer || !pCreateProgramWithSource ||
            !pBuildProgram || !pCreateKernel || !pSetKernelArg || !pEnqueueNDRangeKernel ||
            !pEnqueueReadBuffer || !pEnqueueWriteBuffer || !pFinish || !pReleaseMemObject) return;

        cl_uint nplat = 0;
        if (pGetPlatformIDs(0, nullptr, &nplat) != CL_SUCCESS || nplat == 0) return;
        std::vector<cl_platform_id> plats(nplat);
        if (pGetPlatformIDs(nplat, plats.data(), nullptr) != CL_SUCCESS) return;

        char buf[256];
        for (cl_uint i = 0; i < nplat; ++i) {
            std::memset(buf, 0, sizeof(buf));
            pGetPlatformInfo(plats[i], CL_PLATFORM_NAME, sizeof(buf) - 1, buf, nullptr);
            std::string pname(buf);
            cl_uint ndev = 0;
            if (pGetDeviceIDs(plats[i], CL_DEVICE_TYPE_GPU, 0, nullptr, &ndev) != CL_SUCCESS || ndev == 0) continue;
            std::vector<cl_device_id> dlist(ndev);
            if (pGetDeviceIDs(plats[i], CL_DEVICE_TYPE_GPU, ndev, dlist.data(), nullptr) != CL_SUCCESS) continue;
            for (cl_uint j = 0; j < ndev; ++j) {
                DeviceInfo info;
                info.platform = pname;
                info.platform_index = int(i);
                info.device_index = int(j);
                std::memset(buf, 0, sizeof(buf));
                pGetDeviceInfo(dlist[j], CL_DEVICE_NAME, sizeof(buf) - 1, buf, nullptr);
                info.name = buf;
                std::memset(buf, 0, sizeof(buf));
                pGetDeviceInfo(dlist[j], CL_DEVICE_VENDOR, sizeof(buf) - 1, buf, nullptr);
                info.vendor = buf;
                cl_uint cu = 0;
                pGetDeviceInfo(dlist[j], CL_DEVICE_MAX_COMPUTE_UNITS, sizeof(cu), &cu, nullptr);
                info.compute_units = cu;
                cl_ulong mem = 0;
                pGetDeviceInfo(dlist[j], CL_DEVICE_GLOBAL_MEM_SIZE, sizeof(mem), &mem, nullptr);
                info.vram_mb = mem / (1024ULL * 1024ULL);
                cl_ulong fp64 = 0;
                pGetDeviceInfo(dlist[j], CL_DEVICE_DOUBLE_FP_CONFIG, sizeof(fp64), &fp64, nullptr);
                info.fp64 = (fp64 != 0);
                info.discrete = contains_ci(info.vendor, "nvidia") ||
                                (contains_ci(info.vendor, "amd") || contains_ci(info.vendor, "advanced micro")) ||
                                contains_ci(info.name, "rtx") || contains_ci(info.name, "radeon") ||
                                contains_ci(info.name, "arc");
                devs.push_back(info);
                handles.push_back(dlist[j]);
            }
        }
        loaded = true;
        // Prefer FP64-capable GPU; rank by compute capacity with discrete preference.
        double best_score = -1.0;
        for (int i = 0; i < (int)devs.size(); ++i) {
            if (!devs[i].fp64) continue;
            double score = double(devs[i].compute_units) * (devs[i].discrete ? 2.5 : 1.0) + double(devs[i].vram_mb) * 0.002;
            if (score > best_score) { best_score = score; selected = i; }
        }
    }
};

inline Runtime& runtime() {
    static Runtime rt;
    return rt;
}

} // namespace detail

inline const std::vector<DeviceInfo>& devices() { return detail::runtime().devs; }
inline int selected_index() { return detail::runtime().selected; }
inline bool available() { return detail::runtime().selected >= 0; }

inline BenchmarkResult benchmark_fp64(int n = 65536) {
    BenchmarkResult out;
    out.n = n;
    auto& rt = detail::runtime();
    std::lock_guard<std::mutex> lock(rt.mu);
    if (rt.selected < 0 || n <= 0) {
        out.message = "No FP64-capable OpenCL GPU detected";
        return out;
    }
    out.device = rt.devs[rt.selected].name;
    auto kern = rt.ensure_kernel(rt.prog_bench, rt.kern_bench, detail::kBenchmarkSource, "fma_fp64");
    if (!kern) {
        out.message = "OpenCL FP64 kernel compilation failed on " + out.device;
        return out;
    }
    std::vector<double> a(n), b(n), c(n), res(n, 0.0);
    for (int i = 0; i < n; ++i) {
        a[i] = 1.0 + 1e-5 * double(i);
        b[i] = 0.5 - 2e-6 * double(i);
        c[i] = 0.25 + 3e-7 * double(i);
    }
    detail::cl_int err = 0;
    size_t bytes = size_t(n) * sizeof(double);
    auto ba = rt.pCreateBuffer(rt.ctx, detail::CL_MEM_READ_ONLY | detail::CL_MEM_COPY_HOST_PTR, bytes, a.data(), &err);
    auto bb = rt.pCreateBuffer(rt.ctx, detail::CL_MEM_READ_ONLY | detail::CL_MEM_COPY_HOST_PTR, bytes, b.data(), &err);
    auto bc = rt.pCreateBuffer(rt.ctx, detail::CL_MEM_READ_ONLY | detail::CL_MEM_COPY_HOST_PTR, bytes, c.data(), &err);
    auto bo = rt.pCreateBuffer(rt.ctx, detail::CL_MEM_WRITE_ONLY, bytes, nullptr, &err);
    if (!ba || !bb || !bc || !bo) {
        if (ba) rt.pReleaseMemObject(ba);
        if (bb) rt.pReleaseMemObject(bb);
        if (bc) rt.pReleaseMemObject(bc);
        if (bo) rt.pReleaseMemObject(bo);
        out.message = "OpenCL buffer allocation failed";
        return out;
    }
    rt.pSetKernelArg(kern, 0, sizeof(ba), &ba);
    rt.pSetKernelArg(kern, 1, sizeof(bb), &bb);
    rt.pSetKernelArg(kern, 2, sizeof(bc), &bc);
    rt.pSetKernelArg(kern, 3, sizeof(bo), &bo);
    rt.pSetKernelArg(kern, 4, sizeof(n), &n);
    size_t global = size_t(n);
    auto t0 = std::chrono::steady_clock::now();
    err = rt.pEnqueueNDRangeKernel(rt.queue, kern, 1, nullptr, &global, nullptr, 0, nullptr, nullptr);
    if (err == detail::CL_SUCCESS) err = rt.pFinish(rt.queue);
    auto t1 = std::chrono::steady_clock::now();
    if (err == detail::CL_SUCCESS) {
        err = rt.pEnqueueReadBuffer(rt.queue, bo, 1, 0, bytes, res.data(), 0, nullptr, nullptr);
    }
    rt.pReleaseMemObject(ba);
    rt.pReleaseMemObject(bb);
    rt.pReleaseMemObject(bc);
    rt.pReleaseMemObject(bo);
    if (err != detail::CL_SUCCESS) {
        out.message = "OpenCL kernel execution failed";
        return out;
    }
    double max_err = 0.0;
    for (int i = 0; i < n; ++i) {
        double ref = std::fma(a[i], b[i], c[i]);
        max_err = std::max(max_err, std::abs(res[i] - ref));
    }
    out.available = true;
    out.gpu_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    out.max_abs_error = max_err;
    out.message = "ok";
    return out;
}

struct IonTraceParams {
    const double* potential = nullptr;
    int n_phase = 0;
    int segments = 0;
    int count = 0;
    int max_steps = 0;
    double L = 0, scale_m = 0, qm = 0, vs = 0, thermal = 0, A_max = 0;
    double period = 0, freq = 0, max_dx = 0, max_dt = 0;
    double N_ar = 0, m_ar = 0, th_ar = 0, iso_ar = 0, cx_ar = 0;
    double N_n2 = 0, m_n2 = 0, th_n2 = 0, iso_n2 = 0, cx_n2 = 0;
    double mass_ion = 0;
    uint64_t seed = 0;
    int fixed = 0;           // time-independent sheath profile: skip phase lerp
    int phelps_ar = 0;       // Ar+ on Ar with the Phelps fit (IonGas argon)
    double iso_rate_ar = 0;  // IonGas::iso_rate of the Ar target
};

// Returns false (leaving the outputs untouched) on any OpenCL failure; the
// caller then runs the CPU path. All queue work is drained before return.
inline bool trace_ions_fp64(const IonTraceParams& p,
                            double* energy, double* angle, double* flight, double* phase,
                            double* cx_count, double* iso_count, double* used, double* status) {
    auto& rt = detail::runtime();
    std::lock_guard<std::mutex> lock(rt.mu);
    if (rt.selected < 0 || p.count <= 0 || p.n_phase <= 0 || p.segments <= 0 || !p.potential) return false;
    auto kern = rt.ensure_kernel(rt.prog_ions, rt.kern_ions, detail::kIonTraceSource, "trace_ions_fp64");
    if (!kern) return false;
    const size_t count = size_t(p.count);
    const size_t pot_bytes = size_t(p.n_phase) * size_t(p.segments + 1) * sizeof(double);
    const size_t out_bytes = 8 * count * sizeof(double);  // coalesced [8][count]
    if (!rt.ensure_buffer(rt.bpot, rt.pot_cap, pot_bytes, detail::CL_MEM_READ_ONLY)) return false;
    if (!rt.ensure_buffer(rt.bout, rt.out_cap, out_bytes, detail::CL_MEM_WRITE_ONLY)) return false;
    const double freq_nphase = p.freq * double(p.n_phase);
    const double fac_ar = p.m_ar / (p.mass_ion + p.m_ar);
    const double fac_n2 = p.m_n2 / (p.mass_ion + p.m_n2);
    bool ok = true;
    int arg = 0;
    auto set = [&](const auto& v) {
        if (ok && rt.pSetKernelArg(kern, detail::cl_uint(arg++), sizeof(v), &v) != detail::CL_SUCCESS) ok = false;
    };
    set(rt.bpot);
    set(p.n_phase); set(p.segments); set(p.count); set(p.max_steps);
    set(p.fixed); set(p.phelps_ar);
    set(p.L); set(p.scale_m); set(p.qm); set(p.vs);
    set(p.thermal); set(p.A_max); set(p.period); set(p.freq);
    set(freq_nphase); set(p.max_dx); set(p.max_dt);
    set(p.N_ar); set(p.m_ar); set(p.th_ar); set(p.iso_ar); set(p.cx_ar);
    set(p.iso_rate_ar); set(fac_ar);
    set(p.N_n2); set(p.m_n2); set(p.th_n2); set(p.iso_n2); set(p.cx_n2);
    set(fac_n2); set(p.seed);
    set(rt.bout);
    if (!ok) return false;
    // Transaction: write -> kernel -> finish -> one blocking [8][count] read
    // into rt.host_stage. Caller outputs are written only after every step
    // succeeded; on any failure the queue is drained first (no in-flight work
    // may touch host or device memory later) and the outputs stay untouched.
    const size_t total = 8 * count;
    try {
        if (rt.host_stage.size() < total) rt.host_stage.resize(total);
    } catch (const std::bad_alloc&) {
        return false;
    }
    auto fail = [&] {
        rt.pFinish(rt.queue);
        rt.release_buffer(rt.bout, rt.out_cap);
        rt.release_buffer(rt.bpot, rt.pot_cap);
        return false;
    };
    // Non-blocking write is safe: p.potential outlives the drain below.
    if (rt.pEnqueueWriteBuffer(rt.queue, rt.bpot, 0, 0, pot_bytes, p.potential, 0, nullptr, nullptr) != detail::CL_SUCCESS)
        return fail();
    const size_t local = 128;
    const size_t global = (count + local - 1) / local * local;
    if (rt.pEnqueueNDRangeKernel(rt.queue, kern, 1, nullptr, &global, &local, 0, nullptr, nullptr) != detail::CL_SUCCESS &&
        rt.pEnqueueNDRangeKernel(rt.queue, kern, 1, nullptr, &global, nullptr, 0, nullptr, nullptr) != detail::CL_SUCCESS)
        return fail();
    if (rt.pFinish(rt.queue) != detail::CL_SUCCESS) return fail();
    if (rt.pEnqueueReadBuffer(rt.queue, rt.bout, 1, 0, out_bytes, rt.host_stage.data(), 0, nullptr, nullptr) != detail::CL_SUCCESS)
        return fail();
    double* dsts[8] = {energy, angle, flight, phase, cx_count, iso_count, used, status};
    const double* src = rt.host_stage.data();
    for (int k = 0; k < 8; ++k) std::memcpy(dsts[k], src + size_t(k) * count, count * sizeof(double));
    return true;
}

} // namespace ef::gpu
