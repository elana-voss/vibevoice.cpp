#include "backend.hpp"

#include "common.hpp"

#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml.h"

#include <atomic>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

namespace vv {

namespace {

ggml_backend_t  g_backend  = nullptr;
ggml_gallocr_t  g_gallocr  = nullptr;
std::string     g_name;
std::once_flag  g_once;

// ggml's own log lines: DEBUG ones (CUDA graph warmup and reset, on every
// graph) and the CONT lines that continue them are dropped; every other level
// goes to stderr as ggml's default does. Our VV_LOG lines do not pass here.
std::atomic<int> g_last_ggml_level{GGML_LOG_LEVEL_NONE};

void ggml_log_filter(enum ggml_log_level level, const char* text, void* /*user*/) {
    if (level == GGML_LOG_LEVEL_CONT) {
        if (g_last_ggml_level.load() == GGML_LOG_LEVEL_DEBUG) return;
    } else {
        g_last_ggml_level.store(level);
        if (level == GGML_LOG_LEVEL_DEBUG) return;
    }
    std::fputs(text, stderr);
    std::fflush(stderr);
}

std::string lower(const std::string& s) {
    std::string r = s;
    for (auto& c : r) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return r;
}

// Map a user-facing backend name to a ggml device type. Returns true if
// the name was recognized (even when no matching device is registered).
bool name_to_type(const std::string& name_lower, enum ggml_backend_dev_type* out) {
    if (name_lower == "cpu")      { *out = GGML_BACKEND_DEVICE_TYPE_CPU;  return true; }
    if (name_lower == "cuda")     { *out = GGML_BACKEND_DEVICE_TYPE_GPU;  return true; }
    if (name_lower == "metal")    { *out = GGML_BACKEND_DEVICE_TYPE_GPU;  return true; }
    if (name_lower == "vulkan")   { *out = GGML_BACKEND_DEVICE_TYPE_GPU;  return true; }
    if (name_lower == "hipblas")  { *out = GGML_BACKEND_DEVICE_TYPE_GPU;  return true; }
    if (name_lower == "rocm")     { *out = GGML_BACKEND_DEVICE_TYPE_GPU;  return true; }
    if (name_lower == "gpu")      { *out = GGML_BACKEND_DEVICE_TYPE_GPU;  return true; }
    return false;
}

// Try to init a backend whose ggml_backend_dev_get_name matches the
// requested name (case-insensitive substring). Returns null if no
// matching device is loaded.
ggml_backend_t init_named(const std::string& name_lower) {
    const size_t n = ggml_backend_dev_count();
    for (size_t i = 0; i < n; ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (!dev) continue;
        const char* dev_name = ggml_backend_dev_name(dev);
        if (!dev_name) continue;
        std::string ln = lower(dev_name);
        if (ln.find(name_lower) != std::string::npos) {
            ggml_backend_t b = ggml_backend_dev_init(dev, /*params=*/nullptr);
            if (b) return b;
        }
    }
    return nullptr;
}

void init() {
    ggml_log_set(ggml_log_filter, nullptr);
    // Load any backend shared libraries (libggml-cuda.so etc.) that ggml
    // ships with. No-op for backends compiled in directly (CPU).
    ggml_backend_load_all();

    const char* env = std::getenv("VIBEVOICE_BACKEND");
    std::string want = env ? lower(env) : "";

    // 1. Honor VIBEVOICE_BACKEND verbatim if it matches a registered
    // device.
    if (!want.empty()) {
        if (want == "cpu") {
            g_backend = ggml_backend_dev_init(
                ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU), nullptr);
        } else {
            g_backend = init_named(want);
            if (!g_backend) {
                enum ggml_backend_dev_type t;
                if (name_to_type(want, &t)) {
                    ggml_backend_dev_t dev = ggml_backend_dev_by_type(t);
                    if (dev) g_backend = ggml_backend_dev_init(dev, nullptr);
                }
            }
            if (!g_backend) {
                VV_LOG_WARN("backend: VIBEVOICE_BACKEND=%s requested but no "
                            "matching device registered — falling back",
                            env);
            }
        }
    }

    // 2. Default: best-available, with GPU preferred over CPU.
    if (!g_backend) {
        g_backend = ggml_backend_init_best();
    }
    // 3. Belt-and-braces CPU fallback.
    if (!g_backend) {
        g_backend = ggml_backend_dev_init(
            ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU), nullptr);
    }

    if (!g_backend) {
        // ggml_backend_init_best already falls back to CPU if no GPU; if
        // we still don't have a backend, init_by_type(CPU) at least.
        g_backend = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    }

    if (g_backend) {
        const char* name = ggml_backend_name(g_backend);
        g_name = name ? name : "(unnamed)";
        // Hint the CPU backend to use all available threads.
        if (ggml_backend_is_cpu(g_backend)) {
            ggml_backend_cpu_set_n_threads(g_backend, 0);  // 0 = auto
        }
        // Allocator for graph intermediates. ggml_gallocr_new takes a
        // single buffer type; we use the backend's default.
        ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(g_backend);
        g_gallocr = ggml_gallocr_new(buft);
        VV_LOG_INFO("backend: %s", g_name.c_str());
    } else {
        VV_LOG_ERROR("backend: failed to initialize any backend");
        g_name = "none";
    }
}

}  // namespace

ggml_backend_t backend() {
    std::call_once(g_once, init);
    return g_backend;
}

const char* backend_name() {
    std::call_once(g_once, init);
    return g_name.c_str();
}

int encoder_segment_seconds() {
    //   * CPU:  10 s (240 k samples) — bounded by per-chunk pool memory.
    //   * CUDA:  2 s ( 48 k samples) — bounded by ggml-cuda's IM2COL kernel,
    //            which encodes the stem conv's output time as gridDim.y
    //            (capped at 65535). At 24 kHz, 2.73 s already maxes that
    //            out, so 2 s gives a small safety margin.
    const bool is_cuda = std::string(backend_name()).find("CUDA") != std::string::npos;
    return is_cuda ? 2 : 10;
}

namespace {

// fail_shared_alloc_after's state (tests only; graphs run on one thread).
int g_allocs_left = -1;  // successes before the failures; -1 = never
int g_fails_left  = 0;   // failures in a row; a later graph may fit again
int g_injected    = 0;

// Places `graph` in the shared allocator; false (logged) when it cannot.
bool shared_alloc(ggml_cgraph* graph) {
    if (!backend() || !graph || !g_gallocr) return false;
    if (g_allocs_left > 0) {
        --g_allocs_left;
    } else if (g_allocs_left == 0) {
        if (--g_fails_left <= 0) g_allocs_left = -1;
        ++g_injected;
        VV_LOG_ERROR("backend: shared allocator failure injected");
        return false;
    }
    if (!ggml_gallocr_alloc_graph(g_gallocr, graph)) {
        VV_LOG_ERROR("backend: gallocr_alloc_graph failed");
        return false;
    }
    return true;
}

}  // namespace

int fail_shared_alloc_after(int n, int count) {
    g_allocs_left = n;
    g_fails_left  = count;
    const int injected = g_injected;
    g_injected = 0;
    return injected;
}

bool compute_graph(ggml_cgraph* graph) {
    if (!shared_alloc(graph)) return false;
    return ggml_backend_graph_compute(backend(), graph) == GGML_STATUS_SUCCESS;
}

bool alloc_graph(ggml_cgraph* graph) { return shared_alloc(graph); }

bool compute_graph_allocated(ggml_cgraph* graph) {
    ggml_backend_t b = backend();
    if (!b || !graph) return false;
    return ggml_backend_graph_compute(b, graph) == GGML_STATUS_SUCCESS;
}

ggml_backend_buffer_t allocate_ctx_tensors(ggml_context* ctx) {
    ggml_backend_t b = backend();
    if (!b || !ctx) return nullptr;
    return ggml_backend_alloc_ctx_tensors(ctx, b);
}

bool backend_supports_flash_attn() {
    static std::once_flag detect_once;
    static bool supported = false;
    std::call_once(detect_once, [] {
        const char* env = std::getenv("VIBEVOICE_FLASH_ATTN");
        if (env && (std::string(env) == "0" || lower(env) == "false" || lower(env) == "off")) {
            VV_LOG_INFO("backend: flash-attn disabled via VIBEVOICE_FLASH_ATTN=%s", env);
            supported = false;
            return;
        }

        ggml_backend_t b = backend();
        if (!b) {
            supported = false;
            return;
        }

        // Build a tiny dummy FA op (no allocation) and ask the backend
        // whether it can run it. Shapes are arbitrary - we only need
        // the op kind + dtypes to match what we'd build for real.
        struct ggml_init_params ip {};
        ip.mem_size  = ggml_tensor_overhead() * 16;
        ip.no_alloc  = true;
        ggml_context* ctx = ggml_init(ip);
        const int hd = 128, n_h = 8, n_kv = 2, seq = 16;
        ggml_tensor* q    = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, hd, seq, n_h,  1);
        ggml_tensor* k    = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, hd, seq, n_kv, 1);
        ggml_tensor* v    = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, hd, seq, n_kv, 1);
        ggml_tensor* mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, seq, seq);
        ggml_tensor* op   = ggml_flash_attn_ext(ctx, q, k, v, mask,
                                                1.0f / 11.31f, 0.0f, 0.0f);
        supported = op && ggml_backend_supports_op(b, op);
        ggml_free(ctx);

        VV_LOG_INFO("backend: flash-attn %s on %s",
                    supported ? "available" : "unavailable",
                    g_name.c_str());
    });
    return supported;
}

bool read_tensor_row(const ggml_tensor* t, int64_t row, int64_t n, float* dst) {
    if (!t || row < 0 || n <= 0 || (row + 1) * n > ggml_nelements(t)) return false;
    const size_t first = static_cast<size_t>(row) * static_cast<size_t>(n);
    if (t->type == GGML_TYPE_F32) {
        ggml_backend_tensor_get(t, dst, sizeof(float) * first, sizeof(float) * n);
        return true;
    }
    if (t->type != GGML_TYPE_F16) return false;
    std::vector<ggml_fp16_t> staged(static_cast<size_t>(n));
    ggml_backend_tensor_get(t, staged.data(), sizeof(ggml_fp16_t) * first,
                            sizeof(ggml_fp16_t) * n);
    for (int64_t i = 0; i < n; ++i) dst[i] = ggml_fp16_to_fp32(staged[i]);
    return true;
}

}  // namespace vv
