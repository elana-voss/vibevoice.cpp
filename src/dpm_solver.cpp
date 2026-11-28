#include "dpm_solver.hpp"
#include "backend.hpp"
#include "common.hpp"

#include "ggml-cpu.h"
#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <utility>

namespace vv {

namespace {

float alpha_bar_cosine(float t) {
    const float pi = 3.14159265358979323846f;
    const float v  = std::cos((t + 0.008f) / 1.008f * pi * 0.5f);
    return v * v;
}

}  // namespace

void dpm_solver_init(const DPMSolverConfig& cfg, DPMSolverState* state) {
    const int N = cfg.num_train_timesteps;

    std::vector<float> betas(N);
    for (int i = 0; i < N; ++i) {
        const float t1 = static_cast<float>(i)     / N;
        const float t2 = static_cast<float>(i + 1) / N;
        const float a1 = alpha_bar_cosine(t1);
        const float a2 = alpha_bar_cosine(t2);
        betas[i] = std::min(1.0f - a2 / a1, 0.999f);
    }

    state->alpha_t.resize(N);
    state->sigma_t.resize(N);
    state->lambda_t.resize(N);
    double ac = 1.0;
    for (int i = 0; i < N; ++i) {
        ac *= (1.0 - betas[i]);
        state->alpha_t[i]  = static_cast<float>(std::sqrt(ac));
        state->sigma_t[i]  = static_cast<float>(std::sqrt(1.0 - ac));
        state->lambda_t[i] = std::log(state->alpha_t[i]) - std::log(state->sigma_t[i]);
    }

    // Uniform timestep selection: linspace(N-1, 0, M+1).round(), final entry = -1
    // (we model the final entry as -1 = sigma=0; see step logic). In double,
    // halves to even as numpy's round (audio.cpp's linspace_timesteps).
    const int M = cfg.num_inference_steps;
    state->timesteps.assign(M + 1, 0);
    for (int i = 0; i <= M; ++i) {
        const double t = static_cast<double>(N - 1) * (M - i) / M;  // N-1..0
        state->timesteps[i] = static_cast<int>(std::nearbyint(t));
    }
    // Make the last step explicitly the "alpha=1, sigma=0" terminal state.
    state->timesteps.back() = -1;
}

namespace {

// Build a per-step graph: y = head(noisy, cond, t)   with all weights captured
// from the loader's ctx.
struct StepResult {
    std::vector<float> v;
};

bool run_head_step(const DiffusionHeadWeights& w,
                   const DiffusionHeadConfig&  cfg,
                   const std::vector<float>&   noisy,
                   const std::vector<float>&   cond,
                   int latent, int frames, int batch, int hidden,
                   float t_value,
                   StepResult*                 result) {
    struct ggml_init_params p {};
    p.mem_size = ggml_tensor_overhead() * 1024 + ggml_graph_overhead();
    p.no_alloc = true;
    struct ggml_context* ctx = ggml_init(p);

    struct ggml_tensor* x  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, latent, frames, batch);
    struct ggml_tensor* cd = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, hidden, frames, batch);
    struct ggml_tensor* ts = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, cfg.freq_size, batch);
    struct ggml_tensor* y  = diffusion_head_forward(ctx, x, cd, ts, w, cfg);
    struct ggml_cgraph* gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, y);

    ggml_backend_buffer_t in_buf = vv::allocate_ctx_tensors(ctx);
    if (!in_buf) { ggml_free(ctx); return false; }
    ggml_backend_tensor_set(x,  noisy.data(), 0, sizeof(float) * noisy.size());
    ggml_backend_tensor_set(cd, cond.data(),  0, sizeof(float) * cond.size());
    std::vector<float> ts_v(static_cast<size_t>(cfg.freq_size) * batch);
    for (int b = 0; b < batch; ++b) {
        timestep_sinusoidal(t_value, cfg.freq_size,
                            ts_v.data() + b * cfg.freq_size);
    }
    ggml_backend_tensor_set(ts, ts_v.data(), 0, sizeof(float) * ts_v.size());

    if (!vv::compute_graph(gf)) {
        ggml_backend_buffer_free(in_buf);
        ggml_free(ctx);
        return false;
    }
    const size_t n = static_cast<size_t>(latent) * frames * batch;
    result->v.assign(n, 0.0f);
    ggml_backend_tensor_get(y, result->v.data(), 0, sizeof(float) * n);
    ggml_backend_buffer_free(in_buf);
    ggml_free(ctx);
    return true;
}

// Persistent tensors (own backend buffer, outside the
// shared gallocr) for the step inputs, t_emb and the conditioning part.
struct PreState {
    ggml_context*          ctx = nullptr;
    ggml_backend_buffer_t  buf = nullptr;
    const DiffusionHeadWeights* w = nullptr;
    int F = 0;
    std::vector<int> ts;
    ggml_tensor* x = nullptr;     // [latent, F]
    ggml_tensor* cond = nullptr;  // [hidden, F]
    ggml_tensor* temb = nullptr;  // [hidden, M]
    HeadPre pre;
};

// Process-wide lasting state, keyed on the head weights (&w), F and the
// timesteps; dpm_solver_release frees it when its model is unloaded. Not
// guarded by a lock: every caller in this repo runs one synthesis at a time
// (vibevoice_capi.cpp holds g.mu for each call; the CLI is one thread). A C++
// caller that synthesises on two threads at once must serialise the calls.
PreState g_pre;

// The M step graphs built once in one lasting context,
// each with its own first node, so ggml-cuda can capture and reuse them.
struct GraphState {
    ggml_context*             ctx = nullptr;
    ggml_backend_buffer_t     buf = nullptr;
    std::vector<ggml_cgraph*> gf;
    std::vector<ggml_tensor*> y;
};

GraphState g_graph;

void graph_free() {
    if (g_graph.buf) ggml_backend_buffer_free(g_graph.buf);
    if (g_graph.ctx) ggml_free(g_graph.ctx);
    g_graph = GraphState{};
}

void pre_free() {
    graph_free();
    if (g_pre.buf) ggml_backend_buffer_free(g_pre.buf);
    if (g_pre.ctx) ggml_free(g_pre.ctx);
    g_pre = PreState{};
}

bool graph_ensure(const DiffusionHeadWeights& w, const DiffusionHeadConfig& cfg, int M) {
    if (g_graph.ctx) return true;
    ggml_init_params p{};
    p.mem_size = static_cast<size_t>(M) * (ggml_tensor_overhead() * 256 + ggml_graph_overhead());
    p.no_alloc = true;
    g_graph.ctx = ggml_init(p);
    if (!g_graph.ctx) { g_graph = GraphState{}; return false; }
    for (int i = 0; i < M; ++i) {
        ggml_tensor* y = diffusion_head_forward_pre(g_graph.ctx, g_pre.x, g_pre.pre, i, w, cfg);
        ggml_cgraph* gf = ggml_new_graph(g_graph.ctx);
        ggml_build_forward_expand(gf, y);
        g_graph.gf.push_back(gf);
        g_graph.y.push_back(y);
    }
    g_graph.buf = vv::allocate_ctx_tensors(g_graph.ctx);
    if (!g_graph.buf) { graph_free(); return false; }
    return true;
}

bool pre_ensure(const DiffusionHeadWeights& w, const DiffusionHeadConfig& cfg,
                int latent, int F, const DPMSolverState& state, int M) {
    std::vector<int> ts(state.timesteps.begin(), state.timesteps.begin() + M);
    if (g_pre.ctx && g_pre.w == &w && g_pre.F == F && g_pre.ts == ts) return true;
    pre_free();

    const int h = cfg.hidden;
    const size_t L = w.layers.size();
    ggml_init_params p{};
    p.mem_size = ggml_tensor_overhead() * (3 * (L + 1) + 8);
    p.no_alloc = true;
    g_pre.ctx  = ggml_init(p);
    if (!g_pre.ctx) return false;
    g_pre.x    = ggml_new_tensor_2d(g_pre.ctx, GGML_TYPE_F32, latent, F);
    g_pre.cond = ggml_new_tensor_2d(g_pre.ctx, GGML_TYPE_F32, h, F);
    g_pre.temb = ggml_new_tensor_2d(g_pre.ctx, GGML_TYPE_F32, h, M);
    for (size_t l = 0; l <= L; ++l) {
        g_pre.pre.shift.push_back(ggml_new_tensor_3d(g_pre.ctx, GGML_TYPE_F32, h, F, M));
        g_pre.pre.nscale.push_back(ggml_new_tensor_3d(g_pre.ctx, GGML_TYPE_F32, h, F, M));
        g_pre.pre.gate.push_back(l < L ? ggml_new_tensor_3d(g_pre.ctx, GGML_TYPE_F32, h, F, M)
                                       : nullptr);
    }
    g_pre.buf = vv::allocate_ctx_tensors(g_pre.ctx);
    if (!g_pre.buf) { pre_free(); return false; }

    // t_emb once per step value per run
    ggml_init_params tp{};
    tp.mem_size = ggml_tensor_overhead() * 16 + ggml_graph_overhead();
    tp.no_alloc = true;
    ggml_context* tctx = ggml_init(tp);
    if (!tctx) { pre_free(); return false; }
    ggml_tensor* tsin = ggml_new_tensor_2d(tctx, GGML_TYPE_F32, cfg.freq_size, M);
    ggml_backend_buffer_t tbuf = vv::allocate_ctx_tensors(tctx);
    if (!tbuf) { ggml_free(tctx); pre_free(); return false; }
    std::vector<float> tv(static_cast<size_t>(cfg.freq_size) * M);
    for (int i = 0; i < M; ++i) {
        timestep_sinusoidal(static_cast<float>(ts[i]), cfg.freq_size,
                            tv.data() + static_cast<size_t>(i) * cfg.freq_size);
    }
    ggml_backend_tensor_set(tsin, tv.data(), 0, sizeof(float) * tv.size());
    ggml_cgraph* gf = ggml_new_graph(tctx);
    ggml_build_forward_expand(gf, ggml_cpy(tctx, head_temb(tctx, tsin, w), g_pre.temb));
    const bool ok = vv::compute_graph(gf);
    ggml_backend_buffer_free(tbuf);
    ggml_free(tctx);
    if (!ok) { pre_free(); return false; }
    g_pre.w  = &w;
    g_pre.F  = F;
    g_pre.ts = ts;
    return true;
}

// The conditioning part of one frame for all steps.
bool pre_frame(const DiffusionHeadWeights& w, const DiffusionHeadConfig& cfg,
               const std::vector<float>& cond) {
    ggml_backend_tensor_set(g_pre.cond, cond.data(), 0, sizeof(float) * cond.size());
    ggml_init_params p{};
    p.mem_size = ggml_tensor_overhead() * 256 + ggml_graph_overhead();
    p.no_alloc = true;
    ggml_context* ctx = ggml_init(p);
    if (!ctx) return false;
    ggml_cgraph* gf = ggml_new_graph(ctx);
    head_pre_build(ctx, gf, g_pre.cond, g_pre.temb, w, cfg, g_pre.pre);
    const bool ok = vv::compute_graph(gf);
    ggml_free(ctx);
    return ok;
}

// Step `step` through its lasting graph.
bool pre_step_graph(const std::vector<float>& noisy, int step, StepResult* result) {
    ggml_backend_tensor_set(g_pre.x, noisy.data(), 0, sizeof(float) * noisy.size());
    if (!vv::compute_graph_allocated(g_graph.gf[step])) return false;
    result->v.assign(noisy.size(), 0.0f);
    ggml_backend_tensor_get(g_graph.y[step], result->v.data(), 0, sizeof(float) * noisy.size());
    return true;
}

}  // namespace

void dpm_solver_release(const DiffusionHeadWeights* w) {
    if (!w || g_pre.w == w || !g_pre.w) pre_free();
}

int dpm_solver_sample(std::vector<float>&         x,
                      int                         latent,
                      int                         frames,
                      int                         batch,
                      const std::vector<float>&   cond,
                      int                         hidden,
                      const DiffusionHeadWeights& w,
                      const DiffusionHeadConfig&  head_cfg,
                      const DPMSolverConfig&      solver_cfg,
                      const DPMSolverState&       state,
                      const std::vector<float>&   cond_neg,
                      float                       cfg_scale) {
    const int M       = solver_cfg.num_inference_steps;
    const size_t n_el = static_cast<size_t>(latent) * frames * batch;

    if (x.size() != n_el || cond.size() != static_cast<size_t>(hidden) * frames * batch) {
        VV_LOG_ERROR("dpm_solver_sample: bad shapes");
        return 1;
    }
    if (static_cast<int>(state.timesteps.size()) != M + 1) {
        VV_LOG_ERROR("dpm_solver_sample: state.timesteps mismatched length");
        return 2;
    }
    const bool use_cfg = !cond_neg.empty() && cfg_scale > 1.0f &&
                         cond_neg.size() == cond.size();

    std::vector<float> prev_x0(n_el, 0.0f);

    // One frame (batch 1): the conditioning part is computed once for all
    // steps and each step runs a lasting graph, CFG's two halves side by side.
    const bool head_pre = (batch == 1);
    if (head_pre) {
        const int F_pre = use_cfg ? frames * 2 : frames;
        std::vector<float> c_pre(cond);
        if (use_cfg) c_pre.insert(c_pre.end(), cond_neg.begin(), cond_neg.end());
        if (!pre_ensure(w, head_cfg, latent, F_pre, state, M)) return 3;
        if (!pre_frame(w, head_cfg, c_pre)) return 3;
        if (!graph_ensure(w, head_cfg, M)) return 3;
    }

    for (int i = 0; i < M; ++i) {
        const int t = state.timesteps[i];
        const int s = state.timesteps[i + 1];

        const float a_t = state.alpha_t[t];
        const float sg_t = state.sigma_t[t];
        const float l_t  = state.lambda_t[t];
        const float l_prev = (i > 0) ? state.lambda_t[state.timesteps[i - 1]] : 0.0f;

        float a_s, sg_s, l_s;
        if (s == -1) { a_s = 1.0f; sg_s = 0.0f; l_s = std::numeric_limits<float>::infinity(); }
        else         { a_s = state.alpha_t[s]; sg_s = state.sigma_t[s]; l_s = state.lambda_t[s]; }

        StepResult r;
        if (head_pre) {
            std::vector<float> x2(x);
            if (use_cfg) x2.insert(x2.end(), x.begin(), x.end());
            StepResult r2;
            if (!pre_step_graph(x2, i, &r2)) return 3;
            if (use_cfg) {
                // v_cfg = v_neg + cfg_scale * (v_pos - v_neg)
                r.v.resize(n_el);
                for (size_t k = 0; k < n_el; ++k) {
                    r.v[k] = r2.v[n_el + k] + cfg_scale * (r2.v[k] - r2.v[n_el + k]);
                }
            } else {
                r.v = std::move(r2.v);
            }
        } else {
            // v-prediction (positive)
            if (!run_head_step(w, head_cfg, x, cond, latent, frames, batch, hidden,
                               static_cast<float>(t), &r)) return 3;

            // CFG: also run with negative cond, then mix:
            //   v_cfg = v_neg + cfg_scale * (v_pos - v_neg)
            if (use_cfg) {
                StepResult r_neg;
                if (!run_head_step(w, head_cfg, x, cond_neg, latent, frames, batch, hidden,
                                   static_cast<float>(t), &r_neg)) return 3;
                for (size_t k = 0; k < r.v.size(); ++k) {
                    r.v[k] = r_neg.v[k] + cfg_scale * (r.v[k] - r_neg.v[k]);
                }
            }
        }

        // x0 = a_t * x - sigma_t * v
        std::vector<float> x0(n_el);
        for (size_t k = 0; k < n_el; ++k) x0[k] = a_t * x[k] - sg_t * r.v[k];

        const bool is_first = (i == 0);
        const bool is_last  = (i == M - 1);
        const int  order    = (is_first || (solver_cfg.lower_order_final && is_last))
                              ? 1 : solver_cfg.solver_order;

        if (s == -1) {
            // sigma_s = 0 → terminal step is just x_0
            std::copy(x0.begin(), x0.end(), x.begin());
        } else if (order == 1) {
            const float h = l_s - l_t;
            const float A = sg_s / sg_t;
            const float B = a_s * (std::exp(-h) - 1.0f);
            for (size_t k = 0; k < n_el; ++k) x[k] = A * x[k] - B * x0[k];
        } else {
            const float h     = l_s - l_t;
            const float h_0   = l_t - l_prev;
            const float r0    = h_0 / h;
            const float A     = sg_s / sg_t;
            const float B     = a_s * (std::exp(-h) - 1.0f);
            const float Bd1   = 0.5f * B;
            for (size_t k = 0; k < n_el; ++k) {
                const float D0 = x0[k];
                const float D1 = (1.0f / r0) * (x0[k] - prev_x0[k]);
                x[k] = A * x[k] - B * D0 - Bd1 * D1;
            }
        }
        std::copy(x0.begin(), x0.end(), prev_x0.begin());
    }
    return 0;
}

}  // namespace vv
