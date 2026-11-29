#ifndef VIBEVOICE_DPM_SOLVER_HPP
#define VIBEVOICE_DPM_SOLVER_HPP

// DPM-Solver++ multistep sampler with cosine beta schedule and v-prediction.
// Mirrors vibevoice/schedule/dpm_solver.py (which itself follows diffusers'
// DPMSolverMultistepScheduler with algorithm_type="dpmsolver++",
// solver_order=2, lower_order_final=True).
//
// Batch 1 only. The head's conditioning part is computed once per frame
// for all steps, and the step graphs are built once and reused while the
// frame width and timesteps stay the same; they live in a DPMSolverGraphs
// the model owns, freed with it. The order-1 / order-2 update rule runs on
// the CPU between graph executions.

#include "diffusion_head.hpp"

#include <memory>
#include <vector>

namespace vv {

struct DPMSolverConfig {
    int   num_train_timesteps = 1000;
    int   num_inference_steps = 20;
    int   solver_order        = 2;
    bool  lower_order_final   = true;
};

struct DPMSolverState {
    std::vector<float> alpha_t;     // [num_train_timesteps]
    std::vector<float> sigma_t;
    std::vector<float> lambda_t;
    std::vector<int>   timesteps;   // length num_inference_steps + 1; last = -1 (sigma=0)
};

// The head's lasting tensors and step graphs for one model's head weights
// (the model owns it, so they need no key of their own). One synthesis at a
// time per object: a caller that synthesises with one model on two threads
// at once must serialise the calls.
class DPMSolverGraphs {
public:
    struct Impl;
    DPMSolverGraphs();
    ~DPMSolverGraphs();
    DPMSolverGraphs(const DPMSolverGraphs&) = delete;
    DPMSolverGraphs& operator=(const DPMSolverGraphs&) = delete;
    Impl& impl() { return *impl_; }

private:
    std::unique_ptr<Impl> impl_;
};

// Initialize state with cosine schedule.
void dpm_solver_init(const DPMSolverConfig& cfg, DPMSolverState* state);

// Run the sampler. On entry, `x` holds x_T (initial Gaussian noise);
// on return, `x` holds x_0 (denoised latent).
//
//   x:        [frames * latent], updated in place
//   cond:     [frames * hidden], positive condition
//   batch:    must be 1 (else returns 1)
//   graphs:   the lasting state built on `w`; always pass the same `w` with it
//   cond_neg: optional negative condition with the same shape (CFG). Pass
//             empty to disable CFG (cfg_scale ignored).
//   cfg_scale: > 1.0 sharpens text conditioning. 1.3 is a sane default.
//
// Returns 0 on success, non-zero on failure.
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
                      DPMSolverGraphs&            graphs,
                      const std::vector<float>&   cond_neg = {},
                      float                       cfg_scale = 1.0f);

}  // namespace vv

#endif  // VIBEVOICE_DPM_SOLVER_HPP
