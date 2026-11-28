// The DPM-Solver's timesteps as numpy's linspace(999, 0, M + 1).round() makes
// them (audio.cpp's scheduler.cpp, linspace_timesteps): computed in double,
// halves rounded to even. At 6 steps 832.5 and 166.5 fall to 832 and 166.
// No model needed.

#include "dpm_solver.hpp"

#include <cstdio>
#include <vector>

static int fails = 0;
static void expect(int steps, const std::vector<int>& want) {
    vv::DPMSolverConfig cfg;
    cfg.num_inference_steps = steps;
    vv::DPMSolverState st;
    vv::dpm_solver_init(cfg, &st);
    if (st.timesteps != want) {
        std::fprintf(stderr, "FAIL %d steps:", steps);
        for (int t : st.timesteps) std::fprintf(stderr, " %d", t);
        std::fprintf(stderr, "\n");
        ++fails;
    }
}

int main() {
    expect(5, {999, 799, 599, 400, 200, -1});
    expect(6, {999, 832, 666, 500, 333, 166, -1});
    if (fails) return 1;
    std::printf("timesteps ok\n");
    return 0;
}
