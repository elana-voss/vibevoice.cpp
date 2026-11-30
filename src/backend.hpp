#ifndef VIBEVOICE_BACKEND_HPP
#define VIBEVOICE_BACKEND_HPP

// Process-wide ggml backend selection + per-graph compute helper.
//
// vibevoice.cpp originally used ggml_graph_compute_with_ctx, the CPU-only
// short-cut. This module replaces that with the backend API so the same
// graphs can run on CUDA / Metal / Vulkan / hipBLAS when those are built
// in (via VIBEVOICE_HAVE_CUDA / _METAL / _VULKAN / _HIPBLAS at compile
// time and dlopen-loaded at runtime via ggml_backend_load_all).
//
// Selection order at runtime:
//   1. The backend named by VIBEVOICE_BACKEND env var (case-insensitive),
//      one of: cuda, metal, vulkan, hipblas, cpu.
//   2. The first GPU-class backend ggml_backend_dev_count reports.
//   3. CPU.
//
// Single global lazy-init: the first call to backend() picks one and
// keeps it for the process lifetime. Pass VIBEVOICE_BACKEND=cpu to
// force CPU even when GPU backends are available.
//
// Also: the shared-buffer allocation helpers and read_tensor_row, the one
// reader of an F32 or F16 tensor row on the host.

#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml.h"

#include <string>

namespace vv {

// Returns the singleton backend. Initializes on first call. Never null —
// CPU is the always-available fallback. Lifetime is the process; freed
// at exit.
ggml_backend_t backend();

// Human-readable name of the active backend (e.g. "CUDA", "CPU").
const char* backend_name();

// Longest audio, in seconds at 24 kHz, an encoder graph takes in one piece
// on the active backend (2 on CUDA, 10 elsewhere); longer audio is chunked.
int encoder_segment_seconds();

// Compute a graph on the active backend. Allocates intermediate tensors
// on the backend's buffer using a lazily-created `ggml_gallocr_t`, then
// dispatches the compute. Returns true on success.
//
// All graph leaf tensors (inputs + weights) must already live on a
// buffer compatible with the backend (typically allocated via
// allocate_ctx_tensors). For now, weights are CPU-resident and the
// compute ctx is allocated on the active backend; ops that need GPU
// data perform implicit transfers, which is fine for v1 correctness.
bool compute_graph(ggml_cgraph* graph);

// Places every tensor of `graph` without data (its leaf inputs, marked with
// ggml_set_input, and its intermediates) in the shared allocator's buffer,
// with no buffer of its own per call. Set the inputs after this, then
// compute_graph_allocated. The tensors stay valid until the next graph
// is placed or computed through the shared allocator.
bool alloc_graph(ggml_cgraph* graph);

// Computes a graph whose tensors are already allocated (no shared gallocr),
// so ggml-cuda can reuse its recorded CUDA graph across calls.
bool compute_graph_allocated(ggml_cgraph* graph);

// Tests only: the shared allocator (compute_graph, alloc_graph) fails after
// n more successes, `count` calls in a row, then succeeds again; n < 0 never
// (the default). Returns how many failures it injected since the previous call.
int fail_shared_alloc_after(int n, int count = 1);

// Allocate all tensors in `ctx` on a buffer compatible with the active
// backend. Use after building a no_alloc ggml_context: allocate, then
// memcpy data into each tensor via ggml_backend_tensor_set.
//
// Returns the allocated buffer, or null on failure. The buffer is owned
// by the caller and must outlive any tensor reads/writes; freed with
// ggml_backend_buffer_free.
ggml_backend_buffer_t allocate_ctx_tensors(ggml_context* ctx);

// Reads row `row` of `n` elements of an F32 or F16 tensor (row-major in
// steps of `n`; a scalar is row 0 of 1) into `dst` as floats. False, with
// `dst` untouched, for another type or a row past the tensor's end.
bool read_tensor_row(const ggml_tensor* t, int64_t row, int64_t n, float* dst);

// Returns true if the active backend can execute ggml_flash_attn_ext
// natively (i.e. without per-op CPU fallback that would force HtoD/DtoH
// copies inside the prefill loop). Result is cached on first call.
//
// Set VIBEVOICE_FLASH_ATTN=0 to force-disable flash attention even when
// the backend supports it (useful for A/B'ing or when an upstream
// regression breaks our shapes).
bool backend_supports_flash_attn();

}  // namespace vv

#endif  // VIBEVOICE_BACKEND_HPP
