#ifndef VIBEVOICE_QWEN2_HPP
#define VIBEVOICE_QWEN2_HPP

// One Qwen2 transformer layer as a ggml graph builder.
//
// Layer formula:
//   h  = x + Attn(RMSNorm(x))
//   y  = h + FFN(RMSNorm(h))
// where Attn is GQA with RoPE on Q/K, and FFN is SwiGLU.
//
// Weights are stored in PyTorch-style layout (`[out, in]`) — when ggml loads
// them, ne[0] = in (the contiguous dim) and ne[1] = out, which is exactly
// what `ggml_mul_mat(W, X)` expects.

#include "ggml.h"
#include "ggml-backend.h"

#include <vector>

namespace vv {

struct Qwen2Hparams {
    int   hidden_size       = 0;
    int   n_heads           = 0;
    int   n_kv_heads        = 0;
    int   head_dim          = 0;
    int   intermediate_size = 0;
    float rope_theta        = 1.0e6f;
    float rms_norm_eps      = 1.0e-6f;

    // When true, use ggml_flash_attn_ext instead of materializing the
    // [seq_kv, seq_q, n_h] attention scores tensor. Required for long
    // prefills (audio prefix) on backends that support it; the eager
    // mul_mat -> soft_max -> mul_mat path stays as the fallback.
    // Caller must build mask as F16 (FA contract); the eager path uses F32.
    bool  use_flash_attn    = false;
};

struct Qwen2LayerWeights {
    struct ggml_tensor* attn_norm   = nullptr;
    struct ggml_tensor* attn_q      = nullptr;
    struct ggml_tensor* attn_q_bias = nullptr;
    struct ggml_tensor* attn_k      = nullptr;
    struct ggml_tensor* attn_k_bias = nullptr;
    struct ggml_tensor* attn_v      = nullptr;
    struct ggml_tensor* attn_v_bias = nullptr;
    struct ggml_tensor* attn_o      = nullptr;
    struct ggml_tensor* ffn_norm    = nullptr;
    struct ggml_tensor* ffn_gate    = nullptr;
    struct ggml_tensor* ffn_up      = nullptr;
    struct ggml_tensor* ffn_down    = nullptr;
};

// ResidentKV holds K/V tensors that survive across multiple per-step
// graphs on the active backend's buffer. The classic pattern (see
// llama.cpp's llama-kv-cache-unified.cpp): allocate once at engine
// load, the per-step graph references the resident tensors via views
// and writes new rows via ggml_cpy. No per-step host round-trip, no
// per-step backend allocation for the K/V data.
//
// Lifetime is tied to the ggml_context that owns the tensor metadata;
// the backend buffer owns the data. Both are freed in `free()`.
struct ResidentKV {
    struct ggml_context*    ctx     = nullptr;
    ggml_backend_buffer_t   buffer  = nullptr;
    std::vector<struct ggml_tensor*> k;   // [hd, n_kv, max_seq, 1] per layer
    std::vector<struct ggml_tensor*> v;   // same
    int                     max_seq  = 0;
    int                     past_len = 0;

    // kv_type F16 only where attention reads K/V as F16 (flash attention).
    bool init(int n_layers, int hd, int n_kv, int max_seq,
              ggml_type kv_type = GGML_TYPE_F32);
    void free();
    ~ResidentKV();
};

// The type a model's cache is kept in: F16 where flash attention (the
// layer's own test) reads K/V as F16 anyway, so the store rounds as the
// read's cast did and the output is unchanged; F32 otherwise.
ggml_type resident_kv_type();

// Build one Qwen2 layer's graph. `x` is [hidden, n_tokens, B]; `pos` is an
// int32 vector of length n_tokens with ABSOLUTE positions. The layer reads
// the resident `kv` tensors via views and uses ggml_cpy to write the new
// K/V rows into `kv.k[layer_idx]` / `kv.v[layer_idx]` at offset `kv.past_len`.
//
// The caller is responsible for:
//   1. Building forward expand on the returned `k_write` / `v_write` cpy
//      tensors so the writes actually land in the resident buffer.
//   2. Updating `kv.past_len` after the graph has executed.
//
// Mask shape is [kv.past_len + n_tokens, n_tokens, 1, B] - it covers the
// full prefix the resident tensor will hold *after* this step's writes.
struct Qwen2LayerOutputResident {
    struct ggml_tensor* y       = nullptr;
    struct ggml_tensor* k_write = nullptr;  // ggml_cpy result; expand-on-graph
    struct ggml_tensor* v_write = nullptr;
};

Qwen2LayerOutputResident qwen2_layer_forward_resident(
    struct ggml_context*     ctx,
    struct ggml_tensor*      x,
    struct ggml_tensor*      pos,
    struct ggml_tensor*      mask,
    ResidentKV&              kv,
    int                      layer_idx,
    const Qwen2LayerWeights& w,
    const Qwen2Hparams&      hp);

}  // namespace vv

#endif  // VIBEVOICE_QWEN2_HPP
