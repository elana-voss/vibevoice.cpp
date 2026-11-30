#include "conv1d.hpp"
#include "common.hpp"

#include <algorithm>
#include <cstring>

namespace vv {

namespace {

// ggml_conv_transpose_1d(k, x, s) for K == 2*s and one batch as one
// matrix product plus an overlap-add. k: [K, C_out, C_in], x: [T, C_in];
// returns [(T+1)*s, C_out, 1], the same as ggml_conv_transpose_1d.
// Output sample i*s + j = Y[j, co, i] + Y[s + j, co, i - 1].
struct ggml_tensor* conv_transpose_1d_gemm(struct ggml_context* ctx,
                                           struct ggml_tensor*  k,
                                           struct ggml_tensor*  x,
                                           int                  s) {
    const int64_t K = k->ne[0], Co = k->ne[1], Ci = k->ne[2], T = x->ne[0];
    struct ggml_tensor* w = ggml_cont(ctx, ggml_permute(ctx, k, 1, 2, 0, 3));  // [Ci, K, Co]
    w = ggml_reshape_2d(ctx, w, Ci, K * Co);
    struct ggml_tensor* xt = ggml_cont(ctx, ggml_transpose(ctx, x));            // [Ci, T]
    struct ggml_tensor* y  = ggml_mul_mat(ctx, w, xt);                          // [K*Co, T]
    const size_t f = ggml_element_size(y);
    struct ggml_tensor* a = ggml_view_3d(ctx, y, s, Co, T, K * f, K * Co * f, 0);
    struct ggml_tensor* b = ggml_view_3d(ctx, y, s, Co, T, K * f, K * Co * f, s * f);
    // Time goes into dim 0 before the pad: CUDA's pad puts dims 1-3 on grid
    // axes limited to 65535, which a whole decode's T exceeds.
    a = ggml_reshape_2d(ctx, ggml_cont(ctx, ggml_permute(ctx, a, 0, 2, 1, 3)), s * T, Co);
    b = ggml_reshape_2d(ctx, ggml_cont(ctx, ggml_permute(ctx, b, 0, 2, 1, 3)), s * T, Co);
    a = ggml_pad_ext(ctx, a, 0, s, 0, 0, 0, 0, 0, 0);                          // [s*(T+1), Co]
    b = ggml_pad_ext(ctx, b, s, 0, 0, 0, 0, 0, 0, 0);
    return ggml_reshape_3d(ctx, ggml_add(ctx, a, b), s * (T + 1), Co, 1);       // [(T+1)*s, Co, 1]
}

struct ggml_tensor* conv_transpose_1d_any(struct ggml_context* ctx,
                                          struct ggml_tensor*  k,
                                          struct ggml_tensor*  x,
                                          int                  s) {
    if (k->ne[0] == 2 * s && x->ne[2] == 1) return conv_transpose_1d_gemm(ctx, k, x, s);
    return ggml_conv_transpose_1d(ctx, k, x, s, /*p0=*/0, /*d0=*/1);
}

inline struct ggml_tensor* maybe_add_bias_t(struct ggml_context* ctx,
                                            struct ggml_tensor*  y,
                                            struct ggml_tensor*  bias) {
    if (!bias) return y;
    // y shape is [T_out, C_out, B]. bias shape is [C_out]. Broadcast on dim 0
    // and dim 2 — ggml_add handles this when the bias is reshaped to [1, C_out, 1].
    struct ggml_tensor* b = ggml_reshape_3d(ctx, bias, 1, bias->ne[0], 1);
    return ggml_add(ctx, y, b);
}

// Depthwise conv (stride 1, one batch) as K shifted multiply-adds in F32,
// no im2col: y[t, c] = sum_j xp[t + j*dilation, c] * w[j, c].
// xp: [T, C, 1]; kernel: [K, 1, C]; returns [T - (K-1)*dilation, C, 1].
struct ggml_tensor* depthwise_conv_shifted(struct ggml_context* ctx,
                                           struct ggml_tensor*  xp,
                                           struct ggml_tensor*  kernel,
                                           int                  dilation) {
    const int K    = static_cast<int>(kernel->ne[0]);
    const int C_in = static_cast<int>(xp->ne[1]);
    // The views below step xp by nb[0] and nb[1], so xp must be contiguous
    // (it is after concat or pad; x itself may be a view).
    if (!ggml_is_contiguous(xp)) xp = ggml_cont(ctx, xp);
    struct ggml_tensor* kf = (kernel->type == GGML_TYPE_F32)
                               ? kernel : ggml_cast(ctx, kernel, GGML_TYPE_F32);
    struct ggml_tensor* kt = ggml_reshape_2d(ctx, kf, K, C_in);  // [K, C], kf contiguous
    const int64_t T_out = xp->ne[0] - static_cast<int64_t>(K - 1) * dilation;
    struct ggml_tensor* y = nullptr;
    for (int j = 0; j < K; ++j) {
        struct ggml_tensor* wj = ggml_view_2d(ctx, kt, 1, C_in, kt->nb[1],
                                              j * kt->nb[0]);
        struct ggml_tensor* xj = ggml_view_2d(ctx, xp, T_out, C_in, xp->nb[1],
                                              static_cast<size_t>(j) * dilation * xp->nb[0]);
        struct ggml_tensor* term = ggml_mul(ctx, xj, wj);
        y = y ? ggml_add(ctx, y, term) : term;
    }
    return ggml_reshape_3d(ctx, y, T_out, C_in, 1);
}

}  // namespace

struct ggml_tensor* sconv1d_causal(struct ggml_context* ctx,
                                   struct ggml_tensor*  x,
                                   struct ggml_tensor*  kernel,
                                   struct ggml_tensor*  bias,
                                   int stride,
                                   int dilation,
                                   int groups) {
    const int K     = static_cast<int>(kernel->ne[0]);
    const int C_in  = static_cast<int>(x->ne[1]);
    const int T_in  = static_cast<int>(x->ne[0]);

    const int pad_total = (K - 1) * dilation - (stride - 1);
    const int extra     = sconv1d_extra_padding(T_in, K, stride, pad_total);

    // Pad on dim 0 (T): left=pad_total, right=extra.
    struct ggml_tensor* xp = ggml_pad_ext(ctx, x,
                                          /*lp0=*/pad_total, /*rp0=*/extra,
                                          /*lp1=*/0,         /*rp1=*/0,
                                          /*lp2=*/0,         /*rp2=*/0,
                                          /*lp3=*/0,         /*rp3=*/0);

    // ggml's im2col-based conv requires the kernel in F16. Cast on the fly
    // when needed; downstream (M3+) we'll store kernels as F16 in the gguf.
    struct ggml_tensor* k = (kernel->type == GGML_TYPE_F16)
                              ? kernel
                              : ggml_cast(ctx, kernel, GGML_TYPE_F16);

    struct ggml_tensor* y;
    if (groups == 1) {
        y = ggml_conv_1d(ctx, k, xp, stride, /*p0=*/0, /*d0=*/dilation);
    } else if (groups == C_in) {
        y = ggml_conv_1d_dw(ctx, k, xp, stride, /*p0=*/0, /*d0=*/dilation);
    } else {
        VV_LOG_ERROR("sconv1d_causal: groups=%d not supported (must be 1 or C_in=%d)",
                     groups, C_in);
        return nullptr;
    }
    return maybe_add_bias_t(ctx, y, bias);
}

struct ggml_tensor* sconv1d_causal_streaming(struct ggml_context* ctx,
                                             struct ggml_tensor*  x,
                                             struct ggml_tensor*  kernel,
                                             struct ggml_tensor*  bias,
                                             int stride,
                                             int dilation,
                                             int groups,
                                             StreamingCache&       cache,
                                             const std::string&    layer_id) {
    const int K        = static_cast<int>(kernel->ne[0]);
    const int C_in     = static_cast<int>(x->ne[1]);
    const int B        = static_cast<int>(x->ne[2]);
    const int T_in     = static_cast<int>(x->ne[0]);
    const int pad_total = (K - 1) * dilation - (stride - 1);
    const int context  = pad_total;  // samples of left context to retain

    auto& entry = cache[layer_id];
    entry.T = context;
    entry.C = C_in;

    // Allocate the cache-prefix leaf tensor; the caller populates it after
    // ggml_backend_alloc_ctx_tensors via ggml_backend_tensor_set, since
    // .data is null in a no_alloc=true ctx until allocation runs.
    struct ggml_tensor* prefix = nullptr;
    if (context > 0) {
        prefix = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, context, C_in, B);
        ggml_set_name(prefix, ("cache_prefix_" + layer_id).c_str());
    }
    entry.prefix = prefix;

    // Concat prefix and x along dim 0 (time). When prefix is null we just
    // run the conv on x directly (= context_size 0, no extra padding needed).
    struct ggml_tensor* xcat = prefix ? ggml_concat(ctx, prefix, x, /*dim=*/0) : x;
    struct ggml_tensor* xp   = xcat;

    // Optional right-pad for stride alignment, on the FINAL chunk only.
    int extra = 0;
    if (cache.is_final_chunk) {
        extra = sconv1d_extra_padding(T_in + context, K, stride, /*pad_total=*/0);
    }
    if (extra > 0) {
        xp = ggml_pad_ext(ctx, xp,
                          /*lp0=*/0, /*rp0=*/extra,
                          /*lp1=*/0, /*rp1=*/0,
                          /*lp2=*/0, /*rp2=*/0,
                          /*lp3=*/0, /*rp3=*/0);
    }

    struct ggml_tensor* k = (kernel->type == GGML_TYPE_F16)
                              ? kernel
                              : ggml_cast(ctx, kernel, GGML_TYPE_F16);
    struct ggml_tensor* y;
    if (groups == 1) {
        y = ggml_conv_1d(ctx, k, xp, stride, /*p0=*/0, /*d0=*/dilation);
    } else if (groups == C_in && stride == 1 && B == 1) {
        y = depthwise_conv_shifted(ctx, xp, kernel, dilation);
    } else if (groups == C_in) {
        y = ggml_conv_1d_dw(ctx, k, xp, stride, /*p0=*/0, /*d0=*/dilation);
    } else {
        VV_LOG_ERROR("sconv1d_causal_streaming: groups=%d not supported", groups);
        return nullptr;
    }

    // Register a view of the last `context` samples of the input (BEFORE
    // any right-padding — only the actual input samples live in the cache
    // for the next chunk). Used post-compute to refresh entry.data.
    if (context > 0) {
        const int T_avail = T_in + context;       // pre-extra
        const int start   = std::max(0, T_avail - context);
        // ggml_view_3d operates on bytes; offset = start * nb[0]. Use the
        // pre-extra-pad tensor so we don't include any zeros we just added.
        struct ggml_tensor* base = xcat;
        struct ggml_tensor* view = ggml_view_3d(
            ctx, base,
            /*ne0=*/context,
            /*ne1=*/C_in,
            /*ne2=*/B,
            /*nb1=*/base->nb[1],
            /*nb2=*/base->nb[2],
            /*offset=*/static_cast<size_t>(start) * base->nb[0]);
        entry.next_view = ggml_cont(ctx, view);   // contiguous so copy-out is straightforward
    }

    return maybe_add_bias_t(ctx, y, bias);
}

struct ggml_tensor* sconv_transpose1d_causal(struct ggml_context* ctx,
                                             struct ggml_tensor*  x,
                                             struct ggml_tensor*  kernel,
                                             struct ggml_tensor*  bias,
                                             int stride) {
    const int K = static_cast<int>(kernel->ne[0]);
    const int trim_right = K - stride;  // trim_right_ratio = 1.0 (causal)

    // ggml-cuda's conv_transpose_1d implementation requires F32 kernels
    // (see ggml-cuda/conv-transpose-1d.cu:67). The CPU backend accepts
    // F16 too, but we standardize on F32 here so the same graph works
    // on both backends.
    struct ggml_tensor* k = (kernel->type == GGML_TYPE_F32)
                              ? kernel
                              : ggml_cast(ctx, kernel, GGML_TYPE_F32);

    struct ggml_tensor* y = conv_transpose_1d_any(ctx, k, x, stride);

    // y has shape [T_out_full, C_out, B] where T_out_full = (T-1)*stride + K.
    // Trim trim_right samples from the right (dim 0) using a view.
    if (trim_right > 0) {
        const int64_t T_out = y->ne[0] - trim_right;
        y = ggml_view_3d(ctx, y,
                         /*ne0=*/T_out, /*ne1=*/y->ne[1], /*ne2=*/y->ne[2],
                         /*nb1=*/y->nb[1], /*nb2=*/y->nb[2],
                         /*offset=*/0);
        y = ggml_cont(ctx, y);
    }
    return maybe_add_bias_t(ctx, y, bias);
}

struct ggml_tensor* sconv_transpose1d_causal_streaming(struct ggml_context* ctx,
                                                       struct ggml_tensor*  x,
                                                       struct ggml_tensor*  kernel,
                                                       struct ggml_tensor*  bias,
                                                       int stride,
                                                       StreamingCache&    cache,
                                                       const std::string& layer_id) {
    const int K    = static_cast<int>(kernel->ne[0]);
    const int C_in = static_cast<int>(x->ne[1]);
    const int B    = static_cast<int>(x->ne[2]);
    const int T_in = static_cast<int>(x->ne[0]);
    const int L    = (K - 1 + stride - 1) / stride;  // ceil((K-1)/stride) input frames

    auto& entry = cache[layer_id];
    entry.T = L;
    entry.C = C_in;

    struct ggml_tensor* prefix = nullptr;
    if (L > 0) {
        prefix = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, L, C_in, B);
        ggml_set_name(prefix, ("cache_prefix_" + layer_id).c_str());
    }
    entry.prefix = prefix;

    struct ggml_tensor* xp = x;
    if (prefix) xp = ggml_concat(ctx, prefix, x, /*dim=*/0);

    // conv_transpose_1d requires F32 kernels (matches sconv_transpose1d_causal).
    struct ggml_tensor* k = (kernel->type == GGML_TYPE_F32)
                              ? kernel : ggml_cast(ctx, kernel, GGML_TYPE_F32);
    struct ggml_tensor* y_full = conv_transpose_1d_any(ctx, k, xp, stride);

    // Emit exactly the new frames' outputs: [L*stride, L*stride + T_in*stride).
    const int64_t emit_off = static_cast<int64_t>(L) * stride;
    const int64_t emit_len = static_cast<int64_t>(T_in) * stride;
    struct ggml_tensor* y = ggml_view_3d(ctx, y_full,
        /*ne0=*/emit_len, /*ne1=*/y_full->ne[1], /*ne2=*/y_full->ne[2],
        /*nb1=*/y_full->nb[1], /*nb2=*/y_full->nb[2],
        /*offset=*/static_cast<size_t>(emit_off) * y_full->nb[0]);
    y = ggml_cont(ctx, y);

    // Cache the last L input frames for the next chunk's left context.
    if (L > 0) {
        struct ggml_tensor* base = xp;  // the prefix-and-input concat the conv read
        const int T_avail = T_in + L;
        const int start   = std::max(0, T_avail - L);
        struct ggml_tensor* view = ggml_view_3d(ctx, base,
            /*ne0=*/L, /*ne1=*/C_in, /*ne2=*/B,
            /*nb1=*/base->nb[1], /*nb2=*/base->nb[2],
            /*offset=*/static_cast<size_t>(start) * base->nb[0]);
        entry.next_view = ggml_cont(ctx, view);
    }

    return maybe_add_bias_t(ctx, y, bias);
}

}  // namespace vv
