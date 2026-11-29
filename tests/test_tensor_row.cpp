// read_tensor_row (backend.hpp): a row of an F32 and an F16 tensor on the
// active backend arrives as floats; a quantized tensor and a row past the
// end are refused with the destination untouched.

#include "backend.hpp"

#include "ggml.h"

#include <cstdio>
#include <vector>

namespace {

int fail(const char* what) {
    std::fprintf(stderr, "test_tensor_row: %s\n", what);
    return 1;
}

}  // namespace

int main() {
    constexpr int kN = 4, kRows = 3;
    struct ggml_init_params p {};
    p.mem_size = ggml_tensor_overhead() * 4;
    p.no_alloc = true;
    struct ggml_context* ctx = ggml_init(p);
    ggml_tensor* f32 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kN, kRows);
    ggml_tensor* f16 = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, kN, kRows);
    ggml_tensor* q8  = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, 32, 1);
    ggml_backend_buffer_t buf = vv::allocate_ctx_tensors(ctx);
    if (!buf) return fail("allocation failed");

    std::vector<float> v(kN * kRows);
    std::vector<ggml_fp16_t> h(kN * kRows);
    for (int i = 0; i < kN * kRows; ++i) {
        v[i] = 0.5f * static_cast<float>(i) - 2.0f;  // exact in F16 too
        h[i] = ggml_fp32_to_fp16(v[i]);
    }
    ggml_backend_tensor_set(f32, v.data(), 0, sizeof(float) * v.size());
    ggml_backend_tensor_set(f16, h.data(), 0, sizeof(ggml_fp16_t) * h.size());

    int rc = 0;
    for (ggml_tensor* t : {f32, f16}) {
        std::vector<float> row(kN, -99.0f);
        if (!vv::read_tensor_row(t, 2, kN, row.data())) { rc = fail("F32/F16 row refused"); break; }
        for (int i = 0; i < kN; ++i)
            if (row[i] != v[2 * kN + i]) { rc = fail("row values differ"); break; }
        float scalar = -99.0f;
        if (!vv::read_tensor_row(t, 0, 1, &scalar) || scalar != v[0]) { rc = fail("scalar wrong"); break; }
    }
    std::vector<float> row(32, -99.0f);
    if (!rc && vv::read_tensor_row(q8, 0, 32, row.data())) rc = fail("Q8_0 row accepted");
    if (!rc && row[0] != -99.0f) rc = fail("refused read wrote dst");
    if (!rc && vv::read_tensor_row(f32, kRows, kN, row.data())) rc = fail("row past end accepted");

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    if (!rc) std::printf("test_tensor_row ok\n");
    return rc;
}
