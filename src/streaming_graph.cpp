// A streaming pass's lasting graph: built on the first chunk (or a new
// shape), then only inputs set, computed and outputs read. See the header.
#include "streaming_graph.hpp"

#include "backend.hpp"
#include "common.hpp"

#include "ggml-alloc.h"
#include "ggml-backend.h"

namespace vv {

struct StreamingGraph {
    ggml_context*  ctx    = nullptr;
    ggml_gallocr_t galloc = nullptr;
    ggml_cgraph*   gf     = nullptr;
    ggml_tensor*   x      = nullptr;
    ggml_tensor*   y      = nullptr;
    int64_t        ne0 = 0, ne1 = 0;
    bool           final = false;

    StreamingGraph() = default;
    StreamingGraph(const StreamingGraph&) = delete;
    StreamingGraph& operator=(const StreamingGraph&) = delete;
    ~StreamingGraph() {
        if (galloc) ggml_gallocr_free(galloc);
        if (ctx) ggml_free(ctx);
    }
};

namespace {

// The graph for chunks of [ne0, ne1], its intermediates placed once by its
// own allocator; null on failure.
std::shared_ptr<StreamingGraph> build_graph(StreamingCache& cache, int64_t ne0, int64_t ne1,
                                            const StreamingBuild& build) {
    auto g = std::make_shared<StreamingGraph>();
    g->ne0 = ne0;
    g->ne1 = ne1;
    g->final = cache.is_final_chunk;
    ggml_init_params p {};
    p.mem_size = ggml_tensor_overhead() * 32768 + ggml_graph_overhead_custom(32768, false);
    p.no_alloc = true;
    g->ctx = ggml_init(p);
    if (!g->ctx) return nullptr;
    g->x = ggml_new_tensor_3d(g->ctx, GGML_TYPE_F32, ne0, ne1, 1);
    ggml_set_name(g->x, "streaming_in");
    ggml_set_input(g->x);
    g->y = build(g->ctx, g->x);
    if (!g->y) return nullptr;
    ggml_set_output(g->y);
    g->gf = ggml_new_graph_custom(g->ctx, 32768, false);
    ggml_build_forward_expand(g->gf, g->y);
    // Each conv's "last context" view is an output, kept until read back.
    for (auto& kv : cache) {
        StreamingCacheEntry& e = kv.second;
        if (e.prefix) ggml_set_input(e.prefix);
        if (e.next_view) {
            ggml_set_output(e.next_view);
            ggml_build_forward_expand(g->gf, e.next_view);
        }
    }
    ggml_backend_t b = backend();
    if (!b) return nullptr;
    g->galloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(b));
    if (!g->galloc || !ggml_gallocr_alloc_graph(g->galloc, g->gf)) {
        VV_LOG_ERROR("streaming graph: allocation failed");
        return nullptr;
    }
    ++cache.graph_builds;
    return g;
}

}  // namespace

bool run_streaming_chunk(StreamingCache& cache, const float* in, int64_t ne0, int64_t ne1,
                         const StreamingBuild& build, std::vector<float>* out,
                         int64_t out_ne[2]) {
    if (!in || !out || ne0 <= 0 || ne1 <= 0) return false;
    auto& g = cache.graph;
    if (!g || g->ne0 != ne0 || g->ne1 != ne1 || g->final != cache.is_final_chunk) {
        g.reset();  // the old graph's tensors go before the cache entries point anew
        g = build_graph(cache, ne0, ne1, build);
        if (!g) return false;
    }
    ggml_backend_tensor_set(g->x, in, 0, sizeof(float) * ne0 * ne1);
    for (auto& kv : cache) {
        StreamingCacheEntry& e = kv.second;
        if (!e.prefix || e.T == 0) continue;
        const size_t need = static_cast<size_t>(e.T) * e.C;
        if (cache.is_first_chunk || e.data.size() != need) e.data.assign(need, 0.0f);
        ggml_backend_tensor_set(e.prefix, e.data.data(), 0, sizeof(float) * need);
    }
    if (!compute_graph_allocated(g->gf)) return false;
    out_ne[0] = g->y->ne[0];
    out_ne[1] = g->y->ne[1];
    out->resize(static_cast<size_t>(ggml_nelements(g->y)));
    ggml_backend_tensor_get(g->y, out->data(), 0, sizeof(float) * out->size());
    for (auto& kv : cache) {
        StreamingCacheEntry& e = kv.second;
        if (!e.next_view || e.T == 0) continue;
        e.data.resize(static_cast<size_t>(e.T) * e.C);
        ggml_backend_tensor_get(e.next_view, e.data.data(), 0, sizeof(float) * e.data.size());
    }
    cache.is_first_chunk = false;
    return true;
}

}  // namespace vv
