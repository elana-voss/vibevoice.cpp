#ifndef VIBEVOICE_STREAMING_GRAPH_HPP
#define VIBEVOICE_STREAMING_GRAPH_HPP

// One chunk of a streaming pass (the speech decoder, an audio encoder) on a
// graph built once per pass and kept in its StreamingCache with its own
// allocator, as audio.cpp's streaming tokenizer does
// (tokenizer_audio.cpp:1185-1238): per chunk only the input and the conv
// caches' prefixes are set, the graph computed and the outputs read. The
// graph is rebuilt when the chunk's shape or the final-chunk padding changes,
// and by StreamingCache::clear().

#include "conv1d.hpp"

#include "ggml.h"

#include <cstdint>
#include <functional>
#include <vector>

namespace vv {

// Builds the pass's output from its input `x` ([ne0, ne1, 1] F32) in `ctx`,
// registering each streaming conv in the cache (sconv1d_causal_streaming).
using StreamingBuild = std::function<ggml_tensor*(ggml_context* ctx, ggml_tensor* x)>;

// Runs one chunk: `in` holds ne0 * ne1 floats; the output tensor's data goes
// to *out and its first two dimensions to out_ne. Zeros prefix each conv on
// the cache's first chunk, the previous chunk's tail after it.
bool run_streaming_chunk(StreamingCache& cache, const float* in, int64_t ne0, int64_t ne1,
                         const StreamingBuild& build, std::vector<float>* out,
                         int64_t out_ne[2]);

}  // namespace vv

#endif  // VIBEVOICE_STREAMING_GRAPH_HPP
