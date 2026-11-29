#ifndef VIBEVOICE_MODEL_LOADER_HPP
#define VIBEVOICE_MODEL_LOADER_HPP

// Lightweight gguf reader, the one module that reads gguf (the build's layer
// check holds it). Wraps ggml's gguf_* API with a name→tensor map and typed
// metadata accessors. Used by every component that needs to load weights
// (tokenizer, qwen2, acoustic_tokenizer, diffusion_head, ...).
// Reads our own files and audio.cpp's VibeVoice files alike (the latter's
// names and settings translated by audiocpp_layout); BF16 tensors arrive as
// F32 (small) or F16.

#include "audiocpp_layout.hpp"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml.h"
#include "gguf.h"

#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace vv {

class ModelLoader {
public:
    ModelLoader();
    // A reader over a gguf header the caller owns and frees, no tensors
    // loaded (audiocpp_layout's test reads a header built in memory).
    explicit ModelLoader(struct gguf_context* borrowed);
    ~ModelLoader();

    ModelLoader(const ModelLoader&)            = delete;
    ModelLoader& operator=(const ModelLoader&) = delete;

    // Open the gguf file and load all tensor metadata + weight bytes into a
    // newly-created ggml_context. Tensors are looked up by name with `tensor`.
    bool load(const std::string& path);

    // Tensor lookup. Returns nullptr if not found.
    struct ggml_tensor* tensor(const std::string& name) const;
    bool                has(const std::string& name) const;

    // Cast all small (1-D / scalar / few-row) f16 tensors to f32 in-place.
    // ggml's CPU element-wise ops don't auto-cast f32 + f16, so norm scales,
    // biases, gammas and tiny embeddings need to be promoted up front when
    // the gguf was written in fp16. Large matmul weights stay fp16.
    //
    // `max_elems` is the size threshold (in scalar element count) for promotion.
    static constexpr size_t kSmallElems = 65536;
    void promote_small_f16_to_f32(size_t max_elems = kSmallElems);

    const std::vector<std::string>& tensor_names() const { return tensor_names_; }

    // Metadata accessors. Return the provided default if the key is absent or
    // wrong-typed.
    int32_t     get_i32(const std::string& key, int32_t       def = 0)  const;
    int64_t     get_i64(const std::string& key, int64_t       def = 0)  const;
    uint32_t    get_u32(const std::string& key, uint32_t      def = 0)  const;
    float       get_f32(const std::string& key, float         def = 0)  const;
    bool        get_bool(const std::string& key, bool         def = false) const;
    std::string get_str(const std::string& key, const std::string& def = {}) const;
    std::vector<int32_t> get_i32_array(const std::string& key) const;
    std::vector<std::string> get_str_array(const std::string& key) const;
    // Empty when absent or wrong-typed, as the ones above.
    bool                 has_key(const std::string& key) const;
    std::vector<int64_t> get_i64_array(const std::string& key) const;  // any integer type, widened
    std::string          get_bytes(const std::string& key) const;      // a UINT8 or INT8 array
    // The tensor names as the file stores them, by gguf index.
    std::vector<std::string> file_tensor_names() const;

    // Raw access if a caller needs more.
    struct gguf_context* gguf_ctx() const { return gguf_; }
    struct ggml_context* ggml_ctx() const { return ctx_; }

private:
    static void retype(struct ggml_tensor* t, enum ggml_type type);
    // load's steps: the name -> tensor map (BF16 ones retyped and marked),
    // then each tensor's bytes from the file into the backend buffer.
    void index_tensors(LayoutKind kind, std::vector<bool>* from_bf16);
    bool upload_tensors(const std::string& path, const std::vector<bool>& from_bf16);

    struct gguf_context*      gguf_           = nullptr;
    bool                      owns_gguf_      = true;
    struct ggml_context*      ctx_            = nullptr;  // tensor metadata
    struct ggml_context*      promote_ctx_    = nullptr;  // f32 promoted tensors
    ggml_backend_buffer_t     backend_buffer_ = nullptr;  // owns the actual weight data
    ggml_backend_buffer_t     promote_buffer_ = nullptr;  // owns promoted weight data
    std::vector<std::string>  tensor_names_;
    std::unordered_map<std::string, struct ggml_tensor*> tensor_by_name_;
    // An audio.cpp file's names and settings (its settings read before the
    // gguf's own keys); empty for our own files.
    ForeignLayout foreign_;
};

}  // namespace vv

#endif  // VIBEVOICE_MODEL_LOADER_HPP
