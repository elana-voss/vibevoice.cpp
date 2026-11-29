// The gguf reader behind every component. A file audio.cpp wrote is read
// through audiocpp_layout (its names and settings shown as ours), and BF16
// tensors, which no op here takes, are converted while they load: small ones
// to F32, the rest to F16.
#include "model_loader.hpp"
#include "audiocpp_layout.hpp"
#include "backend.hpp"
#include "common.hpp"

#include <cstdio>
#include <cstring>
#include <vector>

namespace vv {

// fseek takes a long, 32 bits on Windows: a tensor past 2 GiB (the 1.5B
// model's file is 3.2 GB) could not be reached.
static int seek64(FILE* fp, size_t off) {
#ifdef _WIN32
    return _fseeki64(fp, static_cast<long long>(off), SEEK_SET);
#else
    return fseeko(fp, static_cast<off_t>(off), SEEK_SET);
#endif
}

ModelLoader::ModelLoader() = default;

ModelLoader::ModelLoader(struct gguf_context* borrowed) : gguf_(borrowed), owns_gguf_(false) {}

ModelLoader::~ModelLoader() {
    if (promote_buffer_) ggml_backend_buffer_free(promote_buffer_);
    if (promote_ctx_)    ggml_free(promote_ctx_);
    if (backend_buffer_) ggml_backend_buffer_free(backend_buffer_);
    if (gguf_ && owns_gguf_) gguf_free(gguf_);
    if (ctx_)            ggml_free(ctx_);
}

bool ModelLoader::load(const std::string& path) {
    if (gguf_ || ctx_) {
        VV_LOG_ERROR("ModelLoader::load called twice");
        return false;
    }

    // Load gguf metadata only (no_alloc=true). The actual tensor data is
    // copied into a backend buffer below so it lives wherever ggml's
    // active backend wants — CPU RAM by default, GPU VRAM when CUDA /
    // Metal / Vulkan / hipBLAS is selected.
    struct gguf_init_params p {};
    p.no_alloc = true;
    p.ctx      = &ctx_;

    gguf_ = gguf_init_from_file(path.c_str(), p);
    if (!gguf_) {
        VV_LOG_ERROR("ModelLoader: gguf_init_from_file failed for %s", path.c_str());
        return false;
    }

    const LayoutKind kind = read_audiocpp_layout(*this, &foreign_);
    if (kind == LayoutKind::Error) return false;

    const int64_t n = gguf_get_n_tensors(gguf_);
    std::vector<bool> from_bf16;
    index_tensors(kind, &from_bf16);

    // Allocate every tensor in ctx_ on the active backend's buffer. After
    // this each ggml_tensor's `data` pointer references backend memory
    // (host pages on CPU; device VRAM on GPU). Reads/writes have to go
    // through ggml_backend_tensor_{set,get}. Tensor-less ggufs (e.g. the
    // tokenizer-only file) skip allocation entirely.
    if (n > 0) {
        backend_buffer_ = ggml_backend_alloc_ctx_tensors(ctx_, vv::backend());
        if (!backend_buffer_) {
            VV_LOG_ERROR("ModelLoader: backend_alloc_ctx_tensors failed");
            return false;
        }
    }
    if (n == 0) {
        VV_LOG_INFO("loaded %s: %lld tensors, %lld kv (no tensor data)",
                    path.c_str(), 0LL, static_cast<long long>(gguf_get_n_kv(gguf_)));
        return true;
    }
    if (!upload_tensors(path, from_bf16)) return false;

    VV_LOG_INFO("loaded %s: %lld tensors, %lld kv (backend=%s)",
                path.c_str(),
                static_cast<long long>(n),
                static_cast<long long>(gguf_get_n_kv(gguf_)),
                vv::backend_name());
    return true;
}

void ModelLoader::index_tensors(LayoutKind kind, std::vector<bool>* from_bf16_out) {
    const int64_t n = gguf_get_n_tensors(gguf_);
    tensor_names_.reserve(static_cast<size_t>(n));
    auto& from_bf16 = *from_bf16_out;
    from_bf16.assign(static_cast<size_t>(n), false);
    for (int64_t i = 0; i < n; ++i) {
        const char* name = gguf_get_tensor_name(gguf_, i);
        if (!name) continue;
        struct ggml_tensor* t = ggml_get_tensor(ctx_, name);
        if (!t) {
            VV_LOG_WARN("ModelLoader: tensor %s present in gguf header but missing from ctx", name);
            continue;
        }
        if (t->type == GGML_TYPE_BF16) {
            retype(t, ggml_nelements(t) <= kSmallElems ? GGML_TYPE_F32 : GGML_TYPE_F16);
            from_bf16[i] = true;
        }
        const std::string ours = kind == LayoutKind::AudioCpp ? foreign_.names[i] : name;
        if (ours.empty()) continue;
        tensor_names_.push_back(ours);
        tensor_by_name_.emplace(ours, t);
    }
    // A tied weight is a second name for the tensor, not a copy.
    for (const auto& a : foreign_.aliases) {
        auto it = tensor_by_name_.find(a.second);
        if (it != tensor_by_name_.end() && !tensor_by_name_.count(a.first)) {
            tensor_by_name_.emplace(a.first, it->second);
            tensor_names_.push_back(a.first);
        }
    }
}

bool ModelLoader::upload_tensors(const std::string& path, const std::vector<bool>& from_bf16) {
    const int64_t n = gguf_get_n_tensors(gguf_);
    // Stream the on-disk tensor bytes into the backend buffer. We open
    // the file ourselves (gguf has the byte offsets but doesn't expose a
    // streaming reader) and read each tensor in turn into a small CPU
    // staging buffer, then upload via ggml_backend_tensor_set. The
    // staging buffer is sized to the largest tensor we encounter.
    FILE* fp = std::fopen(path.c_str(), "rb");
    if (!fp) {
        VV_LOG_ERROR("ModelLoader: fopen %s failed", path.c_str());
        return false;
    }
    const size_t data_off = gguf_get_data_offset(gguf_);
    std::vector<uint8_t> stage;
    std::vector<float>   wide;
    std::vector<uint8_t> narrow;
    for (int64_t i = 0; i < n; ++i) {
        const char* name = gguf_get_tensor_name(gguf_, i);
        if (!name) continue;
        struct ggml_tensor* t = ggml_get_tensor(ctx_, name);
        if (!t) continue;
        const size_t off = data_off + gguf_get_tensor_offset(gguf_, i);
        const size_t sz  = gguf_get_tensor_size(gguf_, i);
        if (sz == 0) continue;
        if (stage.size() < sz) stage.resize(sz);
        if (seek64(fp, off) != 0
         || std::fread(stage.data(), 1, sz, fp) != sz) {
            VV_LOG_ERROR("ModelLoader: read failed for tensor %s", name);
            std::fclose(fp);
            return false;
        }
        if (!from_bf16[i]) {
            ggml_backend_tensor_set(t, stage.data(), 0, sz);
            continue;
        }
        const int64_t ne = ggml_nelements(t);
        wide.resize(static_cast<size_t>(ne));
        ggml_bf16_to_fp32_row(reinterpret_cast<const ggml_bf16_t*>(stage.data()), wide.data(), ne);
        if (t->type == GGML_TYPE_F32) {
            ggml_backend_tensor_set(t, wide.data(), 0, ggml_nbytes(t));
        } else {
            narrow.resize(ggml_nbytes(t));
            ggml_fp32_to_fp16_row(wide.data(), reinterpret_cast<ggml_fp16_t*>(narrow.data()), ne);
            ggml_backend_tensor_set(t, narrow.data(), 0, ggml_nbytes(t));
        }
    }
    std::fclose(fp);
    return true;
}

void ModelLoader::retype(struct ggml_tensor* t, enum ggml_type type) {
    // Only before the backend buffer exists: the tensor has no data yet.
    t->type  = type;
    t->nb[0] = ggml_type_size(type);
    t->nb[1] = t->nb[0] * (t->ne[0] / ggml_blck_size(type));
    for (int d = 2; d < GGML_MAX_DIMS; ++d) t->nb[d] = t->nb[d - 1] * t->ne[d - 1];
}

struct ggml_tensor* ModelLoader::tensor(const std::string& name) const {
    auto it = tensor_by_name_.find(name);
    return (it == tensor_by_name_.end()) ? nullptr : it->second;
}

void ModelLoader::promote_small_f16_to_f32(size_t max_elems) {
    if (!ctx_) return;
    // Identify f16 tensors small enough to be worth promoting (norm
    // scales, biases, gammas, tiny embeddings — anything ggml's CPU
    // element-wise ops won't auto-cast).
    size_t to_promote = 0;
    for (const auto& kv : tensor_by_name_) {
        const struct ggml_tensor* t = kv.second;
        if (!t || t->type != GGML_TYPE_F16) continue;
        if (ggml_nelements(t) > max_elems) continue;
        ++to_promote;
    }
    if (to_promote == 0) return;

    // Sibling ctx for the promoted tensor metadata. no_alloc=true — the
    // data lives in a backend buffer we allocate after building the ctx,
    // mirroring the main load() path so promoted tensors are usable on
    // any backend (CPU, CUDA, etc.).
    const size_t mem_size = (to_promote + 1) * ggml_tensor_overhead() + 64ull * 1024;
    struct ggml_init_params ip {};
    ip.mem_size = mem_size;
    ip.no_alloc = true;
    promote_ctx_ = ggml_init(ip);
    if (!promote_ctx_) {
        VV_LOG_ERROR("promote: ggml_init(%zu) failed", mem_size);
        return;
    }

    // Build the new f32 tensors first, then allocate the backend buffer
    // for them in one shot. This matches the gguf load pattern.
    struct PromotionEntry { struct ggml_tensor* nt; std::string key; };
    std::vector<PromotionEntry> pending;
    pending.reserve(to_promote);
    size_t f32_bytes = 0;
    for (const auto& kv : tensor_by_name_) {
        struct ggml_tensor* t = kv.second;
        if (!t || t->type != GGML_TYPE_F16) continue;
        const size_t n = ggml_nelements(t);
        if (n > max_elems) continue;
        struct ggml_tensor* nt = ggml_new_tensor(promote_ctx_, GGML_TYPE_F32,
                                                  ggml_n_dims(t), t->ne);
        if (!nt) continue;
        ggml_set_name(nt, kv.first.c_str());
        pending.push_back({nt, kv.first});
        f32_bytes += n * sizeof(float);
    }
    promote_buffer_ = ggml_backend_alloc_ctx_tensors(promote_ctx_, vv::backend());
    if (!promote_buffer_) {
        VV_LOG_ERROR("promote: backend_alloc_ctx_tensors failed");
        return;
    }

    // Convert each f16 source to f32 via a CPU staging buffer (read from
    // backend, convert in CPU code, write back to the destination
    // backend buffer). Same path works whether backend is CPU or GPU.
    std::vector<ggml_fp16_t> stage_in;
    std::vector<float>       stage_out;
    for (auto& e : pending) {
        struct ggml_tensor* src_t = tensor_by_name_[e.key];
        const size_t n = ggml_nelements(src_t);
        if (stage_in.size() < n)  stage_in.resize(n);
        if (stage_out.size() < n) stage_out.resize(n);
        ggml_backend_tensor_get(src_t, stage_in.data(), 0, n * sizeof(ggml_fp16_t));
        for (size_t i = 0; i < n; ++i) stage_out[i] = ggml_fp16_to_fp32(stage_in[i]);
        ggml_backend_tensor_set(e.nt, stage_out.data(), 0, n * sizeof(float));
        // Repoint the lookup map so callers see the f32 promoted tensor.
        tensor_by_name_[e.key] = e.nt;
    }
    VV_LOG_INFO("promoted %zu small f16 tensors to f32 (threshold %zu elems, %.1f MB)",
                pending.size(), max_elems, f32_bytes / (1024.0 * 1024.0));
}

bool ModelLoader::has(const std::string& name) const {
    return tensor_by_name_.count(name) > 0;
}

namespace {
int64_t find_key(struct gguf_context* g, const std::string& key) {
    return gguf_find_key(g, key.c_str());  // returns -1 if missing
}
}  // namespace

int32_t ModelLoader::get_i32(const std::string& key, int32_t def) const {
    if (auto it = foreign_.i32.find(key); it != foreign_.i32.end()) return it->second;
    if (!gguf_) return def;
    int64_t k = find_key(gguf_, key);
    if (k < 0) return def;
    enum gguf_type t = gguf_get_kv_type(gguf_, k);
    if (t == GGUF_TYPE_INT32)  return gguf_get_val_i32(gguf_, k);
    if (t == GGUF_TYPE_UINT32) return static_cast<int32_t>(gguf_get_val_u32(gguf_, k));
    return def;
}

int64_t ModelLoader::get_i64(const std::string& key, int64_t def) const {
    if (auto it = foreign_.i32.find(key); it != foreign_.i32.end()) return it->second;
    if (!gguf_) return def;
    int64_t k = find_key(gguf_, key);
    if (k < 0) return def;
    enum gguf_type t = gguf_get_kv_type(gguf_, k);
    if (t == GGUF_TYPE_INT64)  return gguf_get_val_i64(gguf_, k);
    if (t == GGUF_TYPE_UINT64) return static_cast<int64_t>(gguf_get_val_u64(gguf_, k));
    if (t == GGUF_TYPE_INT32)  return gguf_get_val_i32(gguf_, k);
    if (t == GGUF_TYPE_UINT32) return gguf_get_val_u32(gguf_, k);
    return def;
}

uint32_t ModelLoader::get_u32(const std::string& key, uint32_t def) const {
    return static_cast<uint32_t>(get_i32(key, static_cast<int32_t>(def)));
}

float ModelLoader::get_f32(const std::string& key, float def) const {
    if (auto it = foreign_.f32.find(key); it != foreign_.f32.end()) return it->second;
    if (!gguf_) return def;
    int64_t k = find_key(gguf_, key);
    if (k < 0) return def;
    enum gguf_type t = gguf_get_kv_type(gguf_, k);
    if (t == GGUF_TYPE_FLOAT32) return gguf_get_val_f32(gguf_, k);
    if (t == GGUF_TYPE_FLOAT64) return static_cast<float>(gguf_get_val_f64(gguf_, k));
    return def;
}

bool ModelLoader::get_bool(const std::string& key, bool def) const {
    if (!gguf_) return def;
    int64_t k = find_key(gguf_, key);
    if (k < 0) return def;
    if (gguf_get_kv_type(gguf_, k) == GGUF_TYPE_BOOL) return gguf_get_val_bool(gguf_, k);
    return def;
}

std::string ModelLoader::get_str(const std::string& key, const std::string& def) const {
    if (auto it = foreign_.str.find(key); it != foreign_.str.end()) return it->second;
    if (!gguf_) return def;
    int64_t k = find_key(gguf_, key);
    if (k < 0) return def;
    if (gguf_get_kv_type(gguf_, k) != GGUF_TYPE_STRING) return def;
    const char* s = gguf_get_val_str(gguf_, k);
    return s ? std::string(s) : def;
}

std::vector<int32_t> ModelLoader::get_i32_array(const std::string& key) const {
    if (auto it = foreign_.i32_arr.find(key); it != foreign_.i32_arr.end()) return it->second;
    std::vector<int32_t> out;
    if (!gguf_) return out;
    int64_t k = find_key(gguf_, key);
    if (k < 0) return out;
    if (gguf_get_kv_type(gguf_, k) != GGUF_TYPE_ARRAY) return out;
    enum gguf_type at = gguf_get_arr_type(gguf_, k);
    if (at != GGUF_TYPE_INT32 && at != GGUF_TYPE_UINT32) return out;
    const size_t n = gguf_get_arr_n(gguf_, k);
    out.resize(n);
    const auto* data = static_cast<const int32_t*>(gguf_get_arr_data(gguf_, k));
    if (data && n) std::memcpy(out.data(), data, n * sizeof(int32_t));
    return out;
}

std::vector<std::string> ModelLoader::get_str_array(const std::string& key) const {
    std::vector<std::string> out;
    if (!gguf_) return out;
    int64_t k = find_key(gguf_, key);
    if (k < 0) return out;
    if (gguf_get_kv_type(gguf_, k) != GGUF_TYPE_ARRAY) return out;
    if (gguf_get_arr_type(gguf_, k) != GGUF_TYPE_STRING) return out;
    const size_t n = gguf_get_arr_n(gguf_, k);
    out.reserve(n);
    for (size_t i = 0; i < n; ++i) {
        const char* s = gguf_get_arr_str(gguf_, k, i);
        out.emplace_back(s ? s : "");
    }
    return out;
}

bool ModelLoader::has_key(const std::string& key) const {
    return gguf_ && find_key(gguf_, key) >= 0;
}

std::vector<int64_t> ModelLoader::get_i64_array(const std::string& key) const {
    std::vector<int64_t> out;
    if (!gguf_) return out;
    const int64_t k = find_key(gguf_, key);
    if (k < 0 || gguf_get_kv_type(gguf_, k) != GGUF_TYPE_ARRAY) return out;
    const enum gguf_type t = gguf_get_arr_type(gguf_, k);
    // gguf_get_arr_data aborts on a string array: the type is checked first.
    if (t != GGUF_TYPE_UINT8 && t != GGUF_TYPE_INT32 && t != GGUF_TYPE_UINT32 &&
        t != GGUF_TYPE_INT64 && t != GGUF_TYPE_UINT64) return out;
    const size_t n = gguf_get_arr_n(gguf_, k);
    const void*  d = gguf_get_arr_data(gguf_, k);
    out.resize(n);
    for (size_t i = 0; i < n; ++i) {
        switch (t) {
            case GGUF_TYPE_UINT8:  out[i] = static_cast<const uint8_t*>(d)[i];  break;
            case GGUF_TYPE_INT32:  out[i] = static_cast<const int32_t*>(d)[i];  break;
            case GGUF_TYPE_UINT32: out[i] = static_cast<const uint32_t*>(d)[i]; break;
            case GGUF_TYPE_INT64:  out[i] = static_cast<const int64_t*>(d)[i];  break;
            default: out[i] = static_cast<int64_t>(static_cast<const uint64_t*>(d)[i]); break;
        }
    }
    return out;
}

std::string ModelLoader::get_bytes(const std::string& key) const {
    if (!gguf_) return "";
    const int64_t k = find_key(gguf_, key);
    if (k < 0 || gguf_get_kv_type(gguf_, k) != GGUF_TYPE_ARRAY) return "";
    const enum gguf_type t = gguf_get_arr_type(gguf_, k);
    if (t != GGUF_TYPE_UINT8 && t != GGUF_TYPE_INT8) return "";
    const auto* d = static_cast<const char*>(gguf_get_arr_data(gguf_, k));
    return std::string(d, d + gguf_get_arr_n(gguf_, k));
}

std::vector<std::string> ModelLoader::file_tensor_names() const {
    std::vector<std::string> out;
    if (!gguf_) return out;
    const int64_t n = gguf_get_n_tensors(gguf_);
    out.reserve(static_cast<size_t>(n));
    for (int64_t i = 0; i < n; ++i) {
        const char* s = gguf_get_tensor_name(gguf_, i);
        out.emplace_back(s ? s : "");
    }
    return out;
}

}  // namespace vv
