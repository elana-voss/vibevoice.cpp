// The 1.5B's store of encoded reference voices (voice_store.hpp).
#include "voice_store.hpp"

#include <functional>
#include <string_view>

namespace vv {

std::pair<uint64_t, size_t> VoiceStore::key_of(const std::vector<float>& samples) {
    const std::string_view bytes(reinterpret_cast<const char*>(samples.data()),
                                 samples.size() * sizeof(float));
    return {static_cast<uint64_t>(std::hash<std::string_view>{}(bytes)), samples.size()};
}

bool VoiceStore::find(const std::pair<uint64_t, size_t>& key, Entry* out) const {
    std::lock_guard<std::mutex> lock(mu_);
    const auto it = entries_.find(key);
    if (it == entries_.end()) return false;
    *out = it->second;
    ++hits_;
    return true;
}

void VoiceStore::put(const std::pair<uint64_t, size_t>& key, const Entry& e) {
    std::lock_guard<std::mutex> lock(mu_);
    entries_[key] = e;
}

int VoiceStore::hits() const {
    std::lock_guard<std::mutex> lock(mu_);
    return hits_;
}

}  // namespace vv
