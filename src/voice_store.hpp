#ifndef VIBEVOICE_VOICE_STORE_HPP
#define VIBEVOICE_VOICE_STORE_HPP

// The 1.5B's store of encoded reference voices, one per loaded model, in
// memory only. It keeps the acoustic encoder's means of each voice (ac_lat
// and Tc as run_encoder_buf returns them, before the render's noise), keyed
// by a hash of the loaded, normalized samples and their count: a file
// replaced under the same name is encoded anew, and the noise is still drawn
// from each render's rng, so a render that takes the store equals one that
// encodes. It holds no lock: one model's renders are serialised already
// (DPMSolverGraphs requires it; the C API holds its own lock).

#include <cstddef>
#include <cstdint>
#include <map>
#include <utility>
#include <vector>

namespace vv {

class VoiceStore {
public:
    struct Entry {
        std::vector<float> ac_lat;
        int                Tc = 0;
    };

    // The key of a voice's normalized samples.
    static std::pair<uint64_t, size_t> key_of(const std::vector<float>& samples);

    // A copy of the entry under key into *out; false when none is stored.
    bool find(const std::pair<uint64_t, size_t>& key, Entry* out) const;
    void put(const std::pair<uint64_t, size_t>& key, const Entry& e);
    // How many finds returned an entry (for tests and verbose output).
    int  hits() const;

private:
    std::map<std::pair<uint64_t, size_t>, Entry> entries_;
    mutable int hits_ = 0;
};

}  // namespace vv

#endif  // VIBEVOICE_VOICE_STORE_HPP
