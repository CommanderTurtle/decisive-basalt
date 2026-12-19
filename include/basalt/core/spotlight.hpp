#pragma once

#include <cstdint>
#include <vector>

namespace basalt::core {

/// A fresh prompt's final token probes the item tokens [begin, end). Scores average the
/// attention distributions of all query heads in the first `layers` transformer layers.
struct Spotlight {
    int layers = 0;
    int begin = 0;
    int end = 0;
    std::vector<float> scores;
    bool no_room = false;  ///< probe scratch did not fit; refuse only this request

    static constexpr int max_depth(int64_t available) {
        return available >= 36 ? 36 : available >= 28 ? 28 : available >= 20 ? 20 : available >= 12 ? 12 : 0;
    }

    bool valid(int tokens) const {
        return layers > 0 && layers == max_depth(layers) &&
               begin >= 0 && begin < end && end < tokens && tokens <= 8192;
    }
};

}  // namespace basalt::core
