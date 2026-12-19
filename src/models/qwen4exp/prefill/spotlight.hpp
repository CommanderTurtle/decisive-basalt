#pragma once

#include "basalt/core/spotlight.hpp"
#include <cuda_runtime_api.h>
#include <string>

namespace basalt::prefill::detail {

/// One prompt only. A single chunk borrows K directly; a chunked prompt keeps just the
/// item keys of each QSA layer until the final chunk supplies the probe's query.
class SpotlightTap {
public:
    explicit SpotlightTap(core::Spotlight& result) : result_(result) {}
    ~SpotlightTap();
    SpotlightTap(const SpotlightTap&) = delete;
    SpotlightTap& operator=(const SpotlightTap&) = delete;
    bool init(int tokens, int heads, bool bf16, bool single_chunk, cudaStream_t stream, std::string& err);
    /// K [rows, 2, 256] and Q [rows, heads, 256], after norm and RoPE, before any KV-format transforms.
    bool observe(int layer, int first, int rows, const void* k, const void* q, std::string& err);
    bool finish(std::string& err);

private:
    core::Spotlight& result_;
    cudaStream_t stream_ = nullptr;
    float* weights_ = nullptr;
    float* sum_ = nullptr;
    unsigned char* keys_ = nullptr;
    int heads_ = 0, layers_ = 0, count_ = 0, tokens_ = 0;
    int next_first_ = 0, next_layer_ = 0, chunk_rows_ = 0;
    bool bf16_ = false;
};

}  // namespace basalt::prefill::detail
