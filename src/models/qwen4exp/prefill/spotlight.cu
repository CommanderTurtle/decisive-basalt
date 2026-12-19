// One probe query per head. Scratch is linear in the number of item tokens.
#include "spotlight.hpp"

#include <cuda_runtime.h>
#include <math_constants.h>
#include <algorithm>
#include <cmath>
#include <cstdint>

namespace basalt::prefill::detail {
namespace {
constexpr int kThreads = 256;
constexpr int kDim = 256;
constexpr int kKeys = 2;
constexpr unsigned kMask = 0xffffffffu;

__device__ float unpack(float x) { return x; }
__device__ float unpack(uint16_t x) { return __uint_as_float((unsigned) x << 16); }

template<bool Max>
__device__ float reduce_warp(float x) {
    for (int step = 16; step; step >>= 1) {
        const float y = __shfl_xor_sync(kMask, x, step);
        x = Max ? fmaxf(x, y) : x + y;
    }
    return x;
}

template<bool Max>
__device__ float reduce_block(float x, float* scratch, int t) {
    const int lane = t % 32;
    x = reduce_warp<Max>(x);
    if (!lane) scratch[t / 32] = x;
    __syncthreads();
    x = lane < kThreads / 32 ? scratch[lane] : (Max ? -CUDART_INF_F : 0.f);
    __syncthreads();
    return reduce_warp<Max>(x);
}

template<class T>
__device__ void dot(const T* q, const T* keys, float* weights, int count, int heads, int h, int item, int lane) {
    if (item >= count) return;
    const T* k = keys + (item * kKeys + h / (heads / kKeys)) * kDim;
    float x = 0;
    for (int i = lane; i < kDim; i += 32) x += unpack(q[h * kDim + i]) * unpack(k[i]);
    x = reduce_warp<false>(x);
    if (!lane) weights[h * count + item] = x * (1.f / 16.f);   // 1 / sqrt(head_dim)
}

template<class T>
__global__ void dots(const T* q, const T* keys, float* weights, int count, int heads) {
    dot(q, keys, weights, count, heads, blockIdx.y, (blockIdx.x * kThreads + threadIdx.x) / 32, threadIdx.x % 32);
}

__device__ void softmax(float* row, int n, float* scratch, int t) {
    float m = -CUDART_INF_F;
    for (int i = t; i < n; i += kThreads) m = fmaxf(m, row[i]);
    m = reduce_block<true>(m, scratch, t);
    float sum = 0;
    for (int i = t; i < n; i += kThreads) {
        const float p = expf(row[i] - m);
        row[i] = p;
        sum += p;
    }
    sum = reduce_block<false>(sum, scratch, t);
    for (int i = t; i < n; i += kThreads) row[i] /= sum;
}

__global__ void normalize(float* weights, int count) {
    __shared__ float scratch[kThreads / 32];
    softmax(weights + blockIdx.x * count, count, scratch, threadIdx.x);
}

__device__ void average(const float* weights, float* sum, int count, int heads, int layers, int item, bool first) {
    if (item >= count) return;
    float value = 0;
    for (int h = 0; h < heads; ++h) value += weights[h * count + item];
    sum[item] = (first ? 0.f : sum[item]) + value / (heads * layers);
}

__global__ void combine(const float* weights, float* sum, int count, int heads, int layers, bool first) {
    average(weights, sum, count, heads, layers, blockIdx.x * kThreads + threadIdx.x, first);
}

bool checked(cudaError_t status, const char* where, std::string& err) {
    if (status == cudaSuccess) return true;
    err = std::string("Spotlight: ") + where + ": " + cudaGetErrorString(status);
    (void) cudaGetLastError();
    return false;
}
}  // namespace

SpotlightTap::~SpotlightTap() {
    if (weights_) cudaFree(weights_);
}

bool SpotlightTap::init(int tokens, int heads, bool bf16, bool single_chunk, cudaStream_t stream, std::string& err) {
    result_.scores.clear();
    result_.no_room = false;
    if (!result_.valid(tokens) || (heads != 16 && heads != 24) || weights_) {
        err = "Spotlight: invalid prompt or query geometry";
        return false;
    }
    stream_ = stream;
    bf16_ = bf16;
    tokens_ = tokens;
    count_ = result_.end - result_.begin;
    heads_ = heads;
    layers_ = result_.layers / 4;   // every fourth transformer layer is QSA
    const size_t extra = single_chunk ? 0 : (size_t) count_ * layers_ * kKeys * kDim * (bf16 ? 2 : 4);
    const size_t rows = (size_t) count_ * (heads_ + 1);
    const cudaError_t allocation = cudaMalloc(&weights_, rows * sizeof(float) + extra);
    result_.no_room = allocation == cudaErrorMemoryAllocation;
    if (!checked(allocation, "allocating probe buffers", err)) return false;
    sum_ = weights_ + count_ * heads_;
    if (!single_chunk) keys_ = reinterpret_cast<unsigned char*>(weights_ + rows);
    return true;
}

bool SpotlightTap::observe(int layer, int first, int rows, const void* k, const void* q, std::string& err) {
    // Never normalize over uninitialized keys if a caller skipped a layer or a chunk.
    if (!weights_ || !k || !q || first != next_first_ || rows < 1 || first > tokens_ - rows ||
        layer != next_layer_ || (layer && rows != chunk_rows_) || (!keys_ && rows != tokens_)) {
        err = "Spotlight: invalid QSA chunk";
        return false;
    }
    const int bytes = bf16_ ? 2 : 4;
    const size_t stride = kKeys * kDim * bytes;
    const auto* keys = static_cast<const unsigned char*>(k);
    if (keys_) {
        auto* dst = keys_ + layer * count_ * stride;
        const int lo = std::max(first, result_.begin), hi = std::min(first + rows, result_.end);
        if (hi > lo && !checked(cudaMemcpyAsync(dst + (lo - result_.begin) * stride, keys + (lo - first) * stride,
                                                (hi - lo) * stride, cudaMemcpyDeviceToDevice, stream_),
                                "saving item keys", err)) return false;
        keys = dst;
    } else {
        keys += result_.begin * stride;
    }
    chunk_rows_ = rows;
    if (++next_layer_ == layers_) {
        next_layer_ = 0;
        next_first_ += rows;
    }
    if (first + rows != tokens_) return true;
    const auto* probe = static_cast<const unsigned char*>(q) + (size_t) (rows - 1) * heads_ * kDim * bytes;
    const dim3 grid((count_ * 32 + kThreads - 1) / kThreads, heads_);
    if (bf16_) dots<<<grid, kThreads, 0, stream_>>>((const uint16_t*) probe, (const uint16_t*) keys, weights_, count_, heads_);
    else dots<<<grid, kThreads, 0, stream_>>>((const float*) probe, (const float*) keys, weights_, count_, heads_);
    normalize<<<heads_, kThreads, 0, stream_>>>(weights_, count_);
    combine<<<(count_ + kThreads - 1) / kThreads, kThreads, 0, stream_>>>(weights_, sum_, count_, heads_, layers_, layer == 0);
    return checked(cudaPeekAtLastError(), "scoring the probe", err);
}

bool SpotlightTap::finish(std::string& err) {
    if (!weights_ || next_first_ != tokens_) { err = "Spotlight: incomplete probe"; return false; }
    std::vector<float> scores(count_);
    if (!checked(cudaMemcpyAsync(scores.data(), sum_, count_ * sizeof(float), cudaMemcpyDeviceToHost, stream_),
                 "reading scores", err) || !checked(cudaStreamSynchronize(stream_), "finishing scores", err)) return false;
    double total = 0;
    for (float score : scores) {
        if (!(score >= 0)) { err = "Spotlight: invalid score"; return false; }
        total += score;
    }
    if (std::abs(total - 1.) > 1e-4) { err = "Spotlight: invalid score sum"; return false; }
    result_.scores.swap(scores);
    return true;
}

}  // namespace basalt::prefill::detail
