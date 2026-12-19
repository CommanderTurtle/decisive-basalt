// Final-query attention against the gathered-cell QSA kernel and a double-precision CPU softmax.
#include "models/qwen4exp/prefill/spotlight.hpp"
#include "basalt/kernels/bf16_bits.hpp"
#include "basalt/kernels/f16_bits.hpp"
#include "basalt/models/qwen4exp/kernels/qsa.hpp"

#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <type_traits>
#include <vector>

namespace {
namespace k = basalt::kernels;
using basalt::core::Spotlight;
using basalt::prefill::detail::SpotlightTap;

void check(cudaError_t e) {
    if (e != cudaSuccess) { std::printf("%s\n", cudaGetErrorString(e)); std::exit(2); }
}

template<class T>
struct Buffer {
    T* p = nullptr;
    explicit Buffer(size_t n) { check(cudaMalloc(&p, n * sizeof(T))); }
    ~Buffer() { cudaFree(p); }
    void put(const T* src, size_t n, size_t at = 0) { check(cudaMemcpy(p + at, src, n * sizeof(T), cudaMemcpyHostToDevice)); }
};

template<class T>
std::vector<T> cast(const std::vector<float>& x) {
    if constexpr (std::is_same_v<T, float>) return x;
    std::vector<T> out(x.size());
    std::transform(x.begin(), x.end(), out.begin(), k::bf16_from_f32);
    return out;
}

template<class T>
bool parity(int heads, int depth, int tokens, int lo, int hi, int chunk) {
    constexpr int d = 256, krow = 2 * d;
    const int layers = depth / 4, count = hi - lo, qrow = heads * d;
    std::mt19937 random(82);
    // Binary fractions representable in all three formats, so the FP16 reference reads the same keys.
    const auto sample = [&] { return ((int) (random() % 257) - 128) / 64.f; };
    std::vector<float> keys((size_t) tokens * krow * layers), queries((size_t) layers * qrow);
    std::generate(keys.begin(), keys.end(), sample);
    std::generate(queries.begin(), queries.end(), sample);
    Buffer<T> kd(keys.size()), qd((size_t) (tokens - 1 + layers) * qrow);
    kd.put(cast<T>(keys).data(), keys.size());
    qd.put(cast<T>(queries).data(), queries.size(), (size_t) (tokens - 1) * qrow);

    // Stop partway through a prompt. Neither a skipped chunk nor a partial result is valid;
    // leaving scope must release the outstanding copies before the next probe.
    {
        Spotlight partial{depth, lo, hi, {}};
        SpotlightTap tap(partial);
        std::string err;
        if (!tap.init(tokens, heads, sizeof(T) == 2, false, nullptr, err) ||
            !tap.observe(0, 0, chunk, kd.p, qd.p, err) ||
            tap.observe(0, chunk, 1, kd.p, qd.p, err) || tap.finish(err) || !partial.scores.empty())
            return false;
    }

    std::vector<double> cpu(count), gpu(count), row(count);
    std::vector<uint16_t> half((size_t) count * krow);
    std::vector<float> weights((size_t) heads * count);
    Buffer<uint16_t> kh(half.size()), vh(half.size());
    Buffer<float> qf(qrow), attn(qrow), wd(weights.size());
    check(cudaMemset(vh.p, 0, half.size() * sizeof(uint16_t)));
    auto shape = k::qsa_real_shapes();
    shape.n_head = heads;
    for (int l = 0; l < layers; ++l) {
        const float* key = keys.data() + (l * tokens + lo) * krow;
        const float* q = queries.data() + l * qrow;
        std::transform(key, key + half.size(), half.begin(), k::f16_from_f32);
        kh.put(half.data(), half.size());
        qf.put(q, qrow);
        k::qsa_attend(qf.p, kh.p, vh.p, count, shape, attn.p, wd.p, nullptr);
        check(cudaMemcpy(weights.data(), wd.p, weights.size() * sizeof(float), cudaMemcpyDeviceToHost));
        for (int h = 0; h < heads; ++h) {
            for (int j = 0; j < count; ++j) {
                double dot = 0;
                const float* a = key + j * krow + (h < heads / 2 ? 0 : d);
                for (int i = 0; i < d; ++i) dot += (double) q[h * d + i] * a[i];
                row[j] = dot / std::sqrt((double) d);
            }
            const double max = *std::max_element(row.begin(), row.end());
            double sum = 0;
            for (double& v : row) sum += v = std::exp(v - max);
            for (int j = 0; j < count; ++j) {
                cpu[j] += row[j] / (sum * heads * layers);
                gpu[j] += (double) weights[h * count + j] / (heads * layers);
            }
        }
    }
    std::vector<float> single;
    for (int step : {tokens, chunk}) {
        Spotlight result{depth, lo, hi, {}};
        SpotlightTap tap(result);
        std::string err;
        if (!tap.init(tokens, heads, sizeof(T) == 2, step == tokens, nullptr, err)) {
            std::printf("%s\n", err.c_str()); return false;
        }
        for (int at = 0; at < tokens; at += step)
            for (int l = 0; l < layers; ++l)
                if (!tap.observe(l, at, std::min(step, tokens - at), kd.p + (l * tokens + at) * krow,
                                 qd.p + (at + l) * qrow, err)) {
                    std::printf("%s\n", err.c_str()); return false;
                }
        if (!tap.finish(err) || (int) result.scores.size() != count) { std::printf("%s\n", err.c_str()); return false; }
        if (!single.empty() && single != result.scores) { std::printf("chunk boundary changed scores\n"); return false; }
        single = result.scores;
    }
    double ac = 0, rc = 0, ag = 0, rg = 0;
    for (int j = 0; j < count; ++j) {
        const double dc = std::abs(single[j] - cpu[j]), dg = std::abs(single[j] - gpu[j]);
        ac = std::max(ac, dc); rc = std::max(rc, dc / cpu[j]);
        ag = std::max(ag, dg); rg = std::max(rg, dg / gpu[j]);
    }
    std::printf("Spotlight %s h=%d depth=%d n=%d: CPU abs %.3g rel %.3g, QSA abs %.3g rel %.3g\n",
                sizeof(T) == 2 ? "BF16" : "FP32", heads, depth, count, ac, rc, ag, rg);
    return ac < 1e-6 && ag < 1e-6 && rc < 1e-5 && rg < 1e-5;
}
}  // namespace

int main() {
    if (!Spotlight{12, 0, 1, {}}.valid(2) || Spotlight{20, 0, 2, {}}.valid(2) ||
        Spotlight{16, 0, 1, {}}.valid(2) || Spotlight{36, 0, 1, {}}.valid(8193)) return 1;
    Spotlight bad{12, 0, 1, {1.f}};
    SpotlightTap tap(bad);
    std::string err;
    if (tap.init(2, 8, false, true, nullptr, err) || !bad.scores.empty() || bad.no_room || err.empty()) return 1;
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) return 77;
    return parity<float>(24, 12, 8192, 0, 8191, 517) &&
           parity<uint16_t>(16, 20, 259, 11, 241, 129) &&
           parity<float>(16, 28, 513, 27, 512, 64) &&
           parity<uint16_t>(16, 36, 2, 0, 1, 1) ? 0 : 1;
}
