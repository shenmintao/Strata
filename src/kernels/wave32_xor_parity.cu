// Bit-pattern transport and fixed-tree reduction checks. No model or timing score.
#include <cuda_runtime.h>
#include "strata/kernels/wave32_xor.hpp"
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
constexpr int N = 32 * 256;
constexpr int ROWS = 8;
constexpr uint32_t GUARD = 0x5a1eabcd;

void check(cudaError_t result) {
    if (result != cudaSuccess) throw std::runtime_error(cudaGetErrorString(result));
}

template<bool DPP>
__global__ void transport(const uint32_t* bits, const float* values, uint32_t* out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int value = static_cast<int>(bits[i]);
    const int offsets[] = {1, 2, 4, 8, 16, 3};
#pragma unroll
    for (int j = 0; j < 6; ++j) {
        const int v = DPP ? strata::kernels::wave32_xor(value, offsets[j])
                          : __shfl_xor_sync(0xffffffffu, value, offsets[j], 32);
        out[j * N + i] = static_cast<uint32_t>(v);
    }
    float s = values[i], m = values[i];
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        s += DPP ? strata::kernels::wave32_xor(s, o) : __shfl_xor_sync(0xffffffffu, s, o, 32);
        m = fmaxf(m, DPP ? strata::kernels::wave32_xor(m, o) : __shfl_xor_sync(0xffffffffu, m, o, 32));
    }
    out[6 * N + i] = __float_as_uint(s);
    out[7 * N + i] = __float_as_uint(m);
}

std::vector<uint32_t> oracle(const std::vector<uint32_t>& bits, const std::vector<float>& values) {
    std::vector<uint32_t> out(ROWS * N);
    const int offsets[] = {1, 2, 4, 8, 16, 3};
    for (int i = 0; i < N; ++i)
        for (int j = 0; j < 6; ++j) out[j * N + i] = bits[(i & ~31) | ((i & 31) ^ offsets[j])];
    for (int wave = 0; wave < N; wave += 32) {
        std::array<float, 32> sums{}, maxima{}, next_sums{}, next_maxima{};
        for (int l = 0; l < 32; ++l) sums[l] = maxima[l] = values[wave + l];
        for (int o = 16; o > 0; o >>= 1) {
            for (int l = 0; l < 32; ++l) {
                volatile float rounded = sums[l] + sums[l ^ o];
                next_sums[l] = rounded;
                next_maxima[l] = std::fmax(maxima[l], maxima[l ^ o]);
            }
            sums = next_sums;
            maxima = next_maxima;
        }
        for (int l = 0; l < 32; ++l) {
            out[6 * N + wave + l] = std::bit_cast<uint32_t>(sums[l]);
            out[7 * N + wave + l] = std::bit_cast<uint32_t>(maxima[l]);
        }
    }
    return out;
}
}  // namespace

int main() {
    try {
        cudaDeviceProp prop{};
        check(cudaGetDeviceProperties(&prop, 0));
#if defined(STRATA_USE_HIP)
        if (!STRATA_HIP_DPP_TRANSPORT ||
            (std::string(prop.gcnArchName).find("gfx1200") != 0 &&
             std::string(prop.gcnArchName).find("gfx1201") != 0)) return 77;
        std::printf("ARCH=%s wave_size=%d\n", prop.gcnArchName, prop.warpSize);
#endif
        if (prop.warpSize != 32) return 77;
        size_t free_bytes = 0, total_bytes = 0;
        check(cudaMemGetInfo(&free_bytes, &total_bytes));
        if (free_bytes < (512ull << 20)) throw std::runtime_error("Insufficient free device budget");
        std::printf("FREE_BYTES=%llu\n", (unsigned long long) free_bytes);
        uint32_t *bits_gpu = nullptr, *out_gpu = nullptr;
        float* values_gpu = nullptr;
        check(cudaMalloc(&bits_gpu, N * sizeof(uint32_t)));
        check(cudaMalloc(&values_gpu, N * sizeof(float)));
        check(cudaMalloc(&out_gpu, (2 * ROWS * N + 64) * sizeof(uint32_t)));
        cudaStream_t stream{};
        check(cudaStreamCreate(&stream));
        int cases = 0;
        uint64_t checked_words = 0;
        const uint32_t specials[] = {0u, 0x80000000u, 0x7fc12345u, 0xffc54321u,
                                    0x7f800000u, 0xff800000u, 1u, 0x807fffffu};
        for (int threads : {32, 128}) {
            cudaGraph_t graph{};
            cudaGraphExec_t exec{};
            check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
            transport<false><<<N / threads, threads, 0, stream>>>(bits_gpu, values_gpu, out_gpu + 32);
            transport<true><<<N / threads, threads, 0, stream>>>(bits_gpu, values_gpu, out_gpu + 32 + ROWS * N);
            check(cudaStreamEndCapture(stream, &graph));
            check(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
            for (int pass = 0; pass < 4; ++pass) {
                std::vector<uint32_t> bits(N), found(2 * ROWS * N + 64, GUARD);
                std::vector<float> values(N);
                uint32_t seed = 0x27182818u + pass;
                for (int i = 0; i < N; ++i) {
                    seed ^= seed << 13; seed ^= seed >> 17; seed ^= seed << 5;
                    bits[i] = (i % 5 == 0) ? specials[(i / 5 + pass) % 8] : seed;
                    values[i] = std::ldexp(float(int(seed & 0xffffu) - 32768), (i + pass) % 19 - 9);
                }
                const auto expected = oracle(bits, values);
                check(cudaMemcpy(bits_gpu, bits.data(), N * sizeof(uint32_t), cudaMemcpyHostToDevice));
                check(cudaMemcpy(values_gpu, values.data(), N * sizeof(float), cudaMemcpyHostToDevice));
                check(cudaMemcpy(out_gpu, found.data(), found.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
                if (pass == 0) {
                    transport<false><<<N / threads, threads, 0, stream>>>(bits_gpu, values_gpu, out_gpu + 32);
                    transport<true><<<N / threads, threads, 0, stream>>>(bits_gpu, values_gpu, out_gpu + 32 + ROWS * N);
                } else check(cudaGraphLaunch(exec, stream));
                check(cudaGetLastError());
                check(cudaStreamSynchronize(stream));
                check(cudaMemcpy(found.data(), out_gpu, found.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
                for (int j = 0; j < 2 * ROWS * N + 64; ++j) {
                    const uint32_t want = (j < 32 || j >= 32 + 2 * ROWS * N) ? GUARD : expected[(j - 32) % (ROWS * N)];
                    if (found[j] != want) {
                        std::fprintf(stderr, "Mismatch threads=%d pass=%d word=%d got=%08x expected=%08x\n",
                                     threads, pass, j, found[j], want);
                        return 1;
                    }
                }
                ++cases;
                checked_words += found.size();
            }
            check(cudaGraphExecDestroy(exec));
            check(cudaGraphDestroy(graph));
        }
        check(cudaStreamDestroy(stream));
        check(cudaFree(out_gpu)); check(cudaFree(values_gpu)); check(cudaFree(bits_gpu));
        std::printf("PASS cases=%d checked_words=%llu guards=1 cpu_oracle=1 direct_and_graph=1\n",
                    cases, (unsigned long long) checked_words);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
