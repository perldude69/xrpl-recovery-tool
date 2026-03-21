#include <hip/hip_runtime.h>
#include <iostream>
#include <vector>
#include <cstdint>
#include <chrono>
#include <cstring>
#include "recovery_gpu.h"

#define hipCheck(err) { if (err != hipSuccess) { std::cerr << "HIP Error: " << hipGetErrorString(err) << " at line " << __LINE__ << std::endl; exit(1); } }
#define MAX_HITS 4194304

__constant__ uint32_t K256_D[64] = {
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2
};

__device__ __forceinline__ uint32_t rotr32(uint32_t x, uint32_t n) { return (x >> n) | (x << (32 - n)); }

__device__ void sha256_32_d(const uint8_t* data, uint32_t* h) {
    h[0] = 0x6a09e667; h[1] = 0xbb67ae85; h[2] = 0x3c6ef372; h[3] = 0xa54ff53a;
    h[4] = 0x510e527f; h[5] = 0x9b05688c; h[6] = 0x1f83d9ab; h[7] = 0x5be0cd19;
    uint32_t w[16];
    for (int i = 0; i < 8; i++) w[i] = __builtin_bswap32(((uint32_t*)data)[i]);
    w[8] = 0x80000000; for(int i=9; i<15; i++) w[i]=0; w[15] = 256;
    uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], h_ = h[7];
    for (int i = 0; i < 64; i++) {
        uint32_t wv;
        if (i < 16) wv = w[i];
        else {
            uint32_t s0 = (rotr32(w[(i-15)&15], 7) ^ rotr32(w[(i-15)&15], 18) ^ (w[(i-15)&15] >> 3));
            uint32_t s1 = (rotr32(w[(i-2)&15], 17) ^ rotr32(w[(i-2)&15], 19) ^ (w[(i-2)&15] >> 10));
            wv = w[i&15] = w[(i-16)&15] + s0 + w[(i-7)&15] + s1;
        }
        uint32_t S1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
        uint32_t ch = (e & f) ^ (~e & g);
        uint32_t t1 = h_ + S1 + ch + K256_D[i] + wv;
        uint32_t S0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        h_ = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + S0 + maj;
    }
    h[0] += a;
}

__device__ __forceinline__ void update_entropy_d(uint8_t* entropy, int pos, int idx) {
    int byte_idx = (pos * 11) / 8;
    int bit_offset = (pos * 11) % 8;
    uint32_t val = (uint32_t)(idx & 0x7FF);
    uint32_t chunk = ((uint32_t)entropy[byte_idx] << 16) | ((uint32_t)entropy[byte_idx + 1] << 8);
    if (byte_idx + 2 < 33) chunk |= (uint32_t)entropy[byte_idx + 2];
    int shift = 24 - 11 - bit_offset;
    chunk &= ~(0x7FF << shift); chunk |= (val << shift);
    entropy[byte_idx] = (uint8_t)(chunk >> 16); entropy[byte_idx+1] = (uint8_t)(chunk >> 8);
    if (byte_idx + 2 < 33) entropy[byte_idx+2] = (uint8_t)(chunk);
}

__global__ void filter_kernel(const uint8_t* template_entropy, WordPlug p1, WordPlug p2, int num_x, uint32_t* out_hits, uint32_t* hit_count) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    long long combinations = (num_x == 1) ? 2048 : 4194304;
    if (tid >= combinations) return;
    int idx1 = (num_x == 1) ? (int)tid : (int)(tid / 2048);
    int idx2 = (num_x == 1) ? 0 : (int)(tid % 2048);
    uint8_t entropy[33]; for(int i=0; i<33; i++) entropy[i] = template_entropy[i];
    update_entropy_d(entropy, p1.word_pos, idx1);
    if (num_x > 1) update_entropy_d(entropy, p2.word_pos, idx2);
    uint32_t h[8]; sha256_32_d(entropy, h);
    if (entropy[32] == (uint8_t)(h[0] >> 24)) {
        uint32_t hit_idx = atomicAdd(hit_count, 1);
        if (hit_idx < MAX_HITS) { out_hits[hit_idx * 2] = (uint32_t)idx1; out_hits[hit_idx * 2 + 1] = (uint32_t)idx2; }
    }
}

std::vector<std::pair<int, int>> brute_force_gpu_chunk(const uint8_t* template_entropy, WordPlug p1, WordPlug p2, bool is_one_word) {
    static uint8_t* d_temp = nullptr; static uint32_t *d_hits = nullptr, *d_cnt = nullptr;
    if (!d_temp) { hipCheck(hipMalloc(&d_temp, 33)); hipCheck(hipMalloc(&d_hits, MAX_HITS * 2 * sizeof(uint32_t))); hipCheck(hipMalloc(&d_cnt, sizeof(uint32_t))); }
    hipCheck(hipMemcpy(d_temp, template_entropy, 33, hipMemcpyHostToDevice));
    uint32_t zero = 0; hipCheck(hipMemcpy(d_cnt, &zero, sizeof(uint32_t), hipMemcpyHostToDevice));
    long long combos = is_one_word ? 2048 : 4194304;
    hipLaunchKernelGGL(filter_kernel, dim3((combos+255)/256), dim3(256), 0, 0, d_temp, p1, p2, is_one_word ? 1 : 2, d_hits, d_cnt);
    hipCheck(hipDeviceSynchronize());
    uint32_t hit_count_h; hipCheck(hipMemcpy(&hit_count_h, d_cnt, sizeof(uint32_t), hipMemcpyDeviceToHost));
    std::vector<std::pair<int, int>> results;
    if (hit_count_h > 0) {
        uint32_t real_hits = (hit_count_h > MAX_HITS) ? MAX_HITS : hit_count_h;
        std::vector<uint32_t> hits_h(real_hits * 2);
        hipCheck(hipMemcpy(hits_h.data(), d_hits, real_hits * 2 * sizeof(uint32_t), hipMemcpyDeviceToHost));
        for(uint32_t i=0; i<real_hits; i++) results.push_back({(int)hits_h[i*2], (int)hits_h[i*2+1]});
    }
    return results;
}
