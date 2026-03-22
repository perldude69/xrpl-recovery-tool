#include <hip/hip_runtime.h>
#include <iostream>
#include <vector>
#include <cstdint>
#include <cstring>
#include "wordlist.h"
#include "recovery_gpu.h"

#define hipCheck(err) { if (err != hipSuccess) { std::cerr << "HIP Error: " << hipGetErrorString(err) << " at line " << __LINE__ << std::endl; exit(1); } }

#define MAX_HITS_PER_CHUNK 65536
#define PIPELINE_DEPTH 16

typedef uint64_t u64;

// --- KERNEL CONSTANTS ---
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

__constant__ u64 K512_D[80] = {
    0x428a2f98d728ae22ULL, 0x7137449123ef65cdULL, 0xb5c0fbcfec4d3b2fULL, 0xe9b5dba58189dbbcULL,
    0x3956c25bf348b538ULL, 0x59f111f1b605d019ULL, 0x923f82a4af194f9bULL, 0xab1c5ed5da6d8118ULL,
    0xd807aa98a3030242ULL, 0x12835b0145706fbeULL, 0x243185be4ee4b28cULL, 0x550c7dc3d5ffb4e2ULL,
    0x72be5d74f27b896fULL, 0x80deb1fe3b1696b1ULL, 0x9bdc06a725c71235ULL, 0xc19bf174cf692694ULL,
    0xe49b69c19ef14ad2ULL, 0xefbe4786384f25e3ULL, 0x0fc19dc68b8cd5b5ULL, 0x240ca1cc77ac9c65ULL,
    0x2de92c6f592b0275ULL, 0x4a7484aa6ea6e483ULL, 0x5cb0a9dcbd41fbd4ULL, 0x76f988da831153b5ULL,
    0x983e5152ee66dfabULL, 0xa831c66d2db43210ULL, 0xb00327c898fb213fULL, 0xbf597fc7beef0ee4ULL,
    0xc6e00bf33da88fc2ULL, 0xd5a79147930aa725ULL, 0x06ca6351e003826fULL, 0x142929670a0e6e70ULL,
    0x27b70a8546d22ffcULL, 0x2e1b21385c26c926ULL, 0x4d2c6dfc5ac42aedULL, 0x53380d139d95b3dfULL,
    0x650a73548baf63deULL, 0x766a0abb3c77b2a8ULL, 0x81c2c92e47edaee6ULL, 0x92722c851482353bULL,
    0xa2bfe8a14cf10364ULL, 0xa81a664bbc423001ULL, 0xc24b8b70d0f89791ULL, 0xc76c51a30654be30ULL,
    0xd192e819d6ef5218ULL, 0xd69906245565a910ULL, 0xf40e35855771202aULL, 0x106aa07032bbd1b8ULL,
    0x19a4c116b8d2d0c8ULL, 0x1e376c085141ab53ULL, 0x2748774cdf8eeb99ULL, 0x34b0bcb5e19b48a8ULL,
    0x391c0cb3c5c95a63ULL, 0x4ed8aa4ae3418acbULL, 0x5b9cca4f7763e373ULL, 0x682e6ff3d6b2b8a3ULL,
    0x748f82ee5defb2fcULL, 0x78a5636f43172f60ULL, 0x84c87814a1f0ab72ULL, 0x8cc702081a6439ecULL,
    0x90befffa23631e28ULL, 0xa4506cebde82bde9ULL, 0xbef9a3f7b2c67915ULL, 0xc67178f2e372532bULL,
    0xca273eceea26619cULL, 0xd186b8c721c0c207ULL, 0xeada7dd6cde0eb1eULL, 0xf57d4f7fee6ed178ULL,
    0x06f067aa72176fbaULL, 0x0a637dc5a2c898a6ULL, 0x113f9804bef90daeULL, 0x1b710b35131c471bULL,
    0x28db77f523047d84ULL, 0x32caab7b40c72493ULL, 0x3c9ebe0a15c9bebcULL, 0x431d67c49c100d4cULL,
    0x4cc5d4becb3e42b6ULL, 0x597f299cfc657e2aULL, 0x5fcb6fab3ad6faecULL, 0x6c44198c4a475817ULL
};

// --- DEVICE PRIMITIVES ---
__device__ __forceinline__ uint32_t rotr32(uint32_t x, uint32_t n) { return (x >> n) | (x << (32 - n)); }
__device__ __forceinline__ u64 rotr64(u64 x, int n) { return (x >> n) | (x << (64 - n)); }

__device__ void sha512_block_d(u64* state, const uint8_t* block) {
    u64 w[16];
    u64 a = state[0], b = state[1], c = state[2], d = state[3], e = state[4], f = state[5], g = state[6], h = state[7];
    for (int i = 0; i < 80; i++) {
        u64 wv;
        if (i < 16) {
            wv = w[i&15] = ((u64)block[i*8] << 56) | ((u64)block[i*8+1] << 48) | ((u64)block[i*8+2] << 40) | ((u64)block[i*8+3] << 32) |
                        ((u64)block[i*8+4] << 24) | ((u64)block[i*8+5] << 16) | ((u64)block[i*8+6] << 8) | (u64)block[i*8+7];
        } else {
            u64 s0 = (rotr64(w[(i-15)&15], 1) ^ rotr64(w[(i-15)&15], 8) ^ (w[(i-15)&15] >> 7));
            u64 s1 = (rotr64(w[(i-2)&15], 19) ^ rotr64(w[(i-2)&15], 61) ^ (w[(i-2)&15] >> 6));
            wv = w[i&15] = s1 + w[(i-7)&15] + s0 + w[(i-16)&15];
        }
        u64 S1 = (rotr64(e, 14) ^ rotr64(e, 18) ^ rotr64(e, 41));
        u64 ch = (e & f) ^ (~e & g);
        u64 t1 = h + S1 + ch + K512_D[i] + wv;
        u64 S0 = (rotr64(a, 28) ^ rotr64(a, 34) ^ rotr64(a, 39));
        u64 maj = (a & b) ^ (a & c) ^ (b & c);
        u64 t2 = S0 + maj;
        h = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
    }
    state[0] += a; state[1] += b; state[2] += c; state[3] += d;
    state[4] += e; state[5] += f; state[6] += g; state[7] += h;
}

__device__ void sha512_d(const uint8_t* data, size_t len, uint8_t* out) {
    u64 state[8] = { 0x6a09e667f3bcc908ULL, 0xbb67ae8584caa73bULL, 0x3c6ef372fe94f82bULL, 0xa54ff53a5f1d36f1ULL,
                     0x510e527fade682d1ULL, 0x9b05688c2b3e6c1fULL, 0x1f83d9abfb41bd6bULL, 0x5be0cd19137e2179ULL };
    size_t rem = len; const uint8_t* p = data;
    while (rem >= 128) { sha512_block_d(state, p); p += 128; rem -= 128; }
    uint8_t last[128]; for(int i=0; i<128; i++) last[i] = 0;
    for(size_t i=0; i<rem; i++) last[i] = p[i];
    last[rem] = 0x80;
    if (rem >= 112) { sha512_block_d(state, last); for(int i=0; i<128; i++) last[i] = 0; }
    u64 bits = (u64)len * 8;
    for (int i = 0; i < 8; i++) last[127-i] = (bits >> (i*8)) & 0xFF;
    sha512_block_d(state, last);
    for (int i = 0; i < 8; i++) for (int j = 0; j < 8; j++) out[i*8+j] = (uint8_t)(state[i] >> (56-j*8));
}

// --- KERNELS ---
__global__ void filter_kernel(const uint8_t* template_entropy, WordPlug p1, WordPlug p2, int num_x, uint32_t* out_hits, uint32_t* hit_count) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    long long combinations = (num_x == 1) ? 2048 : 4194304;
    if (tid >= combinations) return;
    int idx1 = (num_x == 1) ? (int)tid : (int)(tid / 2048);
    int idx2 = (num_x == 1) ? 0 : (int)(tid % 2048);
    
    uint8_t entropy[33]; 
    for(int i=0; i<33; i++) entropy[i] = template_entropy[i];
    
    auto update_entropy_local = [](uint8_t* ent, int pos, int idx) {
        int byte_idx = (pos * 11) / 8;
        int bit_offset = (pos * 11) % 8;
        uint32_t val = (uint32_t)(idx & 0x7FF);
        uint32_t chunk = ((uint32_t)ent[byte_idx] << 16) | ((uint32_t)ent[byte_idx + 1] << 8);
        if (byte_idx + 2 < 33) chunk |= (uint32_t)ent[byte_idx + 2];
        int shift = 24 - 11 - bit_offset;
        chunk &= ~(0x7FF << shift); chunk |= (val << shift);
        ent[byte_idx] = (uint8_t)(chunk >> 16); ent[byte_idx+1] = (uint8_t)(chunk >> 8);
        if (byte_idx + 2 < 33) ent[byte_idx+2] = (uint8_t)(chunk);
    };

    update_entropy_local(entropy, p1.word_pos, idx1);
    if (num_x > 1) update_entropy_local(entropy, p2.word_pos, idx2);

    uint32_t h[8];
    h[0] = 0x6a09e667; h[1] = 0xbb67ae85; h[2] = 0x3c6ef372; h[3] = 0xa54ff53a;
    h[4] = 0x510e527f; h[5] = 0x9b05688c; h[6] = 0x1f83d9ab; h[7] = 0x5be0cd19;
    uint32_t w[64];
    for (int i = 0; i < 8; i++) w[i] = __builtin_bswap32(((uint32_t*)entropy)[i]);
    w[8] = 0x80000000; for(int i=9; i<15; i++) w[i]=0; w[15] = 256;
    uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], h_ = h[7];
    for (int i = 0; i < 64; i++) {
        if (i >= 16) {
            uint32_t s0 = (rotr32(w[i-15], 7) ^ rotr32(w[i-15], 18) ^ (w[i-15] >> 3));
            uint32_t s1 = (rotr32(w[i-2], 17) ^ rotr32(w[i-2], 19) ^ (w[i-2] >> 10));
            w[i] = w[i-16] + s0 + w[i-7] + s1;
        }
        uint32_t S1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
        uint32_t ch = (e & f) ^ (~e & g);
        uint32_t t1 = h_ + S1 + ch + K256_D[i] + w[i];
        uint32_t S0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        h_ = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + S0 + maj;
    }
    if (entropy[32] == (uint8_t)((h[0] + a) >> 24)) {
        uint32_t hit_idx = atomicAdd(hit_count, 1);
        if (hit_idx < MAX_HITS_PER_CHUNK) { out_hits[hit_idx * 2] = (uint32_t)idx1; out_hits[hit_idx * 2 + 1] = (uint32_t)idx2; }
    }
}

__global__ void pbkdf2_kernel_optimized(const uint32_t* hits, uint32_t hit_count, const int* base_indices_all, int num_missing, const int* x_positions, const char* wordlist_flat, const int* word_offsets, const int* word_lens, uint8_t* out_seeds) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= hit_count) return;

    int idx1 = hits[tid * 2];
    int idx2 = hits[tid * 2 + 1];

    uint8_t mnemonic[512];
    int full_indices[24];
    const int* base_indices = base_indices_all + (tid * 24);
    for (int i=0; i<24; i++) full_indices[i] = base_indices[i];

    int plugged = 0;
    for(int i=0; i<num_missing; i++) {
        int pos = x_positions[i];
        if (full_indices[pos] == 0) {
            if (plugged == 0) { full_indices[pos] = idx1; plugged++; }
            else if (plugged == 1) { full_indices[pos] = idx2; plugged++; }
        }
    }
    
    int offset = 0;
    for (int i = 0; i < 24; i++) {
        int word_idx = full_indices[i];
        int len = word_lens[word_idx];
        const char* src = wordlist_flat + word_offsets[word_idx];
        for(int j=0; j<len; j++) mnemonic[offset++] = src[j];
        if (i < 23) mnemonic[offset++] = ' ';
    }

    uint8_t key[128];
    for(int i=0; i<128; i++) key[i] = 0;
    if (offset > 128) {
        sha512_d(mnemonic, offset, key);
    } else {
        for(int i=0; i<offset; i++) key[i] = mnemonic[i];
    }

    u64 ipad_state[8] = { 0x6a09e667f3bcc908ULL, 0xbb67ae8584caa73bULL, 0x3c6ef372fe94f82bULL, 0xa54ff53a5f1d36f1ULL,
                          0x510e527fade682d1ULL, 0x9b05688c2b3e6c1fULL, 0x1f83d9abfb41bd6bULL, 0x5be0cd19137e2179ULL };
    u64 opad_state[8] = { 0x6a09e667f3bcc908ULL, 0xbb67ae8584caa73bULL, 0x3c6ef372fe94f82bULL, 0xa54ff53a5f1d36f1ULL,
                          0x510e527fade682d1ULL, 0x9b05688c2b3e6c1fULL, 0x1f83d9abfb41bd6bULL, 0x5be0cd19137e2179ULL };
    
    uint8_t block[128];
    for(int i=0; i<128; i++) block[i] = key[i] ^ 0x36;
    sha512_block_d(ipad_state, block);
    for(int i=0; i<128; i++) block[i] = key[i] ^ 0x5c;
    sha512_block_d(opad_state, block);

    uint8_t u[64], t[64];
    u64 istate[8], ostate[8];
    
    // Iteration 1
    for(int i=0; i<8; i++) istate[i] = ipad_state[i];
    uint8_t salt_block[128];
    for(int i=0; i<128; i++) salt_block[i] = 0;
    const uint8_t salt_orig[12] = {'m','n','e','m','o','n','i','c', 0, 0, 0, 1};
    for(int i=0; i<12; i++) salt_block[i] = salt_orig[i];
    salt_block[12] = 0x80;
    salt_block[127] = 1120 & 0xFF; salt_block[126] = (1120 >> 8) & 0xFF;
    sha512_block_d(istate, salt_block);
    
    for(int i=0; i<8; i++) ostate[i] = opad_state[i];
    uint8_t o_block[128]; for(int i=0; i<128; i++) o_block[i] = 0;
    for(int i=0; i<8; i++) for(int j=0; j<8; j++) o_block[i*8+j] = (uint8_t)(istate[i] >> (56-j*8));
    o_block[64] = 0x80;
    o_block[127] = 1536 & 0xFF; o_block[126] = (1536 >> 8) & 0xFF;
    sha512_block_d(ostate, o_block);
    for(int i=0; i<8; i++) for(int j=0; j<8; j++) t[i*8+j] = u[i*8+j] = (uint8_t)(ostate[i] >> (56-j*8));

    // Iterations 2-2048
    for (int iter = 1; iter < 2048; iter++) {
        for(int k=0; k<8; k++) istate[k] = ipad_state[k];
        for(int k=0; k<64; k++) salt_block[k] = u[k];
        salt_block[64] = 0x80; for(int k=65; k<126; k++) salt_block[k] = 0;
        salt_block[127] = 1536 & 0xFF; salt_block[126] = (1536 >> 8) & 0xFF;
        sha512_block_d(istate, salt_block);

        for(int k=0; k<8; k++) ostate[k] = opad_state[k];
        for(int k=0; k<8; k++) for(int j=0; j<8; j++) o_block[k*8+j] = (uint8_t)(istate[k] >> (56-j*8));
        o_block[64] = 0x80; o_block[127] = 1536 & 0xFF; o_block[126] = (1536 >> 8) & 0xFF;
        sha512_block_d(ostate, o_block);
        
        for(int k=0; k<8; k++) {
            u64 val = ostate[k];
            for(int j=0; j<8; j++) {
                uint8_t b = (uint8_t)(val >> (56-j*8));
                u[k*8+j] = b;
                t[k*8+j] ^= b;
            }
        }
    }
    for(int i=0; i<64; i++) out_seeds[tid * 64 + i] = t[i];
}

// --- HOST ORCHESTRATION ---

struct Pipeline {
    hipStream_t stream;
    hipEvent_t events[PIPELINE_DEPTH];
    uint8_t* d_entropy[PIPELINE_DEPTH];
    uint32_t* d_hits[PIPELINE_DEPTH];
    uint32_t* d_hit_counts[PIPELINE_DEPTH];
    uint32_t* h_pinned_hit_counts[PIPELINE_DEPTH];
    std::vector<int> saved_indices[PIPELINE_DEPTH];
    int current_stage = 0;
    bool initialized = false;

    ~Pipeline() {
        if (initialized) {
            hipDeviceSynchronize();
            for(int i=0; i<PIPELINE_DEPTH; ++i) {
                hipEventDestroy(events[i]);
                hipFree(d_entropy[i]);
                hipFree(d_hits[i]);
                hipFree(d_hit_counts[i]);
                hipHostFree(h_pinned_hit_counts[i]);
            }
            hipStreamDestroy(stream);
        }
    }
};

static Pipeline pipeline;

void init_pipeline() {
    if (pipeline.initialized) return;
    hipCheck(hipStreamCreate(&pipeline.stream));
    for (int i = 0; i < PIPELINE_DEPTH; ++i) {
        hipCheck(hipEventCreateWithFlags(&pipeline.events[i], hipEventDisableTiming));
        hipCheck(hipMalloc(&pipeline.d_entropy[i], 33));
        hipCheck(hipMalloc(&pipeline.d_hits[i], MAX_HITS_PER_CHUNK * 2 * sizeof(uint32_t)));
        hipCheck(hipMalloc(&pipeline.d_hit_counts[i], sizeof(uint32_t)));
        hipCheck(hipHostMalloc(&pipeline.h_pinned_hit_counts[i], sizeof(uint32_t)));
        hipCheck(hipEventRecord(pipeline.events[i], pipeline.stream)); 
    }
    hipCheck(hipDeviceSynchronize());
    pipeline.initialized = true;
}

std::vector<GpuFilterResult> brute_force_gpu_async(const uint8_t* template_entropy, const std::vector<int>& base_indices, WordPlug p1, WordPlug p2, bool is_one_word, bool flush) {
    init_pipeline();
    std::vector<GpuFilterResult> results;
    int& stage = pipeline.current_stage;

    auto collect_stage = [&](int idx) {
        hipCheck(hipEventSynchronize(pipeline.events[idx]));
        uint32_t count = *pipeline.h_pinned_hit_counts[idx];
        if (count > 0) {
            uint32_t real_hits = (count > MAX_HITS_PER_CHUNK) ? MAX_HITS_PER_CHUNK : count;
            std::vector<uint32_t> hits_h(real_hits * 2);
            hipCheck(hipMemcpy(hits_h.data(), pipeline.d_hits[idx], real_hits * 2 * sizeof(uint32_t), hipMemcpyDeviceToHost));
            GpuFilterResult res; res.base_indices = std::move(pipeline.saved_indices[idx]);
            for(uint32_t j=0; j<real_hits; j++) res.hits.push_back({(int)hits_h[j*2], (int)hits_h[j*2+1]});
            results.push_back(std::move(res));
        }
        *pipeline.h_pinned_hit_counts[idx] = 0;
    };

    if (flush) {
        for(int i=0; i<PIPELINE_DEPTH; i++) collect_stage((stage + i) % PIPELINE_DEPTH);
        return results;
    }

    int oldest_stage = (stage + 1) % PIPELINE_DEPTH;
    if (hipEventQuery(pipeline.events[oldest_stage]) == hipSuccess) collect_stage(oldest_stage);

    hipCheck(hipEventSynchronize(pipeline.events[stage])); 
    uint32_t zero = 0;
    pipeline.saved_indices[stage] = base_indices;
    hipCheck(hipMemcpyAsync(pipeline.d_entropy[stage], template_entropy, 33, hipMemcpyHostToDevice, pipeline.stream));
    hipCheck(hipMemcpyAsync(pipeline.d_hit_counts[stage], &zero, sizeof(uint32_t), hipMemcpyHostToDevice, pipeline.stream));

    long long combos = is_one_word ? 2048 : 4194304;
    hipLaunchKernelGGL(filter_kernel, dim3((combos + 255) / 256), dim3(256), 0, pipeline.stream, 
        pipeline.d_entropy[stage], p1, p2, is_one_word ? 1 : 2, pipeline.d_hits[stage], pipeline.d_hit_counts[stage]);
    
    hipCheck(hipMemcpyAsync(pipeline.h_pinned_hit_counts[stage], pipeline.d_hit_counts[stage], sizeof(uint32_t), hipMemcpyDeviceToHost, pipeline.stream));
    hipCheck(hipEventRecord(pipeline.events[stage], pipeline.stream));
    stage = (stage + 1) % PIPELINE_DEPTH;
    return results;
}

void pbkdf2_gpu_batch(const std::vector<std::pair<int, int>>& hits, 
                      const std::vector<int*>& base_indices_ptrs,
                      const std::vector<int>& x_positions,
                      std::vector<GpuHit>& results) {
    if (hits.empty()) return;

    static uint32_t* d_hits_pbkdf2 = nullptr;
    static int* d_base_indices_all = nullptr, *d_x_pos = nullptr;
    static char* d_wl_flat = nullptr;
    static int* d_wl_offs = nullptr, *d_wl_lens = nullptr;
    static uint8_t* d_seeds = nullptr;
    static size_t d_hits_capacity = 0;
    
    if (!d_wl_flat) {
        std::string flat;
        std::vector<int> offsets, lens;
        for(int i=0; i<2048; i++) {
            offsets.push_back(flat.length());
            lens.push_back(strlen(BIP39_WORDS[i]));
            flat += BIP39_WORDS[i];
        }
        hipCheck(hipMalloc(&d_wl_flat, flat.length()));
        hipCheck(hipMemcpy(d_wl_flat, flat.c_str(), flat.length(), hipMemcpyHostToDevice));
        hipCheck(hipMalloc(&d_wl_offs, 2048 * sizeof(int)));
        hipCheck(hipMemcpy(d_wl_offs, offsets.data(), 2048 * sizeof(int), hipMemcpyHostToDevice));
        hipCheck(hipMalloc(&d_wl_lens, 2048 * sizeof(int)));
        hipCheck(hipMemcpy(d_wl_lens, lens.data(), 2048 * sizeof(int), hipMemcpyHostToDevice));
        hipCheck(hipMalloc(&d_x_pos, 24 * sizeof(int)));
        hipCheck(hipMemcpy(d_x_pos, x_positions.data(), x_positions.size() * sizeof(int), hipMemcpyHostToDevice));
    }

    if (hits.size() > d_hits_capacity) {
        if(d_hits_pbkdf2) hipFree(d_hits_pbkdf2);
        if(d_seeds) hipFree(d_seeds);
        if(d_base_indices_all) hipFree(d_base_indices_all);
        hipCheck(hipMalloc(&d_hits_pbkdf2, hits.size() * 2 * sizeof(uint32_t)));
        hipCheck(hipMalloc(&d_seeds, hits.size() * 64));
        hipCheck(hipMalloc(&d_base_indices_all, hits.size() * 24 * sizeof(int)));
        d_hits_capacity = hits.size();
    }

    std::vector<int> h_base_indices_all(hits.size() * 24);
    for(size_t i=0; i<hits.size(); i++) {
        memcpy(h_base_indices_all.data() + i * 24, base_indices_ptrs[i], 24 * sizeof(int));
    }

    hipCheck(hipMemcpy(d_hits_pbkdf2, hits.data(), hits.size() * 2 * sizeof(uint32_t), hipMemcpyHostToDevice));
    hipCheck(hipMemcpy(d_base_indices_all, h_base_indices_all.data(), hits.size() * 24 * sizeof(int), hipMemcpyHostToDevice));

    hipLaunchKernelGGL(pbkdf2_kernel_optimized, dim3((hits.size() + 63) / 64), dim3(64), 0, 0, 
                       (const uint32_t*)d_hits_pbkdf2, (uint32_t)hits.size(), d_base_indices_all, (int)x_positions.size(), d_x_pos,
                       d_wl_flat, d_wl_offs, d_wl_lens, d_seeds);
    
    hipCheck(hipDeviceSynchronize());

    std::vector<uint8_t> seeds_h(hits.size() * 64);
    hipCheck(hipMemcpy(seeds_h.data(), d_seeds, hits.size() * 64, hipMemcpyDeviceToHost));

    results.clear();
    for(size_t i = 0; i < hits.size(); i++) {
        GpuHit h;
        h.idx1 = hits[i].first;
        h.idx2 = hits[i].second;
        memcpy(h.seed, seeds_h.data() + i * 64, 64);
        results.push_back(h);
    }
}
