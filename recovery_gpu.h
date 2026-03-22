#ifndef RECOVERY_GPU_H
#define RECOVERY_GPU_H

#include <vector>
#include <cstdint>
#include <utility>

struct WordPlug {
    int word_pos;
    int byte_idx;
    int bit_offset;
};

struct GpuHit {
    int idx1;
    int idx2;
    uint8_t seed[64];
};

struct GpuFilterResult {
    std::vector<int> base_indices;
    std::vector<std::pair<int, int>> hits;
};

// Phase 1: High-speed Asynchronous Checksum Filter
// Returns all finished chunks.
std::vector<GpuFilterResult> brute_force_gpu_async(const uint8_t* template_entropy, 
                                                   const std::vector<int>& base_indices,
                                                   WordPlug p1, 
                                                   WordPlug p2,
                                                   bool is_one_word,
                                                   bool flush = false);

// Phase 2: Heavy PBKDF2 Hashing (Batched)
void pbkdf2_gpu_batch(const std::vector<std::pair<int, int>>& hits, 
                      const std::vector<int*>& base_indices_ptrs,
                      const std::vector<int>& x_positions,
                      std::vector<GpuHit>& results);

#endif // RECOVERY_GPU_H
