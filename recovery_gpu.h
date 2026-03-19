#ifndef RECOVERY_GPU_H
#define RECOVERY_GPU_H

#include <vector>
#include <cstdint>
#include <utility>

// Information for plugging a word's bits into the 33-byte entropy buffer
struct WordPlug {
    int byte_idx;
    int bit_offset;
};

// Entry point for the optimized GPU Checksum Filter
// Returns a list of (idx1, idx2) pairs that passed the BIP39 checksum
// template_entropy: 33 bytes with all known words and outer-loop missing words already baked in.
// p1, p2: The plugging locations for the final two words handled by the GPU.
std::vector<std::pair<int, int>> brute_force_gpu_chunk(const uint8_t* template_entropy, 
                                                       WordPlug p1, 
                                                       WordPlug p2,
                                                       bool is_one_word);

#endif // RECOVERY_GPU_H
