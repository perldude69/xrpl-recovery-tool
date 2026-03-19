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

// Entry point for the optimized GPU Checksum Filter
std::vector<std::pair<int, int>> brute_force_gpu_chunk(const uint8_t* template_entropy, 
                                                       WordPlug p1, 
                                                       WordPlug p2,
                                                       bool is_one_word);

#endif // RECOVERY_GPU_H
