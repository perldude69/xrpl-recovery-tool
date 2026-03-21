#include "recovery_gpu.h"
#include <vector>
#include <cstring>
#include <cstdlib>

// C wrapper for the HIP GPU function

extern "C" {

// Structure to match Rust's representation
typedef struct {
    int word_pos;
    int byte_idx;
    int bit_offset;
} WordPlugC;

typedef struct {
    int idx1;
    int idx2;
} HitResult;

// Initialize GPU (not needed for HIP, but kept for interface consistency)
int gpu_init() {
    // HIP initialization is automatic
    return 0;
}

// Cleanup GPU resources
void gpu_cleanup() {
    // HIP cleanup is automatic
}

// Get number of GPU devices
int gpu_get_device_count() {
    // For simplicity, return 1 if HIP is available
    return 1;
}

// Check if GPU is available
int gpu_is_available() {
    return 1; // Assume available if compiled with HIP
}

// Main GPU brute force function
int gpu_brute_force_chunk(
    const uint8_t* template_entropy,
    WordPlugC p1,
    WordPlugC p2,
    int is_one_word,
    HitResult* out_hits,
    int max_hits,
    int* actual_hits
) {
    if (!template_entropy || !out_hits || !actual_hits || max_hits <= 0) {
        return -2; // Invalid parameters
    }
    
    // Convert C structures to C++ structures
    WordPlug plug1, plug2;
    plug1.word_pos = p1.word_pos;
    plug1.byte_idx = p1.byte_idx;
    plug1.bit_offset = p1.bit_offset;
    
    plug2.word_pos = p2.word_pos;
    plug2.byte_idx = p2.byte_idx;
    plug2.bit_offset = p2.bit_offset;
    
    // Call the HIP function
    std::vector<std::pair<int, int>> results;
    try {
        results = brute_force_gpu_chunk(
            template_entropy,
            plug1,
            plug2,
            is_one_word == 1
        );
    } catch (...) {
        return -3; // GPU error
    }
    
    // Copy results to output buffer
    int count = results.size();
    if (count > max_hits) {
        count = max_hits;
    }
    
    for (int i = 0; i < count; i++) {
        out_hits[i].idx1 = results[i].first;
        out_hits[i].idx2 = results[i].second;
    }
    
    *actual_hits = count;
    
    return 0;
}

} // extern "C"