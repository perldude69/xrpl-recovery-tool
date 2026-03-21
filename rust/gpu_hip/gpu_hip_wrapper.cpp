#include "gpu_hip_wrapper.h"
#include <vector>
#include <cstring>
#include <iostream>

// Include the original HIP code
// We need to adapt the original recovery_gpu.hip code
// For now, we'll include a modified version that works with C interface

// Define WordPlug structure for HIP code
struct WordPlug {
    int word_pos;
    int byte_idx;
    int bit_offset;
};

// Forward declaration of the HIP function
std::vector<std::pair<int, int>> brute_force_gpu_chunk(
    const uint8_t* template_entropy,
    WordPlug p1,
    WordPlug p2,
    bool is_one_word
);

// Global state
static bool gpu_initialized = false;
static int device_count = 0;

extern "C" {

int gpu_init(void) {
    if (gpu_initialized) {
        return 0; // Already initialized
    }
    
    // Initialize HIP runtime
    // This is a placeholder - actual HIP initialization would go here
    std::cout << "Initializing HIP GPU..." << std::endl;
    
    // Check for HIP devices
    // For now, assume one device
    device_count = 1;
    gpu_initialized = true;
    
    return 0;
}

void gpu_cleanup(void) {
    if (gpu_initialized) {
        // Cleanup HIP resources
        std::cout << "Cleaning up HIP GPU resources..." << std::endl;
        gpu_initialized = false;
    }
}

int gpu_get_device_count(void) {
    return device_count;
}

int gpu_is_available(void) {
    return gpu_initialized && device_count > 0;
}

int gpu_brute_force_chunk(
    const uint8_t* template_entropy,
    WordPlugC p1,
    WordPlugC p2,
    int is_one_word,
    HitResult* out_hits,
    int max_hits,
    int* actual_hits
) {
    if (!gpu_initialized) {
        return -1; // GPU not initialized
    }
    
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
    } catch (const std::exception& e) {
        std::cerr << "GPU error: " << e.what() << std::endl;
        return -3;
    }
    
    // Copy results to output buffer
    int count = std::min((int)results.size(), max_hits);
    for (int i = 0; i < count; i++) {
        out_hits[i].idx1 = results[i].first;
        out_hits[i].idx2 = results[i].second;
    }
    
    *actual_hits = count;
    
    return 0;
}

} // extern "C"