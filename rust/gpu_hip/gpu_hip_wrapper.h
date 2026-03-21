#ifndef GPU_HIP_WRAPPER_H
#define GPU_HIP_WRAPPER_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

// Structure to hold word plug information
typedef struct {
    int word_pos;
    int byte_idx;
    int bit_offset;
} WordPlugC;

// Structure to hold hit results
typedef struct {
    int idx1;
    int idx2;
} HitResult;

// Initialize HIP GPU (call once at startup)
// Returns 0 on success, non-zero on error
int gpu_init(void);

// Cleanup HIP GPU resources
void gpu_cleanup(void);

// Get number of available GPU devices
int gpu_get_device_count(void);

// Perform GPU-accelerated checksum filtering
// Parameters:
//   template_entropy: 33-byte template entropy
//   p1: first word plug
//   p2: second word plug (can be zeroed if is_one_word is true)
//   is_one_word: 1 if one missing word, 2 if two missing words
//   out_hits: output buffer for hit results (must be allocated by caller)
//   max_hits: maximum number of hits that can be stored in out_hits
//   actual_hits: actual number of hits found (output parameter)
// Returns 0 on success, non-zero on error
int gpu_brute_force_chunk(
    const uint8_t* template_entropy,
    WordPlugC p1,
    WordPlugC p2,
    int is_one_word,
    HitResult* out_hits,
    int max_hits,
    int* actual_hits
);

// Check if GPU is available and initialized
int gpu_is_available(void);

#ifdef __cplusplus
}
#endif

#endif // GPU_HIP_WRAPPER_H