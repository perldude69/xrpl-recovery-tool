#include <iostream>
#include <vector>
#include <cstring>
#include <openssl/sha.h>
#include <stdint.h>
using namespace std;
extern const char* BIP39_WORDS[2048];
typedef uint64_t u64;

void update_entropy(uint8_t* entropy, int pos, int word_idx) {
    int bit_start = pos * 11;
    int byte_idx = bit_start / 8;
    int bit_off = bit_start % 8;
    uint32_t chunk = (entropy[byte_idx] << 16) | (entropy[byte_idx + 1] << 8) | entropy[byte_idx + 2];
    uint32_t mask = 0x7FF;
    uint32_t val = word_idx & 0x7FF;
    int bits_to_shift = 16 - bit_off;
    chunk = (chunk & ~(mask << bits_to_shift)) | (val << bits_to_shift);
    entropy[byte_idx] = (chunk >> 16) & 0xFF;
    entropy[byte_idx + 1] = (chunk >> 8) & 0xFF;
    entropy[byte_idx + 2] = chunk & 0xFF;
}

int main() {
    uint8_t full_ent[33] = {0};
    
    int words[24] = {
        0,    // Position 0: abandon
        64,   // Position 1: amount
        1030, // Position 2: liar
        64,   // Position 3: amount
        643,  // Position 4: expire
        28,   // Position 5: adjust
        257,  // Position 6: cage
        266,  // Position 7: candy
        88,   // Position 8: arch
        771,  // Position 9: gather
        540,  // Position 10: drum
        241,  // Position 11: bullet
        8,    // Position 12: absurd
        1096, // Position 13: math
        610,  // Position 14: era
        1045, // Position 15: live
        176,  // Position 16: bid
        1478, // Position 17: rhythm
        50,   // Position 18: alien
        417,  // Position 19: crouch
        1422, // Position 20: range
        116,  // Position 21: attend
        963,  // Position 22: journey
        1891  // Position 23: unaware
    };
    
    // Build full entropy
    for(int i = 0; i < 24; i++) {
        update_entropy(full_ent, i, words[i]);
    }
    
    cout << "Full entropy (33 bytes): ";
    for(int i = 0; i < 33; i++) printf("%02x ", full_ent[i]);
    cout << endl;
    
    // Compute SHA256
    uint8_t hash[32];
    SHA256(full_ent, 33, hash);
    cout << "SHA256: ";
    for(int i = 0; i < 8; i++) printf("%02x", hash[i]);
    cout << endl;
    cout << "Checksum byte (SHA256[0]): " << hex << (int)hash[0] << dec << endl;
    cout << "Entropy[32]: " << hex << (int)full_ent[32] << dec << endl;
    cout << "Match: " << (hash[0] == full_ent[32] ? "YES" : "NO") << endl;
    
    // Now verify the correct variation
    // arch=88 at pos 8, drum=540 at pos 10
    // v = (540 << 11) | 88 = 1106008
    int word8 = 88;   // arch
    int word10 = 540; // drum
    u64 correct_v = ((u64)word10 << 11) | word8;
    cout << "\nCorrect variation v = " << correct_v << endl;
    cout << "word8 = " << word8 << ", word10 = " << word10 << endl;
    
    return 0;
}
