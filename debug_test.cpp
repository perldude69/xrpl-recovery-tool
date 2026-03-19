#include <iostream>
#include <vector>
#include <cstring>
#include <openssl/sha.h>
#include <random>
#include <numeric>

const char* BIP39_WORDS[] = {
    "abandon", "ability", "able", "about", "above", "absent", "absorb", "abstract", "absurd", "abuse",
    "access", "accident", "account", "accuse", "achieve", "acid", "acoustic", "acquire", "across", "act",
    // ... full list would be here
};

using namespace std;

void pack_entropy(const vector<int>& indices, uint8_t* entropy) {
    memset(entropy, 0, 33);
    uint32_t buf = 0;
    int bib = 0;
    int ent_idx = 0;
    for (int i = 0; i < 24; i++) {
        buf = (buf << 11) | (indices[i] & 0x7FF);
        bib += 11;
        while (bib >= 8) {
            entropy[ent_idx++] = (buf >> (bib - 8)) & 0xFF;
            bib -= 8;
        }
    }
}

void unpack_and_repack_entropy(int pos, int word_idx, uint8_t* entropy) {
    int bit_start = pos * 11;
    int byte_idx = bit_start / 8;
    int bit_off = bit_start % 8;
    
    // Clear 11 bits starting at bit_off in byte_idx
    uint32_t chunk = (entropy[byte_idx] << 16) | (entropy[byte_idx + 1] << 8) | entropy[byte_idx + 2];
    int shift = 16 - 11 - bit_off;
    uint32_t mask = 0x7FF;
    chunk &= ~(mask << shift);
    chunk |= ((uint32_t)word_idx << shift);
    entropy[byte_idx] = (chunk >> 16) & 0xFF;
    entropy[byte_idx + 1] = (chunk >> 8) & 0xFF;
    entropy[byte_idx + 2] = chunk & 0xFF;
}

void GPU_style_unpack_and_repack(int pos, int word_idx, uint32_t ent[9]) {
    int bit_start = pos * 11;
    int word_idx_ent = bit_start / 32;
    int bit_off = bit_start % 32;
    
    uint32_t word = word_idx & 0x7FF;
    
    if (bit_off <= 21) {
        ent[word_idx_ent] &= ~(0x7FF << (21 - bit_off));
        ent[word_idx_ent] |= (word << (21 - bit_off));
    } else {
        int bits_hi = 32 - bit_off;
        int bits_lo = 11 - bits_hi;
        ent[word_idx_ent] &= ~(0x7FF >> bits_lo);
        ent[word_idx_ent] |= (word >> bits_lo);
        ent[word_idx_ent+1] &= ~(0x7FF << (32 - bits_lo));
        ent[word_idx_ent+1] |= (word << (32 - bits_lo));
    }
}

int main() {
    // Test with known values
    vector<int> indices(24);
    indices[0] = 0;  // abandon
    indices[1] = 1;   // ability
    indices[2] = 2;   // able
    // ... fill rest with zeros for simplicity
    
    uint8_t entropy[33];
    pack_entropy(indices, entropy);
    
    cout << "Original entropy bytes 0-32:" << endl;
    for (int i = 0; i < 33; i++) {
        printf("%02x ", entropy[i]);
        if ((i+1) % 16 == 0) cout << endl;
    }
    cout << endl;
    
    // Pack as uint32_t array (little-endian)
    uint32_t ent[9];
    memset(ent, 0, sizeof(ent));
    memcpy(ent, entropy, 33);
    
    cout << "\nAs uint32_t little-endian:" << endl;
    for (int i = 0; i < 9; i++) {
        printf("ent[%d] = 0x%08x\n", i, ent[i]);
    }
    
    // Now try updating position 0 with word "about" (index 4)
    int pos = 0;
    int word_idx = 4;
    
    // CPU style
    uint8_t entropy2[33];
    memcpy(entropy2, entropy, 33);
    unpack_and_repack_entropy(pos, word_idx, entropy2);
    
    // GPU style
    uint32_t ent2[9];
    memcpy(ent2, ent, sizeof(ent));
    GPU_style_unpack_and_repack(pos, word_idx, ent2);
    
    cout << "\nAfter updating pos=" << pos << " with word_idx=" << word_idx << endl;
    cout << "CPU style (bytes): ";
    for (int i = 0; i < 33; i++) printf("%02x ", entropy2[i]);
    cout << endl;
    
    cout << "GPU style (bytes): ";
    uint8_t* ent2_bytes = (uint8_t*)ent2;
    for (int i = 0; i < 33; i++) printf("%02x ", ent2_bytes[i]);
    cout << endl;
    
    cout << "Match: " << (memcmp(entropy2, ent2_bytes, 33) == 0 ? "YES" : "NO") << endl;
    
    return 0;
}
