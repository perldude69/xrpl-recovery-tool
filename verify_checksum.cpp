#include <iostream>
#include <vector>
#include <cstring>
#include <openssl/sha.h>
using namespace std;

extern const char* BIP39_WORDS[2048];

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
    // Create base entropy with positions 8 and 10 cleared
    uint8_t ent[33] = {0};
    
    // The full mnemonic with arch at pos 8 and drum at pos 10
    // For v=1106008: arch=88 at pos 8, drum=540 at pos 10
    
    // First, let's create the full entropy
    uint8_t full_ent[33] = {0};
    
    // Words at each position (from the test mnemonic)
    int words[24] = {
        0,    // abandon (0)
        35,   // amount
        869,  // liar
        35,   // amount
        626,  // expire
        65,   // adjust
        282,  // cage
        319,  // candy
        88,   // arch (8) - CORRECT
        689,  // gather
        540,  // drum (10) - CORRECT
        84,   // bullet
        58,   // absurd
        976,  // math
        600,  // era
        871,  // live
        189,  // bid
        1396, // rhythm
        30,   // alien
        407,  // crouch
        1362, // range
        88,   // attend
        828,  // journey
        1998  // unaware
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
    cout << "Checksum byte: " << hex << (int)hash[0] << dec << endl;
    cout << "Entropy[32]: " << hex << (int)full_ent[32] << dec << endl;
    cout << "Match: " << (hash[0] == full_ent[32] ? "YES" : "NO") << endl;
    
    return 0;
}
