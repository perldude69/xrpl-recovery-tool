#include <iostream>
#include <vector>
#include <cstring>
#include <openssl/evp.h>
#include <openssl/hmac.h>
#include <secp256k1.h>
using namespace std;

extern const char* BIP39_WORDS[2048];

int main() {
    // From the test, positions 8 and 10 are missing
    // The full mnemonic has:
    // pos 8: arch
    // pos 10: drum
    
    // Generate the full mnemonic indices
    uint8_t ent[32] = {0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07,
                        0x08, 0x09, 0x0a, 0x0b, 0x0c, 0x0d, 0x0e, 0x0f,
                        0x10, 0x11, 0x12, 0x13, 0x14, 0x15, 0x16, 0x17,
                        0x18, 0x19, 0x1a, 0x1b, 0x1c, 0x1d, 0x1e, 0x1f};
    uint8_t hash[32]; SHA256(ent, 32, hash);
    vector<uint8_t> bits;
    for (int i = 0; i < 32; i++) for (int j = 7; j >= 0; j--) bits.push_back((ent[i] >> j) & 1);
    for (int j = 7; j >= 0; j--) bits.push_back((hash[0] >> j) & 1);
    vector<int> full_indices(24);
    for (int i = 0; i < 24; i++) {
        int idx = 0;
        for (int j = 0; j < 11; j++) idx = (idx << 1) | bits[i * 11 + j];
        full_indices[i] = idx;
    }
    
    cout << "Position 8 word: " << BIP39_WORDS[full_indices[8]] << " (index " << full_indices[8] << ")" << endl;
    cout << "Position 10 word: " << BIP39_WORDS[full_indices[10]] << " (index " << full_indices[10] << ")" << endl;
    
    // Calculate the variation value for these words
    int word0 = full_indices[8];  // arch
    int word1 = full_indices[10]; // drum
    u64 variation = ((u64)word1 << 11) | word0;
    cout << "Variation value: " << variation << endl;
    
    return 0;
}
