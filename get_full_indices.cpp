#include <iostream>
#include <vector>
#include <cstring>
#include <openssl/sha.h>
using namespace std;
extern const char* BIP39_WORDS[2048];

int main() {
    // Test entropy
    uint8_t ent[32] = {0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07,
                        0x08, 0x09, 0x0a, 0x0b, 0x0c, 0x0d, 0x0e, 0x0f,
                        0x10, 0x11, 0x12, 0x13, 0x14, 0x15, 0x16, 0x17,
                        0x18, 0x19, 0x1a, 0x1b, 0x1c, 0x1d, 0x1e, 0x1f};
    uint8_t hash[32]; SHA256(ent, 32, hash);
    vector<uint8_t> bits;
    for (int i = 0; i < 32; i++) for (int j = 7; j >= 0; j--) bits.push_back((ent[i] >> j) & 1);
    for (int j = 7; j >= 0; j--) bits.push_back((hash[0] >> j) & 1);
    vector<int> full_indices(24);
    for (int i = 0; i < 24; i++) { int idx = 0; for (int j = 0; j < 11; j++) idx = (idx << 1) | bits[i * 11 + j]; full_indices[i] = idx; }
    
    cout << "Word indices:" << endl;
    for(int i = 0; i < 24; i++) {
        cout << "Position " << i << ": " << full_indices[i] << " (" << BIP39_WORDS[full_indices[i]] << ")" << endl;
    }
    return 0;
}
