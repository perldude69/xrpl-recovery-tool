#include <hip/hip_runtime.h>
#include <iostream>
#include <vector>
#include <string>
#include <thread>
#include <atomic>
#include <chrono>
#include <iomanip>
#include <algorithm>
#include <unistd.h>
#include <mutex>
#include <fstream>
#include <sstream>
#include <cstring>
#include <random>
#include <unordered_map>
#include <cstdint>
#include <openssl/evp.h>
#include <openssl/sha.h>
#include <openssl/rand.h>
#include <openssl/hmac.h>
#include <secp256k1.h>
#include "wordlist.h"

using namespace std;

typedef uint64_t u64;
typedef uint32_t u32;

#define HIP_CHECK(command) \
    do { \
        hipError_t status = command; \
        if (status != hipSuccess) { \
            cerr << "Error: HIP reports " << hipGetErrorString(status) << " at line " << __LINE__ << endl; \
        } \
    } while (0)

__device__ __constant__ u32 d_K256[64] = {
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2
};

__device__ __forceinline__ u32 rotr32(u32 x, u32 n) { return (x >> n) | (x << (32 - n)); }

__device__ __forceinline__ void sha256_transform_ultra(u32 state[8], u32 W[16]) {
    u32 a = state[0], b = state[1], c = state[2], d = state[3], e = state[4], f = state[5], g = state[6], h = state[7];
    u32 t1;

    #pragma unroll
    for (int i = 0; i < 64; ++i) {
        u32 s1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
        u32 ch = (e & f) ^ (~e & g);
        t1 = h + s1 + ch + d_K256[i];

        if (i < 16) {
            t1 += W[i];
        } else {
            u32 s0_w = rotr32(W[(i - 15) & 15], 7) ^ rotr32(W[(i - 15) & 15], 18) ^ (W[(i - 15) & 15] >> 3);
            u32 s1_w = rotr32(W[(i - 2) & 15], 17) ^ rotr32(W[(i - 2) & 15], 19) ^ (W[(i - 2) & 15] >> 10);
            u32 next_w = W[(i - 16) & 15] + s0_w + W[(i - 7) & 15] + s1_w;
            W[i & 15] = next_w;
            t1 += next_w;
        }

        u32 s0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
        u32 maj = (a & b) ^ (a & c) ^ (b & c);
        u32 t2 = s0 + maj;

        h = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
    }

    state[0] += a; state[1] += b; state[2] += c; state[3] += d; state[4] += e; state[5] += f; state[6] += g; state[7] += h;
}

__global__ void filter_kernel_nitro(int num_x, const int* x_pos, const uint8_t* base_ent, u64* tested_count, u64* candidates, int* candidate_count, u64 start_v) {
    u64 tid = blockIdx.x * (u64)blockDim.x + threadIdx.x;
    u64 variation = start_v + tid;
    
    // Load 33 bytes of entropy from device memory
    uint8_t ent[33];
    #pragma unroll
    for(int i=0; i<33; i++) ent[i] = base_ent[i];

    // Update entropy with variation words - using CPU's byte order
    u64 v = variation;
    for(int i = 0; i < num_x; i++) {
        u32 word = (u32)(v & 0x7FF); v >>= 11;
        int pos = x_pos[i];
        int byte_idx = (pos * 11) / 8;
        int bit_offset = (pos * 11) % 8;
        
        // Load 3 bytes as big-endian (matching CPU)
        u32 chunk = (ent[byte_idx] << 16) | (ent[byte_idx + 1] << 8) | ent[byte_idx + 2];
        u32 mask = 0x7FF;
        u32 val = word & 0x7FF;
        int shift = 24 - 11 - bit_offset;
        chunk &= ~(mask << shift);
        chunk |= (val << shift);
        // Write back
        ent[byte_idx] = (chunk >> 16) & 0xFF;
        ent[byte_idx + 1] = (chunk >> 8) & 0xFF;
        ent[byte_idx + 2] = chunk & 0xFF;
    }
    
    // Compute SHA256 over 32 bytes (NOT 33 - checksum byte is separate)
    u32 state[8] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
    u32 block[16];
    
    // Pack 32 bytes into 16 uint32s for SHA256
    // SHA256 expects big-endian byte order within each uint32
    block[0] = (ent[0] << 24) | (ent[1] << 16) | (ent[2] << 8) | ent[3];
    block[1] = (ent[4] << 24) | (ent[5] << 16) | (ent[6] << 8) | ent[7];
    block[2] = (ent[8] << 24) | (ent[9] << 16) | (ent[10] << 8) | ent[11];
    block[3] = (ent[12] << 24) | (ent[13] << 16) | (ent[14] << 8) | ent[15];
    block[4] = (ent[16] << 24) | (ent[17] << 16) | (ent[18] << 8) | ent[19];
    block[5] = (ent[20] << 24) | (ent[21] << 16) | (ent[22] << 8) | ent[23];
    block[6] = (ent[24] << 24) | (ent[25] << 16) | (ent[26] << 8) | ent[27];
    block[7] = (ent[28] << 24) | (ent[29] << 16) | (ent[30] << 8) | ent[31];
    block[8] = 0x80000000;  // Padding start (0x80 in big-endian)
    for(int i=9; i<14; i++) block[i] = 0;
    // Message length in bits: 32 * 8 = 256. Stored as two uint32s in big-endian.
    block[14] = 0;           // High 32 bits of bit count
    block[15] = 256;         // Low 32 bits of bit count
    sha256_transform_ultra(state, block);
    
    // Checksum is SHA256 over 32 bytes, compare first byte with entropy[32]
    if ((uint8_t)(state[0] >> 24) == ent[32]) {
        int idx = atomicAdd(candidate_count, 1);
        if (idx < 10000) candidates[idx] = variation;
    }
    if (threadIdx.x == 0) atomicAdd((unsigned long long*)tested_count, blockDim.x);
}

// --- Host Logic ---
unordered_map<string, int> word_to_idx_map;
int word_lengths[2048];
const char* ALPHABET = "rpshnaf39wBUDNEGHJKLM4PQRST7VWXYZ2bcdeCg65jkm8oFqi1tuvAxyz";

vector<uint8_t> base58_decode(const string& input) {
    static int map[256]; static bool init = false;
    if (!init) { memset(map, -1, sizeof(map)); for (int i = 0; i < 58; i++) map[(uint8_t)ALPHABET[i]] = i; init = true; }
    vector<uint8_t> bytes = {0};
    for (char c : input) {
        int value = map[(uint8_t)c]; if (value == -1) return {};
        u32 carry = value;
        for (size_t i = 0; i < bytes.size(); i++) { carry += (u32)bytes[i] * 58; bytes[i] = carry & 0xFF; carry >>= 8; }
        while (carry) { bytes.push_back(carry & 0xFF); carry >>= 8; }
    }
    int zero_count = 0; for (char c : input) { if (c == ALPHABET[0]) zero_count++; else break; }
    if (bytes.size() > 1 && bytes.back() == 0) bytes.pop_back();
    for (int i = 0; i < zero_count; i++) bytes.push_back(0);
    reverse(bytes.begin(), bytes.end()); return bytes;
}

void derive_account_id(const vector<int>& indices, uint8_t* out_id) {
    char mnemonic[512] = {0}; int offset = 0;
    for (int i = 0; i < 24; i++) {
        int len = word_lengths[indices[i]]; memcpy(mnemonic + offset, BIP39_WORDS[indices[i]], len);
        offset += len; if (i < 23) mnemonic[offset++] = ' ';
    }
    uint8_t seed[64]; PKCS5_PBKDF2_HMAC(mnemonic, offset, (const unsigned char*)"mnemonic", 8, 2048, EVP_sha512(), 64, seed);
    secp256k1_context* ctx = secp256k1_context_create(SECP256K1_CONTEXT_SIGN);
    uint8_t I[64]; HMAC(EVP_sha512(), "Bitcoin seed", 12, seed, 64, I, NULL);
    uint8_t priv[32], chain[32]; memcpy(priv, I, 32); memcpy(chain, I + 32, 32);
    u32 path[] = {0x80000000 | 44, 0x80000000 | 144, 0x80000000 | 0, 0, 0};
    for(int i=0; i<5; i++) {
        uint8_t data[37];
        if (path[i] >= 0x80000000) { data[0] = 0; memcpy(data+1, priv, 32); }
        else { 
            secp256k1_pubkey pk; 
            if(secp256k1_ec_pubkey_create(ctx, &pk, priv)) { 
                size_t slen = 33; 
                secp256k1_ec_pubkey_serialize(ctx, data, &slen, &pk, SECP256K1_EC_COMPRESSED); 
            } 
        }
        data[33] = path[i] >> 24; data[34] = path[i] >> 16; data[35] = path[i] >> 8; data[36] = path[i];
        HMAC(EVP_sha512(), chain, 32, data, 37, I, NULL);
        memcpy(chain, I + 32, 32); 
        int tweak_ret = secp256k1_ec_seckey_tweak_add(ctx, priv, I);
        (void)tweak_ret;
    }
    secp256k1_pubkey final_pk; 
    if(secp256k1_ec_pubkey_create(ctx, &final_pk, priv)) {
        uint8_t pub[33]; size_t slen = 33; secp256k1_ec_pubkey_serialize(ctx, pub, &slen, &final_pk, SECP256K1_EC_COMPRESSED);
        uint8_t sha[32]; SHA256(pub, 33, sha);
        unsigned int rlen; EVP_MD_CTX* rctx = EVP_MD_CTX_new();
        EVP_DigestInit_ex(rctx, EVP_ripemd160(), NULL); EVP_DigestUpdate(rctx, sha, 32); EVP_DigestFinal_ex(rctx, out_id, &rlen);
        EVP_MD_CTX_free(rctx);
    }
    secp256k1_context_destroy(ctx);
}

string account_id_to_address(const uint8_t* account_id) {
    vector<uint8_t> payload;
    payload.push_back(0x00);
    payload.insert(payload.end(), account_id, account_id + 20);
    uint8_t h1[32], h2[32];
    SHA256(payload.data(), payload.size(), h1);
    SHA256(h1, 32, h2);
    payload.insert(payload.end(), h2, h2 + 4);
    string b58;
    vector<uint8_t> digits(payload.size() * 138 / 100 + 1);
    size_t digitslen = 1;
    for(size_t i = 0; i < payload.size(); i++) {
        u32 carry = payload[i];
        for (size_t j = 0; j < digitslen; j++) {
            carry += (u32)digits[j] << 8;
            digits[j] = (uint8_t)(carry % 58);
            carry /= 58;
        }
        while (carry > 0) {
            digits[digitslen++] = (uint8_t)(carry % 58);
            carry /= 58;
        }
    }
    for (size_t i = 0; i < payload.size() && payload[i] == 0; i++) b58 += ALPHABET[0];
    for (int i = digitslen - 1; i >= 0; i--) b58 += ALPHABET[digits[i]];
    return b58;
}

// CPU-style entropy update - MUST match recovery.cpp exactly
inline void update_entropy_cpu(uint8_t* entropy, int word_pos, int word_idx) {
    int byte_idx = (word_pos * 11) / 8;
    int bit_offset = (word_pos * 11) % 8;
    
    // Load 3 bytes into a 32-bit register (big endian)
    uint32_t chunk = (entropy[byte_idx] << 16) | (entropy[byte_idx + 1] << 8) | entropy[byte_idx + 2];
    
    // Shift mask to the correct position within the 24 bits
    uint32_t mask = 0x7FF;
    uint32_t val = word_idx & 0x7FF;
    int shift = 24 - 11 - bit_offset;
    chunk &= ~(mask << shift);
    chunk |= (val << shift);
    
    entropy[byte_idx] = (chunk >> 16) & 0xFF;
    entropy[byte_idx + 1] = (chunk >> 8) & 0xFF;
    entropy[byte_idx + 2] = chunk & 0xFF;
}

int main(int argc, char** argv) {
    for (int i = 0; i < 2048; i++) { word_to_idx_map[BIP39_WORDS[i]] = i; word_lengths[i] = strlen(BIP39_WORDS[i]); }
    int deviceCount = 0; 
    if (hipGetDeviceCount(&deviceCount) != hipSuccess || deviceCount == 0) {
        cerr << "No HIP devices found." << endl;
        return 1;
    }
    hipDeviceProp_t prop; HIP_CHECK(hipGetDeviceProperties(&prop, 0));

    if (argc < 2) { 
        cout << "Usage: ./recovery_gpu <address> <word1> ... <x> ... " << endl; 
        return 1; 
    }
    uint8_t target_account_id[20]; vector<int> mnemonic_indices(24, 0); vector<int> x_positions;

    if (string(argv[1]) == "-t") {
        int num_missing = stoi(argv[2]); 
        // Random entropy for testing
        uint8_t ent[32]; RAND_bytes(ent, 32);
        uint8_t hash[32]; SHA256(ent, 32, hash);
        vector<uint8_t> bits; for (int i = 0; i < 32; i++) for (int j = 7; j >= 0; j--) bits.push_back((ent[i] >> j) & 1);
        for (int j = 7; j >= 0; j--) bits.push_back((hash[0] >> j) & 1);
        vector<int> full_indices(24); for (int i = 0; i < 24; i++) { int idx = 0; for (int j = 0; j < 11; j++) idx = (idx << 1) | bits[i * 11 + j]; full_indices[i] = idx; }
        
        cout << "--- TEST MODE ---" << endl;
        cout << "Full Mnemonic: ";
        for (int i = 0; i < 24; i++) cout << BIP39_WORDS[full_indices[i]] << " ";
        cout << endl;
        
        derive_account_id(full_indices, target_account_id);
        vector<int> pos(24); iota(pos.begin(), pos.end(), 0); random_device rd; mt19937 g(rd()); shuffle(pos.begin(), pos.end(), g);
        mnemonic_indices = full_indices;
        for(int i=0; i<num_missing; i++) { x_positions.push_back(pos[i]); mnemonic_indices[pos[i]] = 0; }
        sort(x_positions.begin(), x_positions.end());
        
        cout << "Obscured:      ";
        for (int i = 0; i < 24; i++) { bool missing = false; for (int xp : x_positions) if (xp == i) missing = true; if (missing) cout << "x "; else cout << BIP39_WORDS[full_indices[i]] << " "; }
        cout << endl << "-----------------" << endl;
    } else {
        vector<uint8_t> decoded = base58_decode(argv[1]); 
        if (decoded.size() < 25) { cout << "Invalid address" << endl; return 1; }
        memcpy(target_account_id, decoded.data() + 1, 20);
        for (int i = 0; i < 24; i++) {
            if (i + 2 >= argc) { cout << "Too few words provided" << endl; return 1;}
            string w = argv[i + 2]; if (w == "x") { x_positions.push_back(i); }
            else { 
                if(word_to_idx_map.find(w) == word_to_idx_map.end()) { cout << "Invalid word: " << w << endl; return 1;}
                mnemonic_indices[i] = word_to_idx_map[w]; 
            }
        }
    }

    // FIXED: Pack entropy using CPU's format (33 bytes, little-endian 3-byte chunks)
    uint8_t host_base_entropy[33] = {0};
    for (int i = 0; i < 24; i++) {
        update_entropy_cpu(host_base_entropy, i, mnemonic_indices[i]);
    }

    uint8_t *d_be; u64 *d_te, *d_cand; int *d_cc, *d_xp;
    HIP_CHECK(hipMalloc(&d_te, sizeof(u64)));     HIP_CHECK(hipMalloc(&d_cand, 50000 * sizeof(u64)));
    HIP_CHECK(hipMalloc(&d_cc, sizeof(int))); HIP_CHECK(hipMalloc(&d_be, 33));
    HIP_CHECK(hipMalloc(&d_xp, x_positions.size() * sizeof(int)));

    HIP_CHECK(hipMemset(d_te, 0, sizeof(u64)));
    HIP_CHECK(hipMemcpy(d_be, host_base_entropy, 33, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_xp, x_positions.data(), x_positions.size() * sizeof(int), hipMemcpyHostToDevice));

    cout << "Target: " << account_id_to_address(target_account_id) << endl;
    cout << "Missing: " << x_positions.size() << " words" << endl;
    cout << "GPU: " << prop.name << endl;
    cout << "Starting GPU Nitro Engine..." << endl;

    auto start_time = chrono::steady_clock::now();
    u64 total_v = 1; for (size_t i = 0; i < x_positions.size(); i++) total_v *= 2048;
    u64 batch_size = 8388608;
    int threads = 256;
    
    for (u64 v_start = 0; v_start < total_v; v_start += batch_size) {
        // Calculate actual blocks needed for this batch
        u64 this_batch = min(batch_size, total_v - v_start);
        int blocks = (this_batch + threads - 1) / threads;
        
        HIP_CHECK(hipMemset(d_cc, 0, sizeof(int)));
        filter_kernel_nitro<<<blocks, threads>>>( (int)x_positions.size(), d_xp, d_be, d_te, d_cand, d_cc, v_start);
        
        int h_cc = 0; HIP_CHECK(hipMemcpy(&h_cc, d_cc, sizeof(int), hipMemcpyDeviceToHost));
        if (h_cc > 0) {
            cout << "Checking " << h_cc << " candidates..." << flush;
            int copy_count = min(h_cc, 50000);
            vector<u64> h_cand(copy_count); HIP_CHECK(hipMemcpy(h_cand.data(), d_cand, copy_count * sizeof(u64), hipMemcpyDeviceToHost));
            
            for(u64 cand_v : h_cand) {
                if (cand_v >= total_v) continue;
                vector<int> t_idx = mnemonic_indices; u64 tv = cand_v;
                for(int i = 0; i < x_positions.size(); i++) {
                    t_idx[x_positions[i]] = tv & 0x7FF; tv >>= 11;
                }
                uint8_t res_id[20]; derive_account_id(t_idx, res_id);
                if (memcmp(res_id, target_account_id, 20) == 0) {
                    cout << endl << endl << "Match Found!" << endl; 
                    cout << "Mnemonic: ";
                    for (int i = 0; i < 24; i++) cout << BIP39_WORDS[t_idx[i]] << " ";
                    cout << endl; return 0;
                }
            }
        }
        auto now = chrono::steady_clock::now(); auto elap = chrono::duration_cast<chrono::milliseconds>(now - start_time).count();
        u64 h_te; HIP_CHECK(hipMemcpy(&h_te, d_te, sizeof(u64), hipMemcpyDeviceToHost));
        if (elap > 100) { cout << "\rTested: " << h_te << " (" << (h_te * 1000 / elap) << " /s)..." << flush; }
    }
    cout << endl << "Recovery complete. No match found." << endl;
    return 0;
}
