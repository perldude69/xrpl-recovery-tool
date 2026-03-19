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
#include <condition_variable>
#include <queue>
#include <openssl/evp.h>
#include <openssl/sha.h>
#include <openssl/rand.h>
#include <openssl/hmac.h>
#include <secp256k1.h>
#include "wordlist.h"
#include "recovery_gpu.h"

using namespace std;

// --- Global State ---
mutex cout_mtx;
atomic<bool> found(false);
atomic<uint64_t> tested(0);
atomic<int> active_threads(0);
unordered_map<string, int> word_to_idx_map;
int word_lengths[2048];

struct WorkerContext {
    secp256k1_context* secp_ctx;
    EVP_MD_CTX* ripemd_ctx;
    EVP_MD_CTX* sha256_ctx;

    WorkerContext() {
        secp_ctx = secp256k1_context_create(SECP256K1_CONTEXT_SIGN | SECP256K1_CONTEXT_VERIFY);
        ripemd_ctx = EVP_MD_CTX_new();
        sha256_ctx = EVP_MD_CTX_new();
    }

    ~WorkerContext() {
        if (secp_ctx) secp256k1_context_destroy(secp_ctx);
        if (ripemd_ctx) EVP_MD_CTX_free(ripemd_ctx);
        if (sha256_ctx) EVP_MD_CTX_free(sha256_ctx);
    }
};

struct HitBatch {
    vector<int> base_indices;
    vector<int> x_positions;
    vector<pair<int, int>> hits;
};

queue<HitBatch> work_queue;
mutex queue_mtx;
condition_variable queue_cv;
atomic<bool> producer_done(false);

// --- XRPL Address Utils (Base58) ---
const char* ALPHABET = "rpshnaf39wBUDNEGHJKLM4PQRST7VWXYZ2bcdeCg65jkm8oFqi1tuvAxyz";

vector<uint8_t> base58_decode(const string& input) {
    static int map[256];
    static bool init = false;
    if (!init) {
        memset(map, -1, sizeof(map));
        for (int i = 0; i < 58; i++) map[(uint8_t)ALPHABET[i]] = i;
        init = true;
    }
    vector<uint8_t> bytes = {0};
    for (char c : input) {
        int value = map[(uint8_t)c];
        if (value == -1) return {}; 
        uint32_t carry = value;
        for (size_t i = 0; i < bytes.size(); i++) {
            carry += (uint32_t)bytes[i] * 58;
            bytes[i] = carry & 0xFF;
            carry >>= 8;
        }
        while (carry) {
            bytes.push_back(carry & 0xFF);
            carry >>= 8;
        }
    }
    int zero_count = 0;
    for (char c : input) {
        if (c == ALPHABET[0]) zero_count++;
        else break;
    }
    if (bytes.size() > 1 && bytes.back() == 0) bytes.pop_back();
    for (int i = 0; i < zero_count; i++) bytes.push_back(0);
    reverse(bytes.begin(), bytes.end());
    return bytes;
}

struct ExtendedKey {
    uint8_t priv_key[32];
    uint8_t chain_code[32];
};

bool hmac_sha512(const uint8_t* key, size_t key_len, const uint8_t* data, size_t data_len, uint8_t* out) {
    unsigned int len = 64;
    return HMAC(EVP_sha512(), key, key_len, data, data_len, out, &len) != NULL;
}

bool get_public_key_reused(const uint8_t* priv_key, uint8_t* pub_key_out, WorkerContext& ctx) {
    secp256k1_pubkey pubkey;
    if (!secp256k1_ec_pubkey_create(ctx.secp_ctx, &pubkey, priv_key)) return false;
    size_t len = 33;
    secp256k1_ec_pubkey_serialize(ctx.secp_ctx, pub_key_out, &len, &pubkey, SECP256K1_EC_COMPRESSED);
    return len == 33;
}

bool derive_child_reused(const ExtendedKey& parent, uint32_t index, ExtendedKey& child, WorkerContext& ctx) {
    uint8_t data[37];
    size_t data_len = 0;
    if (index >= 0x80000000) {
        data[0] = 0x00;
        memcpy(data + 1, parent.priv_key, 32);
        data_len = 33;
    } else {
        get_public_key_reused(parent.priv_key, data, ctx);
        data_len = 33;
    }
    data[data_len++] = (index >> 24) & 0xFF;
    data[data_len++] = (index >> 16) & 0xFF;
    data[data_len++] = (index >> 8) & 0xFF;
    data[data_len++] = index & 0xFF;
    uint8_t I[64];
    hmac_sha512(parent.chain_code, 32, data, data_len, I);
    memcpy(child.priv_key, parent.priv_key, 32);
    if (!secp256k1_ec_seckey_tweak_add(ctx.secp_ctx, child.priv_key, I)) return false;
    memcpy(child.chain_code, I + 32, 32);
    return true;
}

void derive_account_id(const vector<int>& indices, uint8_t* out_id, WorkerContext& ctx) {
    char mnemonic[512];
    int offset = 0;
    for (int i = 0; i < 24; i++) {
        int idx = indices[i];
        int len = word_lengths[idx];
        memcpy(mnemonic + offset, BIP39_WORDS[idx], len);
        offset += len;
        if (i < 23) mnemonic[offset++] = ' ';
    }
    uint8_t seed[64];
    PKCS5_PBKDF2_HMAC(mnemonic, offset, (const unsigned char*)"mnemonic", 8, 2048, EVP_sha512(), 64, seed);
    ExtendedKey master;
    uint8_t I[64];
    hmac_sha512((uint8_t*)"Bitcoin seed", 12, seed, 64, I);
    memcpy(master.priv_key, I, 32);
    memcpy(master.chain_code, I + 32, 32);
    ExtendedKey m44h, m144h, m0h, m0;
    derive_child_reused(master, 0x80000000 | 44, m44h, ctx);
    derive_child_reused(m44h, 0x80000000 | 144, m144h, ctx);
    derive_child_reused(m144h, 0x80000000 | 0, m0h, ctx);
    derive_child_reused(m0h, 0, m0, ctx);
    derive_child_reused(m0, 0, master, ctx);
    uint8_t pub[33];
    get_public_key_reused(master.priv_key, pub, ctx);
    uint8_t sha[SHA256_DIGEST_LENGTH];
    SHA256(pub, 33, sha);
    unsigned int len;
    EVP_DigestInit_ex(ctx.ripemd_ctx, EVP_ripemd160(), NULL);
    EVP_DigestUpdate(ctx.ripemd_ctx, sha, SHA256_DIGEST_LENGTH);
    EVP_DigestFinal_ex(ctx.ripemd_ctx, out_id, &len);
}

void verifier_thread(const uint8_t* target_id) {
    WorkerContext ctx;
    while (true) {
        HitBatch batch;
        {
            unique_lock<mutex> lock(queue_mtx);
            queue_cv.wait(lock, []{ return !work_queue.empty() || producer_done || found; });
            if (found || (producer_done && work_queue.empty())) return;
            batch = std::move(work_queue.front());
            work_queue.pop();
            queue_cv.notify_all(); // For back-pressure
        }
        for (auto& hit : batch.hits) {
            if (found) break;
            vector<int> local_indices = batch.base_indices;
            int n = batch.x_positions.size();
            local_indices[batch.x_positions[n-1]] = hit.second;
            if (n > 1) local_indices[batch.x_positions[n-2]] = hit.first;
            uint8_t current_id[20];
            derive_account_id(local_indices, current_id, ctx);
            if (memcmp(current_id, target_id, 20) == 0) {
                lock_guard<mutex> lock(cout_mtx);
                if (!found) {
                    cout << "\nMatch Found!" << endl;
                    cout << "Mnemonic: ";
                    for (int k = 0; k < 24; k++) cout << BIP39_WORDS[local_indices[k]] << (k == 23 ? "" : " ");
                    cout << endl;
                    found = true;
                    queue_cv.notify_all();
                }
                return;
            }
        }
    }
}

// --- BIP39 Fast Checksum ---
struct WordBitPos {
    int byte_idx;
    int bit_offset;
};
WordBitPos bit_positions[24];

void precompute_bit_positions() {
    for (int i = 0; i < 24; i++) {
        bit_positions[i].byte_idx = (i * 11) / 8;
        bit_positions[i].bit_offset = (i * 11) % 8;
    }
}

void update_entropy(uint8_t* entropy, int word_pos, int word_idx) {
    int byte_idx = bit_positions[word_pos].byte_idx;
    int bit_offset = bit_positions[word_pos].bit_offset;
    uint32_t mask = 0x7FF;
    uint32_t val = word_idx & 0x7FF;
    uint32_t chunk = (entropy[byte_idx] << 16) | (entropy[byte_idx + 1] << 8) | entropy[byte_idx + 2];
    int shift = 24 - 11 - bit_offset;
    chunk &= ~(mask << shift);
    chunk |= (val << shift);
    entropy[byte_idx] = (chunk >> 16) & 0xFF;
    entropy[byte_idx + 1] = (chunk >> 8) & 0xFF;
    entropy[byte_idx + 2] = chunk & 0xFF;
}

bool check_checksum_fast(uint8_t* entropy, EVP_MD_CTX* sha256_ctx) {
    uint8_t hash[SHA256_DIGEST_LENGTH];
    unsigned int hash_len;
    EVP_DigestInit_ex(sha256_ctx, EVP_sha256(), NULL);
    EVP_DigestUpdate(sha256_ctx, entropy, 32);
    EVP_DigestFinal_ex(sha256_ctx, hash, &hash_len);
    return entropy[32] == hash[0];
}

void brute_force_recursive(vector<int>& local_indices, const vector<int>& x_positions, int x_idx, const uint8_t* target_id, uint8_t* local_entropy, WorkerContext& ctx) {
    if (found) return;
    if (x_idx == (int)x_positions.size()) {
        if (check_checksum_fast(local_entropy, ctx.sha256_ctx)) {
            uint8_t current_id[20];
            derive_account_id(local_indices, current_id, ctx);
            if (memcmp(current_id, target_id, 20) == 0) {
                lock_guard<mutex> lock(cout_mtx);
                if (!found) {
                    cout << "\nMatch Found!" << endl;
                    cout << "Mnemonic: ";
                    for (int i = 0; i < 24; i++) cout << BIP39_WORDS[local_indices[i]] << (i == 23 ? "" : " ");
                    cout << endl;
                    found = true;
                }
            }
        }
        tested++;
        return;
    }
    int pos = x_positions[x_idx];
    int byte_idx = bit_positions[pos].byte_idx;
    uint8_t saved_bytes[3];
    memcpy(saved_bytes, local_entropy + byte_idx, 3);
    for (int i = 0; i < 2048; i++) {
        if (found) return;
        local_indices[pos] = i;
        update_entropy(local_entropy, pos, i);
        brute_force_recursive(local_indices, x_positions, x_idx + 1, target_id, local_entropy, ctx);
        memcpy(local_entropy + byte_idx, saved_bytes, 3);
    }
}

void brute_force_gpu_recursive(vector<int>& local_indices, const vector<int>& x_positions, int x_idx, const uint8_t* target_id, uint8_t* local_entropy) {
    if (found) return;
    int remaining = x_positions.size() - x_idx;
    if (remaining <= 2) {
        WordPlug p1 = { x_positions[x_idx], bit_positions[x_positions[x_idx]].byte_idx, bit_positions[x_positions[x_idx]].bit_offset };
        WordPlug p2 = { 0, 0, 0 };
        if (remaining > 1) p2 = { x_positions[x_idx+1], bit_positions[x_positions[x_idx+1]].byte_idx, bit_positions[x_positions[x_idx+1]].bit_offset };
        auto hits = brute_force_gpu_chunk(local_entropy, p1, p2, (remaining == 1));
        if (!hits.empty()) {
            unique_lock<mutex> lock(queue_mtx);
            queue_cv.wait(lock, []{ return work_queue.size() < 5000 || found; });
            if (found) return;
            work_queue.push({local_indices, x_positions, std::move(hits)});
            queue_cv.notify_all();
        }
        tested += (remaining == 1 ? 2048 : 4194304);
        return;
    }
    int pos = x_positions[x_idx];
    int byte_idx = bit_positions[pos].byte_idx;
    uint8_t saved_bytes[3];
    memcpy(saved_bytes, local_entropy + byte_idx, 3);
    for (int i = 0; i < 2048; i++) {
        if (found) return;
        local_indices[pos] = i;
        update_entropy(local_entropy, pos, i);
        brute_force_gpu_recursive(local_indices, x_positions, x_idx + 1, target_id, local_entropy);
        memcpy(local_entropy + byte_idx, saved_bytes, 3);
    }
}

void print_usage(const char* prog) {
    cerr << "XRPL 24-Word Mnemonic Recovery Tool (Optimized)" << endl;
    cerr << "-----------------------------------------------" << endl;
    cerr << "Usage: " << prog << " [options] <address> <word1> <word2> ... <word24>" << endl;
    cerr << "Options:" << endl;
    cerr << "  -g, --gpu          Use AMD GPU (ROCm) for recovery" << endl;
    cerr << "  -t, --test <num>   Simulate recovery with <num> missing words" << endl;
}

int main(int argc, char** argv) {
    bool use_gpu = false;
    int arg_offset = 1;
    if (argc < 2) { print_usage(argv[0]); return 1; }
    string first_arg = argv[1];
    if (first_arg == "-g" || first_arg == "--gpu") {
        use_gpu = true; arg_offset++;
        if (argc < arg_offset + 1) { print_usage(argv[0]); return 1; }
    }
    precompute_bit_positions();
    for (int i = 0; i < 2048; i++) {
        word_to_idx_map[BIP39_WORDS[i]] = i;
        word_lengths[i] = strlen(BIP39_WORDS[i]);
    }
    uint8_t target_account_id[20];
    vector<int> mnemonic_indices(24, 0);
    vector<int> x_positions;
    string cmd_arg = argv[arg_offset];
    if (cmd_arg == "-t" || cmd_arg == "--test") {
        if (argc < arg_offset + 2) { cerr << "Specify number of missing words." << endl; return 1; }
        int num_missing = stoi(argv[arg_offset + 1]);
        uint8_t test_entropy[32]; RAND_bytes(test_entropy, 32);
        uint8_t hash[SHA256_DIGEST_LENGTH]; SHA256(test_entropy, 32, hash);
        vector<uint8_t> bits;
        for (int i = 0; i < 32; i++) for (int j = 7; j >= 0; j--) bits.push_back((test_entropy[i] >> j) & 1);
        for (int j = 7; j >= 0; j--) bits.push_back((hash[0] >> j) & 1);
        vector<int> full_indices;
        for (int i = 0; i < 24; i++) {
            int idx = 0;
            for (int j = 0; j < 11; j++) idx = (idx << 1) | bits[i * 11 + j];
            full_indices.push_back(idx);
        }
        WorkerContext ctx;
        derive_account_id(full_indices, target_account_id, ctx);
        cout << "--- TEST MODE ---" << endl;
        cout << "Test Target ID: ";
        for(int i=0; i<20; i++) printf("%02x", target_account_id[i]);
        cout << endl;
        mnemonic_indices = full_indices;
        vector<int> pos(24); iota(pos.begin(), pos.end(), 0);
        random_device rd; mt19937 g(rd()); shuffle(pos.begin(), pos.end(), g);
        for (int i = 0; i < num_missing; i++) {
            x_positions.push_back(pos[i]);
            mnemonic_indices[pos[i]] = 0;
        }
        sort(x_positions.begin(), x_positions.end());
        cout << "Obscured:      ";
        for (int i = 0; i < 24; i++) {
            bool missing = false;
            for (int xp : x_positions) if (xp == i) missing = true;
            if (missing) cout << "x "; else cout << BIP39_WORDS[mnemonic_indices[i]] << " ";
        }
        cout << endl << "-----------------" << endl;
    } else {
        if (argc != arg_offset + 25) {
            if (argc > arg_offset + 25) cerr << "Error: Too many arguments (" << argc << "). Note that '*' is a shell wildcard; use 'x' or quote '*' as '*'.\n" << endl;
            print_usage(argv[0]); return 1;
        }
        string target_address = argv[arg_offset];
        vector<uint8_t> decoded = base58_decode(target_address);
        if (decoded.size() < 25) { cerr << "Invalid XRPL address." << endl; return 1; }
        memcpy(target_account_id, decoded.data() + 1, 20);
        for (int i = 0; i < 24; i++) {
            string w = argv[arg_offset + i + 1];
            if (w == "x" || w == "*") {
                x_positions.push_back(i); mnemonic_indices[i] = 0;
            } else {
                if (word_to_idx_map.find(w) == word_to_idx_map.end()) { cerr << "Unknown word: " << w << endl; return 1; }
                mnemonic_indices[i] = word_to_idx_map[w];
            }
        }
    }
    if (use_gpu) {
        if (x_positions.empty()) return 0;
        uint8_t base_ent[64]; memset(base_ent, 0, sizeof(base_ent));
        for (int i = 0; i < 24; i++) update_entropy(base_ent, i, mnemonic_indices[i]);
        auto start_time = chrono::steady_clock::now();
        unsigned int num_verifiers = thread::hardware_concurrency();
        vector<thread> verifiers;
        for(unsigned int i=0; i<num_verifiers; i++) verifiers.emplace_back(verifier_thread, target_account_id);
        thread monitor([&]() {
            while (!found && !producer_done) {
                this_thread::sleep_for(chrono::seconds(1));
                auto now = chrono::steady_clock::now();
                auto elapsed = chrono::duration_cast<chrono::seconds>(now - start_time).count();
                if (elapsed > 0) {
                    lock_guard<mutex> lock(cout_mtx);
                    cout << "\rTested: " << tested.load() << " (" << tested.load() / elapsed << "/s) | Queue: " << work_queue.size() << " batches... " << flush;
                }
            }
        });
        brute_force_gpu_recursive(mnemonic_indices, x_positions, 0, target_account_id, base_ent);
        producer_done = true; queue_cv.notify_all();
        for(auto& v : verifiers) if(v.joinable()) v.join();
        if (monitor.joinable()) monitor.join();
        return 0;
    }
    uint8_t base_entropy[64]; memset(base_entropy, 0, sizeof(base_entropy));
    for (int i = 0; i < 24; i++) update_entropy(base_entropy, i, mnemonic_indices[i]);
    auto start_time = chrono::steady_clock::now();
    unsigned int num_threads = thread::hardware_concurrency();
    vector<thread> workers;
    int first_x_pos = x_positions.empty() ? -1 : x_positions[0];
    vector<int> remaining_x = x_positions.empty() ? vector<int>() : vector<int>(x_positions.begin() + 1, x_positions.end());
    if (x_positions.empty()) {
        WorkerContext ctx; uint8_t current_id[20];
        if (check_checksum_fast(base_entropy, ctx.sha256_ctx)) {
            derive_account_id(mnemonic_indices, current_id, ctx);
            if (memcmp(current_id, target_account_id, 20) == 0) { cout << "Match Found!" << endl; return 0; }
        }
        cout << "No match." << endl; return 1;
    }
    for (unsigned int t = 0; t < num_threads; t++) {
        active_threads++;
        workers.emplace_back([&, t, num_threads, first_x_pos, remaining_x, target_account_id, base_entropy]() {
            WorkerContext ctx; vector<int> local_indices = mnemonic_indices;
            uint8_t local_entropy[64]; memcpy(local_entropy, base_entropy, 64);
            for (int i = t; i < 2048; i += num_threads) {
                if (found) break;
                local_indices[first_x_pos] = i; update_entropy(local_entropy, first_x_pos, i);
                if (remaining_x.empty()) {
                    if (check_checksum_fast(local_entropy, ctx.sha256_ctx)) {
                        uint8_t current_id[20]; derive_account_id(local_indices, current_id, ctx);
                        if (memcmp(current_id, target_account_id, 20) == 0) {
                            lock_guard<mutex> lock(cout_mtx);
                            if (!found) {
                                cout << "\nMatch Found!\nMnemonic: ";
                                for (int k = 0; k < 24; k++) cout << BIP39_WORDS[local_indices[k]] << (k == 23 ? "" : " ");
                                cout << endl; found = true;
                            }
                        }
                    }
                    tested++;
                } else {
                    brute_force_recursive(local_indices, remaining_x, 0, target_account_id, local_entropy, ctx);
                }
            }
            active_threads--;
        });
    }
    while (active_threads > 0 && !found) {
        this_thread::sleep_for(chrono::seconds(1));
        auto now = chrono::steady_clock::now();
        auto elapsed = chrono::duration_cast<chrono::seconds>(now - start_time).count();
        if (elapsed > 0) {
            lock_guard<mutex> lock(cout_mtx);
            cout << "\rTested: " << tested.load() << " (" << tested.load() / elapsed << "/s)..." << flush;
        }
    }
    for (auto& t : workers) if (t.joinable()) t.join();
    return 0;
}
