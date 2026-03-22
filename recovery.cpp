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
#include <numeric>
#include <unordered_map>
#include <condition_variable>
#include <queue>
#include <functional>
#include <openssl/evp.h>
#include <openssl/sha.h>
#include <openssl/rand.h>
#include <openssl/hmac.h>
#include <secp256k1.h>
#include "wordlist.h"
#include "recovery_gpu.h"

using namespace std;

// --- Global State & Structs ---
mutex cout_mtx;
atomic<bool> found(false);
atomic<uint64_t> tested(0);
atomic<uint64_t> gpu_pbkdf2_count(0);
atomic<uint64_t> cpu_pbkdf2_count(0);
atomic<uint64_t> ecc_checked_count(0);
atomic<uint64_t> total_hits_found(0);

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

struct RawHit { vector<int> base_indices; pair<int, int> hit; };
struct HitBatch { vector<int> base_indices; vector<int> x_positions; vector<GpuHit> hits; };

queue<RawHit> raw_hit_queue;
queue<HitBatch> work_queue;
mutex queue_mtx;
condition_variable queue_cv;
atomic<bool> producer_done(false);
atomic<bool> entropy_done(false);

// --- Utils ---
const char* ALPHABET = "rpshnaf39wBUDNEGHJKLM4PQRST7VWXYZ2bcdeCg65jkm8oFqi1tuvAxyz";

string hex_str(const uint8_t* data, size_t len) {
    stringstream ss;
    for(size_t i=0; i<len; i++) ss << hex << setw(2) << setfill('0') << (int)data[i];
    return ss.str();
}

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

struct ExtendedKey { uint8_t priv_key[32]; uint8_t chain_code[32]; };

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
    if (index >= 0x80000000) { data[0] = 0x00; memcpy(data + 1, parent.priv_key, 32); data_len = 33; }
    else { get_public_key_reused(parent.priv_key, data, ctx); data_len = 33; }
    data[data_len++] = (index >> 24) & 0xFF; data[data_len++] = (index >> 16) & 0xFF;
    data[data_len++] = (index >> 8) & 0xFF; data[data_len++] = index & 0xFF;
    uint8_t I[64]; hmac_sha512(parent.chain_code, 32, data, data_len, I);
    memcpy(child.priv_key, parent.priv_key, 32);
    if (!secp256k1_ec_seckey_tweak_add(ctx.secp_ctx, child.priv_key, I)) return false;
    memcpy(child.chain_code, I + 32, 32);
    return true;
}

void derive_account_id(const vector<int>& indices, uint8_t* out_id, WorkerContext& ctx) {
    char mnemonic[512]; int offset = 0;
    for (int i = 0; i < 24; i++) {
        int idx = indices[i]; int len = word_lengths[idx];
        memcpy(mnemonic + offset, BIP39_WORDS[idx], len);
        offset += len; if (i < 23) mnemonic[offset++] = ' ';
    }
    uint8_t seed[64];
    PKCS5_PBKDF2_HMAC(mnemonic, offset, (const unsigned char*)"mnemonic", 8, 2048, EVP_sha512(), 64, seed);
    ExtendedKey master; uint8_t I[64]; hmac_sha512((uint8_t*)"Bitcoin seed", 12, seed, 64, I);
    memcpy(master.priv_key, I, 32); memcpy(master.chain_code, I + 32, 32);
    ExtendedKey m44h, m144h, m0h, m0;
    derive_child_reused(master, 0x80000000 | 44, m44h, ctx);
    derive_child_reused(m44h, 0x80000000 | 144, m144h, ctx);
    derive_child_reused(m144h, 0x80000000 | 0, m0h, ctx);
    derive_child_reused(m0h, 0, m0, ctx);
    derive_child_reused(m0, 0, master, ctx);
    uint8_t pub[33]; get_public_key_reused(master.priv_key, pub, ctx);
    uint8_t sha[32]; SHA256(pub, 33, sha);
    unsigned int len; EVP_DigestInit_ex(ctx.ripemd_ctx, EVP_ripemd160(), NULL);
    EVP_DigestUpdate(ctx.ripemd_ctx, sha, 32); EVP_DigestFinal_ex(ctx.ripemd_ctx, out_id, &len);
}

void perform_final_ecc_check(const uint8_t* seed, const vector<int>& indices, const uint8_t* target_id, WorkerContext& ctx) {
    ExtendedKey master; uint8_t I[64]; hmac_sha512((uint8_t*)"Bitcoin seed", 12, seed, 64, I);
    memcpy(master.priv_key, I, 32); memcpy(master.chain_code, I + 32, 32);
    ExtendedKey m44h, m144h, m0h, m0;
    derive_child_reused(master, 0x80000000 | 44, m44h, ctx);
    derive_child_reused(m44h, 0x80000000 | 144, m144h, ctx);
    derive_child_reused(m144h, 0x80000000 | 0, m0h, ctx);
    derive_child_reused(m0h, 0, m0, ctx);
    derive_child_reused(m0, 0, master, ctx);
    uint8_t pub[33]; get_public_key_reused(master.priv_key, pub, ctx);
    uint8_t sha[32]; SHA256(pub, 33, sha);
    unsigned int rlen; uint8_t current_id[20];
    EVP_DigestInit_ex(ctx.ripemd_ctx, EVP_ripemd160(), NULL);
    EVP_DigestUpdate(ctx.ripemd_ctx, sha, 32); EVP_DigestFinal_ex(ctx.ripemd_ctx, current_id, &rlen);
    ecc_checked_count++;
    if (memcmp(current_id, target_id, 20) == 0) {
        lock_guard<mutex> lock(cout_mtx);
        if (!found) {
            cout << "\n\n*** MATCH FOUND! ***" << endl;
            cout << "Mnemonic: ";
            for (int k = 0; k < 24; k++) cout << BIP39_WORDS[indices[k]] << (k == 23 ? "" : " ");
            cout << "\nSeed: " << hex_str(seed, 64) << "\nAccountID: " << hex_str(current_id, 20) << endl;
            found = true; queue_cv.notify_all();
        }
    }
}

void hybrid_worker_thread(const uint8_t* target_id, const vector<int>& x_positions) {
    WorkerContext ctx;
    while (true) {
        HitBatch batch; RawHit cpu_hit;
        bool have_batch = false, have_cpu_hit = false;
        {
            unique_lock<mutex> lock(queue_mtx);
            queue_cv.wait(lock, []{ return !work_queue.empty() || !raw_hit_queue.empty() || producer_done || found; });
            if (found || (producer_done && work_queue.empty() && raw_hit_queue.empty())) return;
            if (!work_queue.empty()) { batch = std::move(work_queue.front()); work_queue.pop(); have_batch = true; }
            else if (!raw_hit_queue.empty()) { cpu_hit = std::move(raw_hit_queue.front()); raw_hit_queue.pop(); have_cpu_hit = true; }
        }
        if (have_batch) {
            for (const auto& hit : batch.hits) {
                if (found) break;
                vector<int> local_indices = batch.base_indices;
                int plugged = 0;
                for(int pos : batch.x_positions) {
                    if (local_indices[pos] == 0) {
                        if (plugged == 0) { local_indices[pos] = hit.idx1; plugged++; }
                        else if (plugged == 1) { local_indices[pos] = hit.idx2; plugged++; }
                    }
                }
                perform_final_ecc_check(hit.seed, local_indices, target_id, ctx);
            }
        } else if (have_cpu_hit) {
            vector<int> local_indices = cpu_hit.base_indices;
            int plugged = 0;
            for(int pos : x_positions) {
                if (local_indices[pos] == 0) {
                    if (plugged == 0) { local_indices[pos] = cpu_hit.hit.first; plugged++; }
                    else if (plugged == 1) { local_indices[pos] = cpu_hit.hit.second; plugged++; }
                }
            }
            char mnemonic[512]; int offset = 0;
            for (int i = 0; i < 24; i++) {
                int idx = local_indices[i]; int len = word_lengths[idx];
                memcpy(mnemonic + offset, BIP39_WORDS[idx], len);
                offset += len; if (i < 23) mnemonic[offset++] = ' ';
            }
            uint8_t seed[64];
            PKCS5_PBKDF2_HMAC(mnemonic, offset, (const unsigned char*)"mnemonic", 8, 2048, EVP_sha512(), 64, seed);
            cpu_pbkdf2_count++;
            perform_final_ecc_check(seed, local_indices, target_id, ctx);
        }
    }
}

struct WordBitPos { int byte_idx; int bit_offset; };
WordBitPos bit_positions[24];
void precompute_bit_positions() { for (int i = 0; i < 24; i++) bit_positions[i] = {(i*11)/8, (i*11)%8}; }
void update_entropy(uint8_t* entropy, int word_pos, int word_idx) {
    int byte_idx = bit_positions[word_pos].byte_idx;
    int bit_offset = bit_positions[word_pos].bit_offset;
    uint32_t val = word_idx & 0x7FF;
    uint32_t chunk = (entropy[byte_idx] << 16) | (entropy[byte_idx + 1] << 8) | entropy[byte_idx + 2];
    int shift = 24 - 11 - bit_offset;
    chunk &= ~(0x7FF << shift); chunk |= (val << shift);
    entropy[byte_idx] = (chunk >> 16) & 0xFF; entropy[byte_idx+1] = (chunk >> 8) & 0xFF; entropy[byte_idx+2] = chunk & 0xFF;
}

vector<RawHit> all_raw_hits; 

void brute_force_gpu_pipelined(vector<int>& local_indices, const vector<int>& x_positions) {
    auto handle_res = [&](vector<GpuFilterResult> res_list) {
        for(auto& res : res_list) {
            for(auto& h : res.hits) { all_raw_hits.push_back({res.base_indices, h}); total_hits_found++; }
        }
    };
    function<void(vector<int>&, int)> recurse = [&](vector<int>& indices, int x_idx) {
        if (found) return;
        int remaining = x_positions.size() - x_idx;
        if (remaining <= 2) {
            uint8_t base_entropy[33] = {0};
            for(int i=0; i<24; i++) if(indices[i] != 0 || i == x_positions[0]) update_entropy(base_entropy, i, indices[i]);
            WordPlug p1 = { x_positions[x_idx], bit_positions[x_positions[x_idx]].byte_idx, bit_positions[x_positions[x_idx]].bit_offset };
            WordPlug p2 = { 0, 0, 0 };
            if (remaining > 1) p2 = { x_positions[x_idx+1], bit_positions[x_positions[x_idx+1]].byte_idx, bit_positions[x_positions[x_idx+1]].bit_offset };
            handle_res(brute_force_gpu_async(base_entropy, indices, p1, p2, (remaining == 1)));
            tested += (remaining == 1 ? 2048 : 4194304);
            return;
        }
        int pos = x_positions[x_idx];
        for (int i = 0; i < 2048; i++) {
            indices[pos] = i; recurse(indices, x_idx + 1);
            if (found) break;
        }
    };
    recurse(local_indices, 0);
    handle_res(brute_force_gpu_async(nullptr, {}, {0,0,0}, {0,0,0}, false, true));
    entropy_done = true;
}

int main(int argc, char** argv) {
    bool use_gpu = false; int arg_offset = 1;
    if (argc < 2) return 1;
    if (string(argv[1]) == "-g" || string(argv[1]) == "--gpu") { use_gpu = true; arg_offset++; }
    precompute_bit_positions();
    for (int i = 0; i < 2048; i++) { word_to_idx_map[BIP39_WORDS[i]] = i; word_lengths[i] = strlen(BIP39_WORDS[i]); }
    uint8_t target_id[20]; vector<int> mnemonic_indices(24, 0); vector<int> x_positions;
    if (string(argv[arg_offset]) == "-t") {
        int num_missing = stoi(argv[arg_offset+1]);
        uint8_t test_entropy[32]; RAND_bytes(test_entropy, 32);
        uint8_t hash[32]; SHA256(test_entropy, 32, hash);
        vector<uint8_t> bits;
        for(int i=0; i<32; i++) for(int j=7; j>=0; j--) bits.push_back((test_entropy[i] >> j) & 1);
        for(int j=7; j>=0; j--) bits.push_back((hash[0] >> j) & 1);
        vector<int> full_indices;
        for(int i=0; i<24; i++) { int idx=0; for(int j=0; j<11; j++) idx=(idx<<1)|bits[i*11+j]; full_indices.push_back(idx); }
        WorkerContext ctx; derive_account_id(full_indices, target_id, ctx);
        mnemonic_indices = full_indices;
        vector<int> pos(24); iota(pos.begin(), pos.end(), 0);
        shuffle(pos.begin(), pos.end(), mt19937{random_device{}()});
        for(int i=0; i<num_missing; i++) { x_positions.push_back(pos[i]); mnemonic_indices[pos[i]] = 0; }
        sort(x_positions.begin(), x_positions.end());
    } else {
        vector<uint8_t> decoded = base58_decode(argv[arg_offset]);
        memcpy(target_id, decoded.data() + 1, 20);
        for(int i=0; i<24; i++) {
            string w = argv[arg_offset+1+i];
            if(w == "x") { x_positions.push_back(i); mnemonic_indices[i] = 0; }
            else mnemonic_indices[i] = word_to_idx_map[w];
        }
    }
    auto start_time = chrono::steady_clock::now();
    if (use_gpu) {
        thread monitor([&](){
            auto p2_start = start_time; bool p2_started = false;
            while(!found && !producer_done) {
                this_thread::sleep_for(chrono::seconds(1));
                if (!entropy_done) {
                    auto elapsed = chrono::duration_cast<chrono::seconds>(chrono::steady_clock::now() - start_time).count();
                    if (elapsed > 0) cout << "\rEntropy Search: " << tested.load() << " (" << tested.load() / elapsed << "/s)... " << flush;
                } else {
                    if (!p2_started) { cout << "\nStarting Hybrid Phase..." << endl; p2_start = chrono::steady_clock::now(); p2_started = true; }
                    auto elapsed = chrono::duration_cast<chrono::seconds>(chrono::steady_clock::now() - p2_start).count();
                    if (elapsed > 0) {
                        uint64_t g_c = gpu_pbkdf2_count.load(), c_c = cpu_pbkdf2_count.load(), e_c = ecc_checked_count.load();
                        size_t r_q = 0, w_q = 0; { lock_guard<mutex> lock(queue_mtx); r_q = raw_hit_queue.size(); w_q = work_queue.size(); }
                        cout << "\r[PBKDF2] GPU: " << g_c << " (" << g_c/elapsed << "/s) | CPU: " << c_c << " (" << c_c/elapsed << "/s) | [ECC] " << e_c << " | Q: " << r_q << "/" << w_q << flush;
                    }
                }
            }
        });
        
        brute_force_gpu_pipelined(mnemonic_indices, x_positions);
        for(auto& rh : all_raw_hits) raw_hit_queue.push(std::move(rh));
        all_raw_hits.clear();

        thread gpu_dispatcher([&](){
            while(!raw_hit_queue.empty() && !found) {
                vector<pair<int, int>> hits_batch; vector<int*> base_ptrs; 
                vector<vector<int>> storage; storage.reserve(262144); 
                {
                    unique_lock<mutex> lock(queue_mtx); if (raw_hit_queue.empty()) break;
                    size_t count = 0;
                    while(!raw_hit_queue.empty() && count < 262144) {
                        RawHit item = std::move(raw_hit_queue.front()); raw_hit_queue.pop();
                        hits_batch.push_back(item.hit); storage.push_back(std::move(item.base_indices));
                        count++;
                    }
                }
                for(auto& v : storage) base_ptrs.push_back(v.data());
                if (!hits_batch.empty()) {
                    vector<GpuHit> res; pbkdf2_gpu_batch(hits_batch, base_ptrs, x_positions, res);
                    gpu_pbkdf2_count += res.size();
                    unique_lock<mutex> lock(queue_mtx);
                    unordered_map<const int*, HitBatch> grouped;
                    for(size_t j=0; j<res.size(); j++) {
                        const int* bptr = storage[j].data();
                        if(grouped.find(bptr) == grouped.end()) grouped[bptr] = {storage[j], x_positions, {}};
                        grouped[bptr].hits.push_back(res[j]);
                    }
                    for(auto& p : grouped) work_queue.push(std::move(p.second));
                    queue_cv.notify_all();
                }
            }
        });

        int n_cpus = thread::hardware_concurrency(); vector<thread> workers;
        for(int i=0; i < n_cpus; i++) workers.emplace_back(hybrid_worker_thread, target_id, x_positions);

        if(gpu_dispatcher.joinable()) gpu_dispatcher.join();
        producer_done = true; queue_cv.notify_all();
        for(auto& v : workers) if(v.joinable()) v.join();
        if(monitor.joinable()) monitor.join();
        if(!found) cout << "\nSearch Complete. No match found." << endl;
    }
    return 0;
}
