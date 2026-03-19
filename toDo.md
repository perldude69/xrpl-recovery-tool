# XRPL Recovery Tool: Performance Roadmap

## Phase 1: High-Impact Algorithmic Optimizations (CPU)
1. [x] **Binary Target Comparison**
    - **Goal:** Eliminate Base58 encoding overhead in the inner loop.
    - **Task:** Decode the target address (Base58) into its raw 20-byte AccountID at startup. Perform a `memcmp` on the RIPEMD160 hash instead of a string comparison.
    
2. [x] **Zero-Allocation Mnemonic Buffer**
    - **Goal:** Eliminate heap allocations during mnemonic construction.
    - **Task:** Replace `std::string` concatenation with a fixed-size `char` buffer (e.g., `char[256]`) and `memcpy` for word assembly.
    
3. [x] **Pre-calculated Entropy Bits**
    - **Goal:** Minimize bitwise operations in the checksum check.
    - **Task:** Pre-calculate the bits of the 23 known words. In the loop, only update the 11-bit segments corresponding to the missing words using bitwise XOR or masking.

## Phase 2: Cryptographic Library Upgrades (Completed)
4. [x] **Transition to `libsecp256k1`**
    - **Goal:** Significantly faster Elliptic Curve math.
    - **Task:** Replace OpenSSL's generic EC functions with `libsecp256k1` (the library used by Bitcoin Core), which is highly optimized for the secp256k1 curve.

5. [x] **Hardware-Accelerated Hashing (SHA-NI / AVX2)**
    - **Status:** OpenSSL already uses AVX2 for SHA-512. Further gains require manual SIMD (AVX2) or GPU.
    - **Goal:** Speed up the 2,048 iterations of PBKDF2.

## Phase 3: Mass Parallelism & Vectorization
6. [ ] **SIMD Vectorization (AVX2 / AVX-512)**
    - **Goal:** Process multiple mnemonics per CPU core simultaneously.
    - **Task:** Rewrite the SHA-512 and HMAC logic to use SIMD instructions, allowing 4 to 8 parallel hashes per core.