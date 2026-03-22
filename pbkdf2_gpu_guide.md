# PBKDF2-HMAC-SHA512: Correct GPU Implementation Guide

This document explains the common discrepancy between CPU (OpenSSL) and GPU (custom HIP/CUDA) implementations of PBKDF2-HMAC-SHA512, specifically for BIP39 mnemonic recovery.

## The Root Cause: Block Index (Counter)

The PBKDF2 specification (**RFC 2898**) defines the generation of the first block of the derived key as:

$$T_1 = U_1 \oplus U_2 \oplus \dots \oplus U_c$$

Where the first iteration ($U_1$) is calculated as:

$$U_1 = \text{HMAC}(Password, \text{Salt} \parallel \text{INT}(i))$$

- **INT(i)** is a 4-byte big-endian integer representing the block index.
- For BIP39, we need 64 bytes of output (the seed). Since SHA-512 produces 64 bytes per block, we only need one block ($i = 1$).
- **Crucial Step:** The salt string (e.g., `"mnemonic"`) **must** be appended with the 4-byte sequence `0x00 0x00 0x00 0x01` before the first HMAC pass.

## Comparison of Implementations

### 1. Incorrect (Buggy) Implementation
Many custom GPU kernels forget the block index and hash the salt directly. This is the most common reason for a mismatch with OpenSSL.

```cpp
// BUGGY: Missing the 4-byte counter
hmac_sha512_d(pass, pass_len, salt, salt_len, u1); 
```

### 2. Correct Implementation (BIP39 Compatible)
The salt buffer must be 4 bytes longer than the salt string to accommodate the big-endian counter.

```cpp
// CORRECT: Salt + BE32(1)
uint8_t extended_salt[128]; 
memcpy(extended_salt, salt, salt_len);
extended_salt[salt_len + 0] = 0x00;
extended_salt[salt_len + 1] = 0x00;
extended_salt[salt_len + 2] = 0x00;
extended_salt[salt_len + 3] = 0x01;

hmac_sha512_d(pass, pass_len, extended_salt, salt_len + 4, u1);
```

## Empirical Verification Summary

Using the `compare_pbkdf2.hip` test tool, we verified the following for the mnemonic: 
`series cook begin swarm face guess glory million assume zero lend raven judge medal pilot foster thumb basket share swim require doll range liberty`

| Implementation | First 32 Bytes of Seed | Status |
| :--- | :--- | :--- |
| **OpenSSL (CPU)** | `8ddedfd1506eb9e3586f5fc8cb7dbeeb...` | **Reference** |
| **GPU (Correct)** | `8ddedfd1506eb9e3586f5fc8cb7dbeeb...` | **MATCH** |
| **GPU (Buggy)** | `38b459f07321616cb52f91f96981de5b...` | **FAIL** |

## Implementation Checklist for GPU Kernels

1. [ ] **Salt Padding**: Allocate `salt_len + 4` for the salt buffer in the kernel.
2. [ ] **Big-Endian Counter**: Append `0x00000001` to the salt before the first HMAC.
3. [ ] **HMAC Key Handling**: If the password (mnemonic) is longer than 128 bytes (SHA-512 block size), it must be hashed first per HMAC spec: `K' = SHA512(K)`.
4. [ ] **Iteration XOR**: Ensure that every iteration $U_2 \dots U_{2048}$ is XORed into the running total $T_1$.
5. [ ] **Byte Ordering**: SHA-512 internal math is 64-bit Big-Endian. Ensure your `rotr64` and addition logic handles the 64-bit words correctly.

## References
- [RFC 2898: PBKDF2 Specification](https://tools.ietf.org/html/rfc2898)
- [BIP 0039: Mnemonic Proccessing](https://github.com/bitcoin/bips/blob/master/bip-0039.mediawiki)
