# XRPL 24-Word Mnemonic Recovery Tool

A high-performance, hybrid GPU/CPU tool designed to recover missing words from a 24-word XRPL/BIP39 mnemonic phrase. This tool achieves GPU performance, capable of testing over **400 million combinations per second** on modern AMD hardware. (AMD 780M Tested)

## Key Features

- **Extreme Throughput:** >400M tests/sec using a 16-deep asynchronous HIP pipeline.
- **Hybrid Architecture:** Strictly sequential two-stage pipeline:
    1. **Phase 1 (GPU Filter):** Massively parallel checksum verification to eliminate invalid mnemonics at hardware limits.
    2. **Phase 2 (Hybrid Transformation):** Optimized PBKDF2-HMAC-SHA512 hashing distributed between the GPU and all available CPU cores.
- **Technical Optimizations:**
    - **SHA-512 Midstate HMAC:** Pre-computed initial states to minimize per-iteration overhead.
    - **Zero-Allocation Buffers:** Native C++ implementations with no heap overhead in hot loops.
    - **Binary Target Comparison:** Direct 20-byte AccountID matching using `memcmp`.
    - **Optimized ECC:** Leveraging `libsecp256k1` for rapid public key derivation.

## Prerequisites (Ubuntu/Debian)

### 1. Essential Build Tools & OpenSSL
```bash
sudo apt-get update
sudo apt-get install -y g++ make libssl-dev libsecp256k1-dev
```

### 2. AMD ROCm / HIP (For GPU Acceleration)
Ensure you have the ROCm stack installed for your AMD GPU (Targeting `gfx1103` / 7000-series by default).
```bash
# Verify installation
hipcc --version
```

## Compilation

The `Makefile` is configured to build the hybrid C++/HIP binary.
```bash
make clean && make
```

## Usage

### Test Mode
Simulate a recovery with 3 missing words to verify performance and accuracy:
```bash
./recovery -g -t 3
```

### Manual Recovery
Replace missing words with `x`. The tool will automatically detect the number of missing words and launch the appropriate pipeline.
```bash
./recovery -g <target_address> <word1> <word2> ... <word24>
```

### Example
Missing words a postion 1, 22 and 23.
```bash
./recovery -g roDamRhBrhyELQF2zKZWf5qfsXCAgEKmP x cook begin swarm face guess glory million assume zero lend raven judge medal pilot foster thumb basket share swim require x x liberty
```

### Real-Time Monitoring
The UI provides a granular breakdown of the transformation process:
- **Entropy Search:** Current speed of the checksum filter.
- **GPU/CPU PBKDF2:** Independent counters and speeds for the hashing phase.
- **ECC Checks:** Total number of final XRPL addresses verified.
- **Backlog:** Current depth of the hybrid work queues.

## Accuracy & Compatibility
This tool implements the full BIP39 specification, including the correct 4-byte big-endian counter padding for PBKDF2 salts, ensuring 100% compatibility with OpenSSL and hardware wallets.

## License
MIT License - Created for XRPL community recovery efforts.
