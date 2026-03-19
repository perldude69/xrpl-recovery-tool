# XRPL 24-Word Mnemonic Recovery Tool

This tool is designed to recover missing words from a 24-word XRPL mnemonic phrase by brute-forcing combinations and matching them against a target XRPL address.

## Prerequisites (Ubuntu/Debian)

To compile and run the optimized versions of this tool, you must install the following dependencies.

### 1. Essential Build Tools & OpenSSL
Required for the base optimized version.
```bash
sudo apt-get update
sudo apt-get install -y g++ make libssl-dev
```

### 2. High-Performance ECC (libsecp256k1)
Required for the Phase 2 optimizations (~2x speedup over OpenSSL).
```bash
sudo apt-get install -y libsecp256k1-dev
```

### 3. NVIDIA GPU Support (CUDA)
Required for NVIDIA-based acceleration.
```bash
sudo apt-get install -y nvidia-cuda-toolkit
```

### 4. AMD GPU & Multi-Platform Support (HIP/ROCm)
Required for AMD GPU support (e.g., Radeon 780M) and cross-platform GPU portability.
```bash
sudo apt-get install -y hipcc libamdhip64-dev rocminfo rocm-device-libs-17
```

## Compilation

### CPU Optimized Version
```bash
make
```

### GPU Accelerated Version (HIP/CUDA) - Full Pipeline
This version performs the ENTIRE wallet derivation pipeline on GPU:
- PBKDF2-HMAC-SHA512 (2048 iterations)
- BIP32 key derivation
- secp256k1 elliptic curve operations
- SHA-256 + RIPEMD-160 address generation

```bash
make gpu_full
./recovery_gpu_full
```

### GPU Accelerated Version (HIP/CUDA) - Filter Only (Legacy)
*Note: This version only accelerates the checksum filter on GPU. For full acceleration, use the `recovery_gpu_full` binary.*
```bash
make gpu
./recovery_gpu
```

## Usage

### Test Mode (Full GPU)
Simulate a recovery with 2 missing words using the full GPU pipeline:
```bash
./recovery_gpu_full -t 2
```

### Test Mode (CPU)
Simulate a recovery with 2 missing words using CPU:
```bash
./recovery -t 2
```

### Manual Recovery (Full GPU)
Replace missing words with `x`:
```bash
./recovery_gpu_full <target_address> <word1> <word2> ... <word24>
```

## Performance
The full GPU implementation (`recovery_gpu_full`) performs the entire wallet derivation pipeline on GPU, achieving 100-1000x speedup over the legacy GPU version which only filtered by checksum.
