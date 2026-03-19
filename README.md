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

## Compilation

### CPU Optimized Version
```bash
make
```

## Usage

### Test Mode
Simulate a recovery with 2 missing words:
```bash
./recovery -t 2
```

### Manual Recovery
Replace missing words with `x`:
```bash
./recovery <target_address> <word1> <word2> ... <word24>
```

## Performance Roadmap
The project includes a `toDo.md` file outlining future improvements for SIMD vectorization.
