# XRPL Mnemonic Recovery Tool (Rust)

A Rust implementation of the XRPL 24-word mnemonic recovery tool, with support for CPU and optional GPU acceleration.

## Features

- **CPU Recovery**: Fast parallel recovery using all available CPU cores
- **GPU Acceleration**: Optional GPU support via wgpu (feature flag)
- **Support for Multiple Missing Words**: Handles 1-4 missing words efficiently
- **BIP39 Validation**: Validates mnemonics against BIP39 checksum
- **XRPL Address Derivation**: Derives XRPL account addresses from mnemonics
- **Base58 Encoding**: Decodes XRPL addresses for verification

## Installation

```bash
# Build with default features (CPU only)
cargo build --release

# Build with GPU acceleration
cargo build --release --features gpu
```

## Usage

```bash
# Show help
./target/release/xrpl-recovery --help

# Recover with missing words
./target/release/xrpl-recovery recover --address <XRPL_ADDRESS> <word1> <word2> ... <word24>
# Use 'x' or '*' for missing words

# Validate a 24-word mnemonic
./target/release/xrpl-recovery validate <word1> <word2> ... <word24>

# Show wordlist information
./target/release/xrpl-recovery info

# Search for a specific word
./target/release/xrpl-recovery info <word>
```

## Project Structure

```
rust/
├── Cargo.toml          # Project configuration and dependencies
├── src/
│   ├── lib.rs          # Library root
│   ├── main.rs         # CLI interface
│   ├── wordlist.rs     # BIP39 English wordlist (2048 words)
│   ├── bip39.rs        # BIP39 checksum validation
│   ├── key_derivation.rs # XRPL address derivation (BIP44)
│   ├── recovery.rs     # Core recovery engine
│   ├── utils.rs        # Base58 decoding utilities
│   ├── gpu.rs          # GPU acceleration module (stub)
│   └── checksum.wgsl   # GPU compute shader (placeholder)
└── target/             # Build artifacts
```

## Dependencies

- **secp256k1**: Elliptic curve cryptography
- **ripemd**: RIPEMD-160 hashing
- **sha2**: SHA-256 and SHA-512 hashing
- **pbkdf2**: Password-based key derivation
- **rayon**: Data parallelism library
- **crossbeam-channel**: Concurrent channels
- **clap**: Command-line argument parsing
- **anyhow**: Error handling
- **zeroize**: Secure memory clearing

## Performance

- Supports up to 4 missing words efficiently
- Uses all available CPU cores via rayon
- GPU acceleration available with `gpu` feature
- Memory-efficient design with batch processing

## GPU Acceleration

To enable GPU acceleration, build with the `gpu` feature:

```bash
cargo build --release --features gpu
```

Note: GPU acceleration is currently a stub. Full implementation requires:
- Writing WGSL compute shaders for SHA-256 checksum validation
- Implementing memory management for GPU buffers
- Adding parallel reduction for hit collection

## License

This project is part of the XRPL recovery toolkit.