use anyhow::{Context, Result};
use clap::{Parser, Subcommand};
use std::time::Instant;

use xrpl_recovery::{RecoveryConfig, RecoveryEngine, BIP39_WORDS};

#[derive(Parser)]
#[command(name = "xrpl-recovery")]
#[command(about = "XRPL 24-Word Mnemonic Recovery Tool (Rust)", long_about = None)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Recover a mnemonic with missing words
    Recover {
        /// XRPL address (r-prefixed)
        #[arg(short, long)]
        address: String,

        /// Mnemonic words (use 'x' or '*' for missing words)
        words: Vec<String>,

        /// Number of CPU threads to use
        #[arg(short, long, default_value = "0")]
        threads: usize,

        /// Batch size for parallel processing
        #[arg(short, long, default_value = "1024")]
        batch_size: usize,

        /// Use GPU acceleration (amd, cuda, wgpu, rust)
        #[arg(short, long)]
        gpu: Option<String>,

        /// Verbose output
        #[arg(short, long)]
        verbose: bool,
    },

    /// Test recovery with random mnemonic
    Test {
        /// Number of missing words
        #[arg(short, long, default_value = "1")]
        missing: usize,

        /// Use GPU acceleration (amd, cuda, wgpu, rust)
        #[arg(short, long)]
        gpu: Option<String>,

        /// Verbose output
        #[arg(short, long)]
        verbose: bool,
    },

    /// Validate a 24-word mnemonic
    Validate {
        /// The 24 words to validate
        words: Vec<String>,

        /// Expected XRPL address (optional)
        #[arg(short, long)]
        address: Option<String>,
    },

    /// Show wordlist information
    Info {
        /// Search for a specific word
        word: Option<String>,
    },

    /// Run performance benchmarks
    Benchmark {
        /// Run with verbose output
        #[arg(short, long)]
        verbose: bool,
    },
}

fn main() -> Result<()> {
    let cli = Cli::parse();

    match cli.command {
        Commands::Recover {
            address,
            words,
            threads,
            batch_size,
            gpu,
            verbose,
        } => {
            // Convert words to indices
            let mut known_words = Vec::with_capacity(24);
            for word in &words {
                match word.as_str() {
                    "x" | "*" | "X" => known_words.push(None),
                    _ => {
                        let idx = BIP39_WORDS
                            .iter()
                            .position(|&w| w == word)
                            .context(format!("Unknown word: {}", word))?;
                        known_words.push(Some(idx));
                    }
                }
            }

            let config = RecoveryConfig {
                target_address: address,
                known_words,
                num_threads: if threads > 0 { threads } else { _num_cpus_info() },
                batch_size,
                gpu_type: gpu,
                verbose,
            };

            let engine = RecoveryEngine::with_config(config);
            let start = Instant::now();

            match engine.recover()? {
                Some(result) => {
                    println!("\nMatch Found!");
                    println!("Mnemonic: {}", result.mnemonic.join(" "));
                    println!("Elapsed: {:?}", result.elapsed);
                    println!("Tested: {}", result.tested);
                }
                None => {
                    println!("\nNo match found.");
                    println!("Elapsed: {:?}", start.elapsed());
                }
            }
            Ok(())
        }

        Commands::Test {
            missing,
            gpu,
            verbose,
        } => {
            // Generate a random 24-word mnemonic
            use rand::RngCore;
            let mut entropy = [0u8; 32];
            rand::thread_rng().fill_bytes(&mut entropy);

            let mut words = Vec::with_capacity(24);
            let mut indices = [0usize; 24];

            for i in 0..24 {
                let word_bits = (rand::thread_rng().next_u32() % 2048) as usize;
                indices[i] = word_bits;
                words.push(BIP39_WORDS[word_bits].to_string());
            }

            // Ensure valid checksum for the test case
            for i in 0..2048 {
                indices[23] = i;
                if xrpl_recovery::bip39::validate_checksum(&indices) {
                    words[23] = BIP39_WORDS[i].to_string();
                    break;
                }
            }

            let target_id = xrpl_recovery::key_derivation::derive_account_id(&indices);
            let target_address = xrpl_recovery::utils::encode_xrpl_address(&target_id);

            println!("Test Case Generation:");
            println!("  Full Mnemonic: {}", words.join(" "));
            println!("  Target Address: {}", target_address);
            println!("  Hiding {} word(s)...", missing);

            let mut test_words = words.clone();
            use rand::seq::SliceRandom;
            let mut pos_indices: Vec<usize> = (0..24).collect();
            pos_indices.shuffle(&mut rand::thread_rng());

            for i in 0..missing {
                let pos = pos_indices[i];
                test_words[pos] = "x".to_string();
            }

            println!("  Partial Mnemonic: {}", test_words.join(" "));

            let mut known_words = Vec::with_capacity(24);
            for word in &test_words {
                match word.as_str() {
                    "x" => known_words.push(None),
                    _ => {
                        let idx = BIP39_WORDS.iter().position(|&w| w == word).unwrap();
                        known_words.push(Some(idx));
                    }
                }
            }

            let config = RecoveryConfig {
                target_address,
                known_words,
                num_threads: _num_cpus_info(),
                batch_size: 1024,
                gpu_type: gpu,
                verbose,
            };

            let engine = RecoveryEngine::with_config(config);
            let start = Instant::now();

            match engine.recover()? {
                Some(result) => {
                    println!("\nMatch Found!");
                    println!("Mnemonic: {}", result.mnemonic.join(" "));
                    println!("Elapsed: {:?}", result.elapsed);
                    println!("Tested: {}", result.tested);
                    if result.mnemonic == words {
                        println!("✓ Successfully recovered original mnemonic!");
                    } else {
                        println!("✗ Recovered different mnemonic (hash collision?)");
                    }
                }
                None => {
                    println!("\nNo match found.");
                    println!("Elapsed: {:?}", start.elapsed());
                }
            }
            Ok(())
        }

        Commands::Validate { words, address } => {
            if words.len() != 24 {
                return Err(anyhow::anyhow!("Expected 24 words, got {}", words.len()));
            }

            // Convert words to indices
            let mut indices = Vec::with_capacity(24);
            for word in &words {
                let idx = BIP39_WORDS
                    .iter()
                    .position(|&w| w == word)
                    .context(format!("Unknown word: {}", word))?;
                indices.push(idx);
            }

            // Validate checksum
            let indices_array: [usize; 24] = indices.try_into().unwrap();
            let valid = xrpl_recovery::bip39::validate_checksum(&indices_array);

            if valid {
                println!("✓ Valid BIP39 checksum");

                // If address provided, verify
                if let Some(addr) = address {
                    let account_id =
                        xrpl_recovery::key_derivation::derive_account_id(&indices_array);
                    let decoded = xrpl_recovery::utils::decode_xrpl_address(&addr)
                        .context("Invalid XRPL address")?;

                    if account_id == decoded {
                        println!("✓ Matches address: {}", addr);
                    } else {
                        println!("✗ Does not match address: {}", addr);
                        return Ok(());
                    }
                }

                // Show derived address
                let account_id = xrpl_recovery::key_derivation::derive_account_id(&indices_array);
                println!("Derived account ID: {}", hex::encode(account_id));
            } else {
                println!("✗ Invalid BIP39 checksum");
            }

            Ok(())
        }

        Commands::Info { word } => {
            if let Some(search_word) = word {
                match BIP39_WORDS.iter().position(|&w| w == search_word) {
                    Some(idx) => {
                        println!("Word: {}", search_word);
                        println!("Index: {}", idx);
                        println!("Binary (11-bit): {:011b}", idx);
                    }
                    None => {
                        println!("Word not found in BIP39 wordlist");
                    }
                }
            } else {
                println!("BIP39 English Wordlist");
                println!("Total words: {}", BIP39_WORDS.len());
                println!("First word: {} (index 0)", BIP39_WORDS[0]);
                println!("Last word: {} (index 2047)", BIP39_WORDS[2047]);
                println!("\nUse --word to search for a specific word");
            }
            Ok(())
        }

        Commands::Benchmark { verbose } => {
            println!("Running Template Entropy Benchmarks...");
            println!("======================================");

            if verbose {
                println!("[VERBOSE] Benchmarking template entropy operations...");
            }

            xrpl_recovery::template_entropy::benchmark_template_entropy();

            println!("\nBenchmark Complete!");
            println!("===================");

            Ok(())
        }
    }
}

// Helper to get number of CPUs
fn _num_cpus_info() -> usize {
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
}
