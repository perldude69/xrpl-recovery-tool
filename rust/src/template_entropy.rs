//! Optimized Template Entropy Module for BIP39 Recovery
//!
//! This module provides optimized template entropy construction and manipulation
//! for the BIP39 mnemonic recovery process. It implements the same bit-packing
//! strategy as the C++ HIP implementation but with Rust safety and potential
//! for SIMD optimizations.

use crate::wordlist::BIP39_WORDS;
use sha2::{Digest, Sha256};
use std::fmt;

/// Precomputed bit positions for each of the 24 words
/// Each tuple contains (byte_idx, bit_offset) for word position i
static BIT_POSITIONS: [(usize, usize); 24] = {
    let mut positions = [(0, 0); 24];
    let mut i = 0;
    while i < 24 {
        positions[i] = ((i * 11) / 8, (i * 11) % 8);
        i += 1;
    }
    positions
};

/// Template entropy structure for optimized brute force search
#[derive(Clone, Debug)]
pub struct TemplateEntropy {
    /// 33-byte template: 32 bytes entropy + 1 checksum byte
    data: [u8; 33],
    /// Precomputed bit positions for each word
    bit_positions: [(usize, usize); 24],
    /// Number of known words
    known_count: usize,
    /// Number of missing words
    missing_count: usize,
    /// Positions of missing words
    missing_positions: Vec<usize>,
}

impl TemplateEntropy {
    /// Create a new template entropy from known word indices
    /// None for unknown positions, Some(word_index) for known words
    pub fn new(mnemonic_indices: &[Option<usize>; 24], verbose: bool) -> Self {
        let mut data = [0u8; 33];
        let mut known_count = 0;
        let mut missing_positions = Vec::with_capacity(4);

        if verbose {
            println!("[VERBOSE] === TEMPLATE ENTROPY CONSTRUCTION ===");
            println!("[VERBOSE] Strategy: Create template entropy to minimize GPU work");
            println!("[VERBOSE] Each GPU thread will copy this 33-byte template and update");
            println!("[VERBOSE] only the missing word positions (11 bits each)");
            println!(
                "[VERBOSE] This reduces per-thread work to: 33-byte copy + 1-2 updates + SHA-256"
            );
            println!("[VERBOSE] ");
            println!("[VERBOSE] Creating 33-byte template (32 entropy + 1 checksum)");
            println!("[VERBOSE] Bit position calculation:");
        }

        // Precompute bit positions
        let mut bit_positions = [(0, 0); 24];
        for i in 0..24 {
            bit_positions[i] = BIT_POSITIONS[i];
            if verbose && i < 5 {
                println!(
                    "[VERBOSE]   Word {}: byte_idx={}, bit_offset={} (bits {}-{})",
                    i,
                    bit_positions[i].0,
                    bit_positions[i].1,
                    i * 11,
                    i * 11 + 10
                );
            }
        }

        if verbose && 24 > 5 {
            println!("[VERBOSE]   ... (20 more positions computed)");
        }

        // Pack known words into template
        if verbose {
            println!("[VERBOSE] Packing known words into template:");
        }

        for (pos, maybe_idx) in mnemonic_indices.iter().enumerate() {
            if let Some(word_idx) = maybe_idx {
                known_count += 1;

                // Pack the word index into the template
                let byte_idx = bit_positions[pos].0;
                let bit_offset = bit_positions[pos].1;
                let val = (*word_idx as u32) & 0x7FF;

                // Create 24-bit window and update
                let mut chunk =
                    ((data[byte_idx] as u32) << 16) | ((data[byte_idx + 1] as u32) << 8);
                if byte_idx + 2 < 33 {
                    chunk |= data[byte_idx + 2] as u32;
                }

                let shift = 24 - 11 - bit_offset;
                let mask = 0x7FF << shift;
                chunk = (chunk & !mask) | (val << shift);

                data[byte_idx] = (chunk >> 16) as u8;
                data[byte_idx + 1] = (chunk >> 8) as u8;
                if byte_idx + 2 < 33 {
                    data[byte_idx + 2] = chunk as u8;
                }

                if verbose && known_count <= 5 {
                    println!(
                        "  Packed word {} ('{}') at position {}: byte_idx={}, bit_offset={}, value={}",
                        pos, BIP39_WORDS[*word_idx], pos, byte_idx, bit_offset, word_idx
                    );
                }
            } else {
                missing_positions.push(pos);
            }
        }

        let missing_count = missing_positions.len();

        if verbose {
            if known_count > 5 {
                println!(
                    "[VERBOSE]   ... and {} more known words packed",
                    known_count - 5
                );
            }
            println!(
                "[VERBOSE] Template constructed: {} known words, {} missing positions",
                known_count, missing_count
            );
            println!("[VERBOSE] Missing positions: {:?}", missing_positions);
            println!(
                "[VERBOSE] Template checksum byte: 0x{:02x} (will be validated)",
                data[32]
            );
            println!("[VERBOSE] =====================================");
        }

        Self {
            data,
            bit_positions,
            known_count,
            missing_count,
            missing_positions,
        }
    }

    /// Get the template data (33 bytes)
    pub fn data(&self) -> &[u8; 33] {
        &self.data
    }

    /// Get missing word positions
    pub fn missing_positions(&self) -> &[usize] {
        &self.missing_positions
    }

    /// Get number of missing words
    pub fn missing_count(&self) -> usize {
        self.missing_count
    }

    /// Update a missing word position with a specific index
    /// This is the core bit-packing algorithm from the C++ implementation
    pub fn update_missing_word(&mut self, pos: usize, word_idx: usize, verbose: bool) {
        if verbose {
            println!(
                "[VERBOSE] Updating template at position {} with word index {}",
                pos, word_idx
            );
        }

        let byte_idx = self.bit_positions[pos].0;
        let bit_offset = self.bit_positions[pos].1;
        let val = (word_idx as u32) & 0x7FF;

        if verbose {
            println!(
                "[VERBOSE]   Bit position: byte_idx={}, bit_offset={}, shift={}",
                byte_idx,
                bit_offset,
                24 - 11 - bit_offset
            );
        }

        // Create 24-bit window from three bytes
        let mut chunk =
            ((self.data[byte_idx] as u32) << 16) | ((self.data[byte_idx + 1] as u32) << 8);
        if byte_idx + 2 < 33 {
            chunk |= self.data[byte_idx + 2] as u32;
        }

        if verbose {
            println!(
                "[VERBOSE]   Original chunk: 0x{:06x} (bytes: {:02x} {:02x} {:02x})",
                chunk,
                self.data[byte_idx],
                self.data[byte_idx + 1],
                if byte_idx + 2 < 33 {
                    self.data[byte_idx + 2]
                } else {
                    0
                }
            );
        }

        let shift = 24 - 11 - bit_offset;
        let mask = 0x7FF << shift;
        let old_bits = (chunk >> shift) & 0x7FF;
        chunk = (chunk & !mask) | (val << shift);

        if verbose {
            println!(
                "[VERBOSE]   Old 11-bit value: 0x{:03x} ({:011b})",
                old_bits, old_bits
            );
            println!("[VERBOSE]   New 11-bit value: 0x{:03x} ({:011b})", val, val);
            println!("[VERBOSE]   Updated chunk: 0x{:06x}", chunk);
        }

        // Write back to template
        self.data[byte_idx] = (chunk >> 16) as u8;
        self.data[byte_idx + 1] = (chunk >> 8) as u8;
        if byte_idx + 2 < 33 {
            self.data[byte_idx + 2] = chunk as u8;
        }

        if verbose && byte_idx + 2 < 33 {
            println!(
                "[VERBOSE]   Updated bytes: {:02x} {:02x} {:02x}",
                self.data[byte_idx],
                self.data[byte_idx + 1],
                self.data[byte_idx + 2]
            );
        }
    }

    /// Reset a missing word position to 0 (word "abandon")
    pub fn reset_missing_word(&mut self, pos: usize, verbose: bool) {
        self.update_missing_word(pos, 0, verbose);
    }

    /// Validate the checksum of the current template state
    pub fn validate_checksum(&self) -> bool {
        let hash = Sha256::digest(&self.data[0..32]);
        self.data[32] == hash[0]
    }

    /// Get a copy of the current entropy data
    pub fn get_entropy_copy(&self) -> [u8; 33] {
        self.data
    }

    /// Calculate the search space for the current missing words
    pub fn search_space(&self) -> u64 {
        2048_u64.pow(self.missing_count as u32)
    }

    /// Get performance metrics for the current configuration
    pub fn performance_metrics(&self) -> PerformanceMetrics {
        let search_space = self.search_space();
        let gpu_calls_needed = if self.missing_count > 2 {
            2048_u64.pow((self.missing_count - 2) as u32)
        } else {
            1
        };
        let combinations_per_gpu = if self.missing_count <= 2 {
            search_space
        } else {
            4194304 // 2 missing words maximum per GPU call
        };

        PerformanceMetrics {
            total_combinations: search_space,
            gpu_calls_needed,
            combinations_per_gpu_call: combinations_per_gpu,
            missing_count: self.missing_count,
            known_count: self.known_count,
        }
    }
}

impl fmt::Display for TemplateEntropy {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "TemplateEntropy(known: {}, missing: {}, missing_positions: {:?})",
            self.known_count, self.missing_count, self.missing_positions
        )
    }
}

/// Performance metrics for template entropy operations
#[derive(Debug, Clone)]
pub struct PerformanceMetrics {
    pub total_combinations: u64,
    pub gpu_calls_needed: u64,
    pub combinations_per_gpu_call: u64,
    pub missing_count: usize,
    pub known_count: usize,
}

impl PerformanceMetrics {
    pub fn print_summary(&self, verbose: bool) {
        println!("Performance Metrics:");
        println!(
            "  Missing words: {} (known: {})",
            self.missing_count, self.known_count
        );
        println!(
            "  Total search space: {} combinations",
            self.total_combinations
        );
        println!("  GPU calls needed: {}", self.gpu_calls_needed);
        println!(
            "  Combinations per GPU call: {}",
            self.combinations_per_gpu_call
        );

        if verbose {
            println!("  Estimated search time:");
            if self.combinations_per_gpu_call <= 4194304 {
                println!("    - GPU: ~0.5-2ms per call");
            }
            println!(
                "    - CPU (per thread): ~{} combinations/sec",
                if self.missing_count == 1 {
                    2048
                } else {
                    1000000
                }
            );
        }
    }
}

/// Batch processor for multiple template entropy operations
pub struct TemplateBatchProcessor {
    templates: Vec<TemplateEntropy>,
    results: Vec<Vec<(u32, u32)>>,
}

impl TemplateBatchProcessor {
    pub fn new() -> Self {
        Self {
            templates: Vec::new(),
            results: Vec::new(),
        }
    }

    /// Add a template to the batch
    pub fn add_template(&mut self, template: TemplateEntropy) {
        self.templates.push(template);
    }

    /// Process a batch of templates using the given function
    pub fn process_batch<F>(&mut self, processor: F, verbose: bool) -> Vec<Vec<(u32, u32)>>
    where
        F: Fn(&TemplateEntropy) -> Vec<(u32, u32)>,
    {
        if verbose {
            println!(
                "[VERBOSE] Processing batch of {} templates",
                self.templates.len()
            );
        }

        self.results.clear();
        for (i, template) in self.templates.iter().enumerate() {
            if verbose && i < 3 {
                println!("[VERBOSE] Processing template {}: {}", i, template);
            }
            let hits = processor(template);
            self.results.push(hits);
        }

        if verbose {
            let total_hits: usize = self.results.iter().map(|v| v.len()).sum();
            println!(
                "[VERBOSE] Batch processing complete: {} total hits from {} templates",
                total_hits,
                self.templates.len()
            );
        }

        self.results.clone()
    }

    /// Clear the batch
    pub fn clear(&mut self) {
        self.templates.clear();
        self.results.clear();
    }

    /// Get number of templates in batch
    pub fn len(&self) -> usize {
        self.templates.len()
    }
}

/// Benchmark template entropy operations
pub fn benchmark_template_entropy() {
    use std::time::Instant;

    println!("=== TEMPLATE ENTROPY BENCHMARK ===");

    // Create test templates
    let all_unknown: [Option<usize>; 24] = [None; 24];
    let all_known: [Option<usize>; 24] = [Some(0); 24];
    let half_known: [Option<usize>; 24] = {
        let mut arr = [None; 24];
        for i in 0..12 {
            arr[i] = Some(i * 10 % 2048);
        }
        arr
    };

    // Benchmark template creation
    let start = Instant::now();
    for _ in 0..10000 {
        let _ = TemplateEntropy::new(&all_unknown, false);
    }
    println!(
        "Template creation (all unknown): {:?}",
        start.elapsed() / 10000
    );

    let start = Instant::now();
    for _ in 0..10000 {
        let _ = TemplateEntropy::new(&all_known, false);
    }
    println!(
        "Template creation (all known): {:?}",
        start.elapsed() / 10000
    );

    let start = Instant::now();
    for _ in 0..10000 {
        let _ = TemplateEntropy::new(&half_known, false);
    }
    println!(
        "Template creation (half known): {:?}",
        start.elapsed() / 10000
    );

    // Benchmark template updates
    let mut template = TemplateEntropy::new(&all_unknown, false);
    let start = Instant::now();
    for i in 0..100000 {
        template.update_missing_word(i % 24, i % 2048, false);
    }
    println!("Template updates (100k): {:?}", start.elapsed());
    println!("  Per update: {:?}", start.elapsed() / 100000);

    // Benchmark checksum validation
    let start = Instant::now();
    for _ in 0..10000 {
        template.validate_checksum();
    }
    println!("Checksum validation (10k): {:?}", start.elapsed());
    println!("  Per validation: {:?}", start.elapsed() / 10000);

    // Performance metrics
    let metrics = template.performance_metrics();
    metrics.print_summary(true);

    println!("===================================");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_template_entropy_creation() {
        // All known words
        let all_known: [Option<usize>; 24] = [Some(0); 24];
        let template = TemplateEntropy::new(&all_known, false);
        assert_eq!(template.missing_count(), 0);
        assert_eq!(template.known_count, 24);

        // All unknown words
        let all_unknown: [Option<usize>; 24] = [None; 24];
        let template = TemplateEntropy::new(&all_unknown, false);
        assert_eq!(template.missing_count(), 24);
        assert_eq!(template.known_count, 0);
    }

    #[test]
    fn test_template_entropy_update() {
        let mut template_data = [0u8; 33];
        let known_positions = [false; 24];
        let bit_positions = BIT_POSITIONS;

        // Test updating position 0 with word index 100
        let mut entropy = TemplateEntropy {
            data: template_data,
            known_positions,
            bit_positions,
            known_count: 0,
            missing_count: 24,
            missing_positions: (0..24).collect(),
        };

        entropy.update_missing_word(0, 100, false);

        // Verify the update by extracting the bits
        let byte_idx = bit_positions[0].0;
        let bit_offset = bit_positions[0].1;
        let chunk = ((entropy.data[byte_idx] as u32) << 16)
            | ((entropy.data[byte_idx + 1] as u32) << 8)
            | (entropy.data[byte_idx + 2] as u32);
        let shift = 24 - 11 - bit_offset;
        let extracted = (chunk >> shift) & 0x7FF;

        assert_eq!(extracted, 100);
    }

    #[test]
    fn test_template_batch_processor() {
        let mut processor = TemplateBatchProcessor::new();

        // Add two templates
        let all_unknown: [Option<usize>; 24] = [None; 24];
        let template1 = TemplateEntropy::new(&all_unknown, false);
        let template2 = TemplateEntropy::new(&all_unknown, false);

        processor.add_template(template1);
        processor.add_template(template2);

        assert_eq!(processor.len(), 2);
    }
}
