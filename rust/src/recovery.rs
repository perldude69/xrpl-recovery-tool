use anyhow::{Context, Result};
use crossbeam_channel::{unbounded, Sender};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

use crate::bip39;
#[cfg(feature = "gpu")]
use crate::gpu::GpuEngine;
use crate::fast_pbkdf2::FastMnemonicBuilder;
use crate::key_derivation::derive_account_id;
use crate::template_entropy::TemplateEntropy;
use crate::utils::decode_xrpl_address;

#[derive(Debug, Clone)]
pub struct RecoveryConfig {
    pub target_address: String,
    pub known_words: Vec<Option<usize>>, // None for missing words
    pub num_threads: usize,
    pub batch_size: usize,
    pub gpu_type: Option<String>, // "amd", "cuda", "wgpu", or None
    pub verbose: bool,
}

#[derive(Debug)]
pub struct RecoveryResult {
    pub mnemonic: Vec<String>,
    pub indices: Vec<usize>,
    pub elapsed: Duration,
    pub tested: u64,
}

pub struct RecoveryEngine {
    config: RecoveryConfig,
    #[cfg(feature = "gpu")]
    gpu_engine: Option<GpuEngine>,
}

impl RecoveryEngine {
    pub fn new() -> Self {
        Self {
            config: RecoveryConfig {
                target_address: String::new(),
                known_words: Vec::new(),
                num_threads: num_cpus::get(),
                batch_size: 1024,
                gpu_type: None,
                verbose: false,
            },
            #[cfg(feature = "gpu")]
            gpu_engine: None,
        }
    }

    /// Calculate the byte offset of each word in the final mnemonic string.
    /// This is used to determine which words fall into which SHA-512 block (128-byte boundary).
    fn calculate_word_offsets(&self) -> Vec<usize> {
        let mut offsets = Vec::with_capacity(24);
        let mut current_offset = 0;
        
        for (i, maybe_idx) in self.config.known_words.iter().enumerate() {
            offsets.push(current_offset);
            // Use average length (8) for unknown words to estimate, 
            // but in BIP39 we know exact lengths once we pick a word.
            let word_len = if let Some(idx) = maybe_idx {
                crate::wordlist::BIP39_WORDS[*idx].len()
            } else {
                8 // conservative estimate for unknown
            };
            current_offset += word_len;
            if i < 23 {
                current_offset += 1; // space
            }
        }
        offsets
    }

    pub fn with_config(config: RecoveryConfig) -> Self {
        #[cfg(feature = "gpu")]
        let gpu_engine = if let Some(ref gpu_type) = config.gpu_type {
            GpuEngine::new(gpu_type).ok()
        } else {
            None
        };

        Self {
            config,
            #[cfg(feature = "gpu")]
            gpu_engine,
        }
    }

    /// Print verbose message if verbose mode is enabled
    fn verbose_print(&self, message: &str) {
        if self.config.verbose {
            println!("[VERBOSE] {}", message);
        }
    }

    pub fn recover(&self) -> Result<Option<RecoveryResult>> {
        let start_time = Instant::now();
        self.verbose_print("Starting recovery process...");

        // Parse target address
        self.verbose_print("Parsing target XRPL address...");
        let target_id =
            decode_xrpl_address(&self.config.target_address).context("Invalid XRPL address")?;
        self.verbose_print(&format!("Target account ID: {}", hex::encode(target_id)));

        // Find missing word positions
        let missing_positions: Vec<usize> = self
            .config
            .known_words
            .iter()
            .enumerate()
            .filter_map(|(i, w)| if w.is_none() { Some(i) } else { None })
            .collect();

        if missing_positions.is_empty() {
            self.verbose_print("No missing words - validating complete mnemonic...");
            let indices: Vec<usize> = self.config.known_words.iter().map(|w| w.unwrap()).collect();
            let indices_array: [usize; 24] = indices.clone().try_into().unwrap();

            if bip39::validate_checksum(&indices_array) {
                let account_id = derive_account_id(&indices_array);
                if account_id == target_id {
                    let mnemonic: Vec<String> = indices
                        .iter()
                        .map(|&i| crate::wordlist::BIP39_WORDS[i].to_string())
                        .collect();
                    return Ok(Some(RecoveryResult {
                        mnemonic,
                        indices,
                        elapsed: start_time.elapsed(),
                        tested: 1,
                    }));
                }
            }
            return Ok(None);
        }

        if missing_positions.len() > 4 {
            return Err(anyhow::anyhow!(
                "Too many missing words ({}). Current implementation supports up to 4 missing words.",
                missing_positions.len()
            ));
        }

        // Create TemplateEntropy for optimized search
        let mut known_words_array = [None; 24];
        for (i, &w) in self.config.known_words.iter().enumerate() {
            known_words_array[i] = w;
        }
        let template = TemplateEntropy::new(&known_words_array, self.config.verbose);

        // Set up channels for results
        let (result_sender, result_receiver) = unbounded();
        let found = Arc::new(AtomicBool::new(false));
        let tested = Arc::new(AtomicU64::new(0));

        // Use optimized brute force based on TemplateEntropy
        let base_indices: Vec<usize> = self.config.known_words.iter().map(|w| w.unwrap_or(0)).collect();

        // GPU Phase 1 Filtering
        #[cfg(feature = "gpu")]
        if let Some(ref gpu) = self.gpu_engine {
            if let Ok(hits) = gpu.run_multi_word(&template, &missing_positions) {
                if !hits.is_empty() {
                    self.verbose_print(&format!("GPU filtered {} candidates in Phase 1", hits.len()));
                    for hit in hits {
                        let mut indices = base_indices.clone();
                        for (i, &pos) in missing_positions.iter().enumerate() {
                            if i < hit.len() {
                                indices[pos] = hit[i] as usize;
                            }
                        }
                        let _ = result_sender.send(indices);
                    }
                    drop(result_sender);
                    return self.process_results(result_receiver, target_id, &tested, start_time);
                }
            }
        }

        match missing_positions.len() {
            1 | 2 => {
                self.brute_force_optimized(
                    &template,
                    &base_indices,
                    &found,
                    &tested,
                    result_sender.clone(),
                )?;
            }
            3 | 4 => {
                self.brute_force_recursive(
                    &template,
                    &base_indices,
                    &found,
                    &tested,
                    result_sender.clone(),
                )?;
            }
            _ => unreachable!(),
        }

        drop(result_sender);

        self.process_results(result_receiver, target_id, &tested, start_time)
    }

    fn process_results(
        &self,
        result_receiver: crossbeam_channel::Receiver<Vec<usize>>,
        target_id: [u8; 20],
        tested: &Arc<AtomicU64>,
        start_time: Instant,
    ) -> Result<Option<RecoveryResult>> {
        let found = Arc::new(AtomicBool::new(false));
        let num_threads = self.config.num_threads;
        let (match_sender, match_receiver) = crossbeam_channel::unbounded();

        // Create base indices for builder
        let base_indices: [usize; 24] = self.config.known_words.iter()
            .map(|w| w.unwrap_or(0))
            .collect::<Vec<_>>()
            .try_into()
            .unwrap();
        
        let missing_positions: Vec<usize> = self.config.known_words.iter()
            .enumerate()
            .filter(|(_, w)| w.is_none())
            .map(|(i, _)| i)
            .collect();

        thread::scope(|s| {
            for _ in 0..num_threads {
                let receiver = result_receiver.clone();
                let found = found.clone();
                let match_sender = match_sender.clone();
                let target_id = target_id;
                let mut builder = FastMnemonicBuilder::new(&base_indices, &missing_positions);

                s.spawn(move || {
                    use secp256k1::Secp256k1;
                    let secp = Secp256k1::new();

                    for indices in receiver {
                        if found.load(Ordering::SeqCst) { break; }

                        let indices_array: [usize; 24] = indices.clone().try_into().unwrap();
                        let mnemonic_bytes = builder.build_with_guesses_from_indices(&indices_array);
                        let account_id = crate::key_derivation::derive_account_id_from_bytes(mnemonic_bytes, &secp);
                        
                        if account_id == target_id {
                            found.store(true, Ordering::SeqCst);
                            let _ = match_sender.send(indices);
                            break;
                        }
                    }
                });
            }
        });

        // Get the actual match
        if let Some(indices) = match_receiver.recv().ok() {
            let mnemonic: Vec<String> = indices
                .iter()
                .map(|&i| crate::wordlist::BIP39_WORDS[i].to_string())
                .collect();
            return Ok(Some(RecoveryResult {
                mnemonic,
                indices,
                elapsed: start_time.elapsed(),
                tested: tested.load(Ordering::SeqCst),
            }));
        }

        Ok(None)
    }

    fn brute_force_optimized(
        &self,
        template: &TemplateEntropy,
        base_indices: &[usize],
        found: &Arc<AtomicBool>,
        tested: &Arc<AtomicU64>,
        result_sender: Sender<Vec<usize>>,
    ) -> Result<()> {
        let missing_positions = template.missing_positions().to_vec();
        let missing_count = missing_positions.len();
        let num_threads = self.config.num_threads;

        thread::scope(|s| {
            for thread_id in 0..num_threads {
                let found = found.clone();
                let tested = tested.clone();
                let result_sender = result_sender.clone();
                let mut template = template.clone();
                let mut indices = base_indices.to_vec();
                let missing_positions = missing_positions.clone();

                s.spawn(move || {
                    if missing_count == 1 {
                        let pos = missing_positions[0];
                        for word_idx in (thread_id..2048).step_by(num_threads) {
                            if found.load(Ordering::SeqCst) { break; }
                            template.update_missing_word(pos, word_idx, false);
                            if template.validate_checksum() {
                                indices[pos] = word_idx;
                                let _ = result_sender.send(indices.clone());
                            }
                            tested.fetch_add(1, Ordering::SeqCst);
                        }
                    } else if missing_count == 2 {
                        let pos1 = missing_positions[0];
                        let pos2 = missing_positions[1];
                        let total_combinations: u64 = 2048 * 2048;
                        let start = thread_id as u64 * total_combinations / num_threads as u64;
                        let end = (thread_id as u64 + 1) * total_combinations / num_threads as u64;

                        for combo in start..end {
                            if found.load(Ordering::SeqCst) { break; }
                            let idx1 = (combo / 2048) as usize;
                            let idx2 = (combo % 2048) as usize;
                            template.update_missing_word(pos1, idx1, false);
                            template.update_missing_word(pos2, idx2, false);
                            if template.validate_checksum() {
                                indices[pos1] = idx1;
                                indices[pos2] = idx2;
                                let _ = result_sender.send(indices.clone());
                            }
                            tested.fetch_add(1, Ordering::SeqCst);
                        }
                    }
                });
            }
        });
        Ok(())
    }

    fn brute_force_recursive(
        &self,
        template: &TemplateEntropy,
        base_indices: &[usize],
        found: &Arc<AtomicBool>,
        tested: &Arc<AtomicU64>,
        result_sender: Sender<Vec<usize>>,
    ) -> Result<()> {
        let missing_positions = template.missing_positions().to_vec();
        let num_threads = self.config.num_threads;

        thread::scope(|s| {
            for thread_id in 0..num_threads {
                let found = found.clone();
                let tested = tested.clone();
                let result_sender = result_sender.clone();
                let mut template = template.clone();
                let mut indices = base_indices.to_vec();
                let missing_positions = missing_positions.clone();

                s.spawn(move || {
                    let first_pos = missing_positions[0];
                    for idx0 in (thread_id..2048).step_by(num_threads) {
                        if found.load(Ordering::SeqCst) { break; }
                        template.update_missing_word(first_pos, idx0, false);
                        indices[first_pos] = idx0;

                        if missing_positions.len() == 3 {
                            let pos1 = missing_positions[1];
                            let pos2 = missing_positions[2];
                            for idx1 in 0..2048 {
                                if found.load(Ordering::SeqCst) { break; }
                                template.update_missing_word(pos1, idx1, false);
                                indices[pos1] = idx1;
                                for idx2 in 0..2048 {
                                    if found.load(Ordering::SeqCst) { break; }
                                    template.update_missing_word(pos2, idx2, false);
                                    if template.validate_checksum() {
                                        indices[pos2] = idx2;
                                        let _ = result_sender.send(indices.clone());
                                    }
                                    tested.fetch_add(1, Ordering::SeqCst);
                                }
                            }
                        } else if missing_positions.len() == 4 {
                            let pos1 = missing_positions[1];
                            let pos2 = missing_positions[2];
                            let pos3 = missing_positions[3];
                            for idx1 in 0..2048 {
                                if found.load(Ordering::SeqCst) { break; }
                                template.update_missing_word(pos1, idx1, false);
                                indices[pos1] = idx1;
                                for idx2 in 0..2048 {
                                    if found.load(Ordering::SeqCst) { break; }
                                    template.update_missing_word(pos2, idx2, false);
                                    indices[pos2] = idx2;
                                    for idx3 in 0..2048 {
                                        if found.load(Ordering::SeqCst) { break; }
                                        template.update_missing_word(pos3, idx3, false);
                                        if template.validate_checksum() {
                                            indices[pos3] = idx3;
                                            let _ = result_sender.send(indices.clone());
                                        }
                                        tested.fetch_add(1, Ordering::SeqCst);
                                    }
                                }
                            }
                        }
                    }
                });
            }
        });
        Ok(())
    }

}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_recovery_engine_creation() {
        let engine = RecoveryEngine::new();
        assert_eq!(engine.config.num_threads, num_cpus::get());
    }

    #[test]
    fn test_decode_address() {
        let address = "rHb9CJAWyB4rj91VRWn96DkukG4bwdtyTh";
        let result = decode_xrpl_address(address);
        assert!(result.is_some());
        assert_eq!(result.unwrap().len(), 20);
    }
}
