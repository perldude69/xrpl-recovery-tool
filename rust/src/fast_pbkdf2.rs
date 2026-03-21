use sha2::{Digest, Sha512};
use crate::wordlist::BIP39_WORDS;

/// Optimized mnemonic string builder that uses a pre-allocated byte buffer.
pub struct FastMnemonicBuilder {
    buffer: [u8; 256],
    word_bytes: Vec<&'static [u8]>,
    base_indices: [usize; 24],
    missing_positions: Vec<usize>,
}

impl FastMnemonicBuilder {
    pub fn new(base_indices: &[usize; 24], missing_positions: &[usize]) -> Self {
        let word_bytes = BIP39_WORDS.iter().map(|w| w.as_bytes()).collect();
        Self {
            buffer: [0u8; 256],
            word_bytes,
            base_indices: *base_indices,
            missing_positions: missing_positions.to_vec(),
        }
    }

    pub fn build_with_guesses(&mut self, guesses: &[usize]) -> &[u8] {
        let mut indices = self.base_indices;
        for (i, &pos) in self.missing_positions.iter().enumerate() {
            indices[pos] = guesses[i];
        }
        self.build_from_indices(&indices)
    }

    /// Build mnemonic directly from full indices array.
    pub fn build_with_guesses_from_indices(&mut self, indices: &[usize; 24]) -> &[u8] {
        self.build_from_indices(indices)
    }

    fn build_from_indices(&mut self, indices: &[usize; 24]) -> &[u8] {
        let mut offset = 0;
        for (i, &idx) in indices.iter().enumerate() {
            let bytes = self.word_bytes[idx];
            let len = bytes.len();
            self.buffer[offset..offset + len].copy_from_slice(bytes);
            offset += len;
            if i < 23 {
                self.buffer[offset] = b' ';
                offset += 1;
            }
        }
        &self.buffer[..offset]
    }
}

/// Specialized PBKDF2-HMAC-SHA512 that precomputes the HMAC states.
pub struct FastPbkdf2 {
    inner_state: sha2::Sha512,
    outer_state: sha2::Sha512,
}

impl FastPbkdf2 {
    pub fn new(mnemonic: &[u8]) -> Self {
        // BIP39: mnemonic is the key. 
        let key = if mnemonic.len() > 128 {
            let mut h = Sha512::new();
            h.update(mnemonic);
            let out = h.finalize();
            let mut k = [0u8; 128];
            k[..64].copy_from_slice(&out);
            k
        } else {
            let mut k = [0u8; 128];
            k[..mnemonic.len()].copy_from_slice(mnemonic);
            k
        };

        let mut ipad = [0x36u8; 128];
        let mut opad = [0x5cu8; 128];
        for i in 0..128 {
            ipad[i] ^= key[i];
            opad[i] ^= key[i];
        }

        let mut inner_state = Sha512::new();
        inner_state.update(&ipad);
        
        let mut outer_state = Sha512::new();
        outer_state.update(&opad);

        Self { inner_state, outer_state }
    }

    pub fn derive(&self, salt: &[u8], iterations: u32, output: &mut [u8; 64]) {
        // PBKDF2 requires 64 bytes for seed. HMAC-SHA512 already produces 64 bytes.
        // First iteration: U_1 = HMAC(K, Salt || 0001)
        let mut inner = self.inner_state.clone();
        inner.update(salt);
        inner.update(&1u32.to_be_bytes());
        let inner_res = inner.finalize();

        let mut outer = self.outer_state.clone();
        outer.update(&inner_res);
        let mut u = outer.finalize();
        
        let mut res = [0u8; 64];
        res.copy_from_slice(&u);

        // Subsequent iterations: U_i = HMAC(K, U_{i-1})
        for _ in 1..iterations {
            let mut inner = self.inner_state.clone();
            inner.update(&u);
            let inner_res = inner.finalize();

            let mut outer = self.outer_state.clone();
            outer.update(&inner_res);
            u = outer.finalize();

            for j in 0..64 {
                res[j] ^= u[j];
            }
        }

        output.copy_from_slice(&res);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    #[test]
    fn test_fast_builder_correctness() {
        let indices = [0usize; 24]; // 24x "abandon"
        let mut builder = FastMnemonicBuilder::new(&indices, &[]);
        let built = builder.build_with_guesses(&[]);
        let expected = "abandon ".repeat(23) + "abandon";
        assert_eq!(built, expected.as_bytes());
    }

    #[test]
    fn benchmark_pbkdf2_speed() {
        let mnemonic = b"abandon abandon abandon abandon abandon abandon abandon abandon abandon abandon abandon abandon abandon abandon abandon abandon abandon abandon abandon abandon abandon abandon abandon art";
        let salt = b"mnemonic";
        let mut output = [0u8; 64];
        
        println!("\nPBKDF2 Performance Comparison:");
        
        // Custom implementation
        let fast_engine = FastPbkdf2::new(mnemonic);
        let start = Instant::now();
        let iters = 1000;
        for _ in 0..iters {
            fast_engine.derive(salt, 2048, &mut output);
        }
        let elapsed_fast = start.elapsed();
        println!("FastPbkdf2:     {:.2} mnemonics/sec", iters as f64 / elapsed_fast.as_secs_f64());

        // Standard implementation
        let start = Instant::now();
        for _ in 0..iters {
            let _ = pbkdf2::<Hmac<Sha512>>(mnemonic, salt, 2048, &mut output);
        }
        let elapsed_std = start.elapsed();
        println!("Standard PBKDF2: {:.2} mnemonics/sec", iters as f64 / elapsed_std.as_secs_f64());
        
        println!("Speedup: {:.2}x", elapsed_std.as_secs_f64() / elapsed_fast.as_secs_f64());
    }

    #[test]
    fn benchmark_mnemonic_construction() {
        let indices = [100usize; 24];
        let mut builder = FastMnemonicBuilder::new(&indices, &[]);
        
        let start = Instant::now();
        for _ in 0..1_000_000 {
            let _ = builder.build_with_guesses(&[]);
        }
        println!("Fast construction of 1M mnemonics: {:?}", start.elapsed());

        let start = Instant::now();
        for _ in 0..1_000_000 {
            let mut mnemonic = String::with_capacity(256);
            for (i, &idx) in indices.iter().enumerate() {
                mnemonic.push_str(BIP39_WORDS[idx]);
                if i < 23 { mnemonic.push(' '); }
            }
            let _ = mnemonic.as_bytes();
        }
        println!("Standard construction of 1M mnemonics: {:?}", start.elapsed());
    }
}
