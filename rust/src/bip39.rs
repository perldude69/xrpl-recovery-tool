use sha2::{Digest, Sha256};

/// Convert word indices to entropy bits and validate BIP39 checksum
pub fn validate_checksum(indices: &[usize; 24]) -> bool {
    // Convert indices to bits
    let mut bits = Vec::with_capacity(264); // 24 * 11 bits + 8 bits checksum
    for &idx in indices {
        let word_idx = idx & 0x7FF; // Ensure 11-bit value
        for i in (0..11).rev() {
            bits.push((word_idx >> i) & 1);
        }
    }

    // Calculate entropy (first 256 bits = 32 bytes)
    let mut entropy_bytes = [0u8; 32];
    for i in 0..32 {
        for j in 0..8 {
            if bits[i * 8 + j] == 1 {
                entropy_bytes[i] |= 1 << (7 - j);
            }
        }
    }

    // Calculate expected checksum (first 8 bits of SHA256(entropy))
    let hash = Sha256::digest(&entropy_bytes);
    let expected_checksum = hash[0];

    // Extract actual checksum from bits (bits 256-263)
    let mut actual_checksum = 0u8;
    for i in 0..8 {
        if bits[256 + i] == 1 {
            actual_checksum |= 1 << (7 - i);
        }
    }

    expected_checksum == actual_checksum
}

/// Update entropy bits for a specific word position
pub fn update_entropy(entropy: &mut [u8; 33], pos: usize, word_idx: usize) {
    let byte_idx = (pos * 11) / 8;
    let bit_offset = (pos * 11) % 8;
    let val = (word_idx as u32) & 0x7FF;

    // Create a 24-bit chunk from entropy bytes
    let mut chunk = ((entropy[byte_idx] as u32) << 16) | ((entropy[byte_idx + 1] as u32) << 8);
    if byte_idx + 2 < 33 {
        chunk |= entropy[byte_idx + 2] as u32;
    }

    let shift = 24 - 11 - bit_offset;
    let mask = 0x7FF << shift;
    chunk = (chunk & !mask) | (val << shift);

    entropy[byte_idx] = (chunk >> 16) as u8;
    entropy[byte_idx + 1] = (chunk >> 8) as u8;
    if byte_idx + 2 < 33 {
        entropy[byte_idx + 2] = chunk as u8;
    }
}

/// Update entropy with verbose output for debugging
pub fn update_entropy_verbose(entropy: &mut [u8; 33], pos: usize, word_idx: usize, verbose: bool) {
    let byte_idx = (pos * 11) / 8;
    let bit_offset = (pos * 11) % 8;
    let val = (word_idx as u32) & 0x7FF;

    if verbose {
        println!(
            "[VERBOSE] Updating entropy at position {} with word index {}",
            pos, word_idx
        );
        println!(
            "[VERBOSE]   Bit position: byte_idx={}, bit_offset={}, shift={}",
            byte_idx,
            bit_offset,
            24 - 11 - bit_offset
        );
    }

    // Create a 24-bit chunk from entropy bytes
    let mut chunk = ((entropy[byte_idx] as u32) << 16) | ((entropy[byte_idx + 1] as u32) << 8);
    if byte_idx + 2 < 33 {
        chunk |= entropy[byte_idx + 2] as u32;
    }

    if verbose {
        println!(
            "[VERBOSE]   Original chunk: 0x{:06x} (bytes: {:02x} {:02x} {:02x})",
            chunk,
            entropy[byte_idx],
            entropy[byte_idx + 1],
            if byte_idx + 2 < 33 {
                entropy[byte_idx + 2]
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

    entropy[byte_idx] = (chunk >> 16) as u8;
    entropy[byte_idx + 1] = (chunk >> 8) as u8;
    if byte_idx + 2 < 33 {
        entropy[byte_idx + 2] = chunk as u8;
    }

    if verbose && byte_idx + 2 < 33 {
        println!(
            "[VERBOSE]   Updated bytes: {:02x} {:02x} {:02x}",
            entropy[byte_idx],
            entropy[byte_idx + 1],
            entropy[byte_idx + 2]
        );
    }
}

/// Fast checksum validation using pre-computed entropy
pub fn check_checksum_fast(entropy: &[u8; 33]) -> bool {
    let hash = Sha256::digest(&entropy[0..32]);
    entropy[32] == hash[0]
}

/// Convert word indices to entropy bytes (33 bytes: 32 entropy + 1 checksum)
pub fn indices_to_entropy(indices: &[usize; 24]) -> [u8; 33] {
    let mut entropy = [0u8; 33];
    for (pos, &idx) in indices.iter().enumerate() {
        update_entropy(&mut entropy, pos, idx);
    }
    entropy
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_update_entropy() {
        let mut entropy = [0u8; 33];
        // Test setting first word to "abandon" (index 0)
        update_entropy(&mut entropy, 0, 0);
        // The first 11 bits should be 0
        assert_eq!(entropy[0] >> 5, 0); // First 3 bits of first byte
    }

    #[test]
    fn test_check_checksum_fast() {
        // Create a valid entropy+checksum from known wordlist
        // This is a simplified test - in reality we'd need a full valid mnemonic
        let mut entropy = [0u8; 33];
        // For test, we'll set entropy to zeros and calculate proper checksum
        let hash = Sha256::digest(&[0u8; 32]);
        entropy[32] = hash[0];
        assert!(check_checksum_fast(&entropy));
    }
}
