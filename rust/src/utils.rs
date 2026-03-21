/// Base58 encoding for XRPL addresses
pub fn base58_encode(data: &[u8]) -> String {
    const ALPHABET: &[u8; 58] = b"rpshnaf39wBUDNEGHJKLM4PQRST7VWXYZ2bcdeCg65jkm8oFqi1tuvAxyz";

    let mut result = Vec::new();
    for &byte in data {
        let mut carry = byte as u32;
        for r_byte in result.iter_mut() {
            carry += (*r_byte as u32) << 8;
            *r_byte = (carry % 58) as u8;
            carry /= 58;
        }
        while carry > 0 {
            result.push((carry % 58) as u8);
            carry /= 58;
        }
    }

    // Add leading zeros
    for &byte in data {
        if byte == 0 {
            result.push(0);
        } else {
            break;
        }
    }

    result.reverse();
    result
        .iter()
        .map(|&i| ALPHABET[i as usize] as char)
        .collect()
}

/// Encode account ID (20 bytes) to XRPL address
pub fn encode_xrpl_address(account_id: &[u8; 20]) -> String {
    use sha2::{Digest, Sha256};

    // 1. Add version byte (0x00 for XRPL accounts)
    let mut data = Vec::with_capacity(25);
    data.push(0x00);
    data.extend_from_slice(account_id);

    // 2. Calculate checksum (first 4 bytes of SHA256(SHA256(data)))
    let hash1 = Sha256::digest(&data);
    let hash2 = Sha256::digest(&hash1);
    data.extend_from_slice(&hash2[0..4]);

    // 3. Base58 encode
    base58_encode(&data)
}

/// Base58 decoding for XRPL addresses
pub fn base58_decode(input: &str) -> Option<Vec<u8>> {
    const ALPHABET: &[u8; 58] = b"rpshnaf39wBUDNEGHJKLM4PQRST7VWXYZ2bcdeCg65jkm8oFqi1tuvAxyz";

    // Create lookup table
    let mut map = [255u8; 256];
    for (i, &c) in ALPHABET.iter().enumerate() {
        map[c as usize] = i as u8;
    }

    let mut bytes = vec![0u8];
    for c in input.chars() {
        let value = map.get(c as usize).copied().unwrap_or(255);
        if value == 255 {
            return None; // Invalid character
        }

        let mut carry = value as u32;
        for byte in bytes.iter_mut() {
            carry += (*byte as u32) * 58;
            *byte = (carry & 0xFF) as u8;
            carry >>= 8;
        }
        while carry > 0 {
            bytes.push((carry & 0xFF) as u8);
            carry >>= 8;
        }
    }

    // Count leading zeros
    let mut zero_count = 0;
    for c in input.chars() {
        if c == ALPHABET[0] as char {
            zero_count += 1;
        } else {
            break;
        }
    }

    // Remove trailing zero if present
    if bytes.len() > 1 && bytes.last() == Some(&0) {
        bytes.pop();
    }

    // Add leading zeros
    for _ in 0..zero_count {
        bytes.push(0);
    }

    // Reverse bytes
    bytes.reverse();
    Some(bytes)
}

/// Decode XRPL address to account ID (20 bytes)
pub fn decode_xrpl_address(address: &str) -> Option<[u8; 20]> {
    let decoded = base58_decode(address)?;
    if decoded.len() < 25 {
        return None;
    }

    let mut account_id = [0u8; 20];
    account_id.copy_from_slice(&decoded[1..21]);
    Some(account_id)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_base58_decode() {
        // Test with a known address (example)
        // This is just a format test
        let result = base58_decode("rHb9CJAWyB4rj91VRWn96DkukG4bwdtyTh");
        assert!(result.is_some());
    }

    #[test]
    fn test_decode_xrpl_address() {
        let result = decode_xrpl_address("rHb9CJAWyB4rj91VRWn96DkukG4bwdtyTh");
        assert!(result.is_some());
        let account_id = result.unwrap();
        assert_eq!(account_id.len(), 20);
    }
}
