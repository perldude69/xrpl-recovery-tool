use hmac::{Hmac, Mac};
use pbkdf2::pbkdf2;
use secp256k1::{PublicKey, Secp256k1, SecretKey};
use sha2::Sha512;
use zeroize::Zeroize;

use crate::wordlist::BIP39_WORDS;

/// Extended key structure for BIP32/BIP44 derivation
#[derive(Zeroize)]
#[zeroize(drop)]
pub struct ExtendedKey {
    pub priv_key: [u8; 32],
    pub chain_code: [u8; 32],
}

/// Derive XRPL account ID from 24-word mnemonic indices
pub fn derive_account_id(indices: &[usize; 24]) -> [u8; 20] {
    let secp = Secp256k1::new();
    derive_account_id_with_context(indices, &secp)
}

/// Derive XRPL account ID using a provided Secp256k1 context
pub fn derive_account_id_with_context(
    indices: &[usize; 24],
    secp: &Secp256k1<secp256k1::All>,
) -> [u8; 20] {
    // Build mnemonic string
    let mut mnemonic = String::with_capacity(512);
    for (i, &idx) in indices.iter().enumerate() {
        mnemonic.push_str(BIP39_WORDS[idx]);
        if i < 23 {
            mnemonic.push(' ');
        }
    }

    // PBKDF2-HMAC-SHA512 to get seed
    let mut seed = [0u8; 64];
    let _ = pbkdf2::<Hmac<Sha512>>(mnemonic.as_bytes(), b"mnemonic", 2048, &mut seed);

    // HMAC-SHA512 to get master key
    let mut mac = Hmac::<Sha512>::new_from_slice(b"Bitcoin seed").unwrap();
    mac.update(&seed);
    let hmac_out = mac.finalize().into_bytes();

    let mut master = ExtendedKey {
        priv_key: [0u8; 32],
        chain_code: [0u8; 32],
    };
    master.priv_key.copy_from_slice(&hmac_out[..32]);
    master.chain_code.copy_from_slice(&hmac_out[32..64]);

    // BIP44 derivation path: m/44'/144'/0'/0/0
    let m44h = derive_child(&master, 0x80000000 | 44, secp); // 44'
    let m144h = derive_child(&m44h, 0x80000000 | 144, secp); // 144'
    let m0h = derive_child(&m144h, 0x80000000 | 0, secp); // 0'
    let m0 = derive_child(&m0h, 0, secp); // 0 (not hardened)
    let account = derive_child(&m0, 0, secp); // 0 (not hardened)

    // Get compressed public key
    let secret_key = SecretKey::from_slice(&account.priv_key).unwrap();
    let public_key = PublicKey::from_secret_key(secp, &secret_key);

    // SHA256 then RIPEMD160 of compressed public key
    use digest::Digest;
    let sha_hash = sha2::Sha256::digest(&public_key.serialize());
    let ripemd_hash = ripemd::Ripemd160::digest(&sha_hash);
    ripemd_hash.into()
}

/// BIP32 child key derivation
fn derive_child(
    parent: &ExtendedKey,
    index: u32,
    secp: &Secp256k1<secp256k1::All>,
) -> ExtendedKey {
    let mut data = Vec::with_capacity(37);

    if index >= 0x80000000 {
        // Hardened child
        data.push(0x00);
        data.extend_from_slice(&parent.priv_key);
    } else {
        // Non-hardened child - use public key
        let secret_key = SecretKey::from_slice(&parent.priv_key).unwrap();
        let public_key = PublicKey::from_secret_key(secp, &secret_key);
        data.extend_from_slice(&public_key.serialize()[..]); // Compressed public key
    }

    data.extend_from_slice(&index.to_be_bytes());

    // HMAC-SHA512
    let mut mac = Hmac::<Sha512>::new_from_slice(&parent.chain_code).unwrap();
    mac.update(&data);
    let hmac_out = mac.finalize().into_bytes();

    let mut child = ExtendedKey {
        priv_key: [0u8; 32],
        chain_code: [0u8; 32],
    };

    // secp256k1 tweak add
    let secret_key = SecretKey::from_slice(&parent.priv_key).unwrap();
    let tweak = secp256k1::Scalar::from_be_bytes(hmac_out[..32].try_into().unwrap()).unwrap();
    let new_secret = secret_key.add_tweak(&tweak).unwrap();
    child.priv_key.copy_from_slice(&new_secret.secret_bytes());
    child.chain_code.copy_from_slice(&hmac_out[32..64]);

    child
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_ripemd160() {
        use digest::Digest;
        use ripemd::Ripemd160;
        let hash = Ripemd160::digest(&[0u8; 32]);
        assert_eq!(hash.len(), 20);
    }

    #[test]
    fn test_pbkdf2() {
        let mut seed = [0u8; 64];
        let _ = pbkdf2::<Hmac<Sha512>>(b"test", b"mnemonic", 2048, &mut seed);
        // Just ensure it runs without panic
    }
}
