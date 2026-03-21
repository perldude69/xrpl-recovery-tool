pub mod bip39;
pub mod fast_pbkdf2;
#[cfg(feature = "gpu")]
pub mod gpu;
pub mod key_derivation;
pub mod recovery;
pub mod template_entropy;
pub mod utils;
pub mod wordlist;

pub use recovery::{RecoveryConfig, RecoveryEngine, RecoveryResult};
pub use wordlist::BIP39_WORDS;

use anyhow::Result;

/// Initialize the recovery engine with default configuration
pub fn init_recovery() -> Result<RecoveryEngine> {
    Ok(RecoveryEngine::new())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_wordlist_length() {
        assert_eq!(wordlist::BIP39_WORDS.len(), 2048);
    }

    #[test]
    fn test_wordlist_contains_expected_words() {
        assert_eq!(wordlist::BIP39_WORDS[0], "abandon");
        assert_eq!(wordlist::BIP39_WORDS[2047], "zoo");
    }
}
