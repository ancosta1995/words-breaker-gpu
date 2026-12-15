//! Search settings from the command line or a TOML file.
//!
//! The file carries the address the phrase must produce, the BIP32 path of that
//! address, the known words, and the wordlist language.

use anyhow::{Context, Result};
use bip39::Language;
use bitcoin::address::{Address, NetworkChecked, NetworkUnchecked};
use bitcoin::bip32::{ChildNumber, DerivationPath};
use bitcoin::hashes::{hash160, Hash};
use bitcoin::{Network, PublicKey};
use serde::Deserialize;
use std::fs;
use std::path::Path;

/// Matches `MAX` depth walked by `seed_to_hash160` in the CUDA kernel.
pub const MAX_PATH_DEPTH: usize = 16;

pub const DEFAULT_PATH: &str = "m/44'/0'/0'/0/0";

/// What the derived public key is compared against.
///
/// `kind` 0 is HASH160 of the compressed public key (legacy P2PKH and native
/// SegWit P2WPKH). `kind` 1 is HASH160 of the BIP49 redeem script
/// `OP_0 PUSH20 <pubkey hash>` (nested SegWit, addresses starting with `3`).
pub struct Target {
    pub address: Address<NetworkChecked>,
    pub hash: [u8; 20],
    pub kind: u32,
    pub kind_label: &'static str,
}

pub struct SearchRequest {
    pub words: Vec<String>,
    pub language: Language,
    pub target: Target,
    pub path: DerivationPath,
    pub path_indices: Vec<u32>,
    pub cpu: bool,
    pub threads: usize,
}

/// CLI values that replace the same field from a config file when present.
pub struct Overrides {
    pub language: Option<String>,
    pub path: Option<String>,
    pub threads: Option<usize>,
    pub cpu: bool,
}

#[derive(Deserialize)]
struct RawConfig {
    address: String,
    #[serde(default)]
    path: Option<String>,
    #[serde(default)]
    language: Option<String>,
    words: WordsField,
    #[serde(default)]
    cpu: bool,
    #[serde(default)]
    threads: usize,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum WordsField {
    List(Vec<String>),
    Phrase(String),
}

impl WordsField {
    fn into_words(self) -> Vec<String> {
        match self {
            WordsField::List(words) => words
                .into_iter()
                .map(|w| w.trim().to_string())
                .filter(|w| !w.is_empty())
                .collect(),
            WordsField::Phrase(phrase) => phrase.split_whitespace().map(str::to_string).collect(),
        }
    }
}

pub fn load(path: &Path, over: &Overrides) -> Result<SearchRequest> {
    let text = fs::read_to_string(path)
        .with_context(|| format!("could not read config {}", path.display()))?;
    let raw: RawConfig = toml::from_str(&text)
        .with_context(|| format!("could not parse config {}", path.display()))?;
    println!("Config: {}", path.display());
    build_request(
        &raw.address,
        raw.words.into_words(),
        over.language.as_deref().or(raw.language.as_deref()),
        over.path.as_deref().or(raw.path.as_deref()),
        over.cpu || raw.cpu,
        over.threads.unwrap_or(raw.threads),
    )
}

pub fn from_cli(
    address: &str,
    words: Vec<String>,
    language: Option<&str>,
    path: Option<&str>,
    cpu: bool,
    threads: usize,
) -> Result<SearchRequest> {
    build_request(address, words, language, path, cpu, threads)
}

fn build_request(
    address: &str,
    words: Vec<String>,
    language: Option<&str>,
    path: Option<&str>,
    cpu: bool,
    threads: usize,
) -> Result<SearchRequest> {
    let address = address.trim();
    anyhow::ensure!(!address.is_empty(), "address is empty");
    anyhow::ensure!(
        words.len() >= 10,
        "expected at least 10 words, got {}. Use 10-12 words to fill the gaps from the wordlist, or more than 12 to try every 12-word selection from that set",
        words.len()
    );
    let target = parse_target(address)?;
    let (path, path_indices) = parse_path(path.unwrap_or(DEFAULT_PATH))?;
    let language = parse_language(language.unwrap_or("english"))?;
    Ok(SearchRequest {
        words,
        language,
        target,
        path,
        path_indices,
        cpu,
        threads,
    })
}

pub fn parse_target(address: &str) -> Result<Target> {
    let unchecked = address
        .trim()
        .parse::<Address<NetworkUnchecked>>()
        .context("invalid Bitcoin address")?;
    let address = unchecked
        .require_network(Network::Bitcoin.into())
        .context("only mainnet addresses are supported")?;
    let script = address.script_pubkey();
    let bytes = script.as_bytes();
    let (hash, kind, kind_label) = if is_p2pkh(bytes) {
        (copy_hash(&bytes[3..23]), 0, "legacy P2PKH")
    } else if is_p2wpkh(bytes) {
        (copy_hash(&bytes[2..22]), 0, "native SegWit P2WPKH")
    } else if is_p2sh(bytes) {
        (copy_hash(&bytes[2..22]), 1, "nested SegWit P2SH-P2WPKH")
    } else {
        anyhow::bail!(
            "unsupported address type. Use a legacy (1...), nested SegWit (3...), or native SegWit (bc1q...) address"
        );
    };
    Ok(Target {
        address,
        hash,
        kind,
        kind_label,
    })
}

fn is_p2pkh(bytes: &[u8]) -> bool {
    bytes.len() == 25
        && bytes[0] == 0x76
        && bytes[1] == 0xa9
        && bytes[2] == 0x14
        && bytes[23] == 0x88
        && bytes[24] == 0xac
}

fn is_p2wpkh(bytes: &[u8]) -> bool {
    bytes.len() == 22 && bytes[0] == 0x00 && bytes[1] == 0x14
}

fn is_p2sh(bytes: &[u8]) -> bool {
    bytes.len() == 23 && bytes[0] == 0xa9 && bytes[1] == 0x14 && bytes[22] == 0x87
}

fn copy_hash(bytes: &[u8]) -> [u8; 20] {
    let mut hash = [0u8; 20];
    hash.copy_from_slice(bytes);
    hash
}

/// HASH160 committed to by `kind`, for a compressed BIP32 public key.
pub fn derived_payload(pubkey: &PublicKey, kind: u32) -> [u8; 20] {
    let h160 = pubkey.pubkey_hash().to_byte_array();
    if kind == 0 {
        return h160;
    }
    let mut redeem = [0u8; 22];
    redeem[0] = 0x00;
    redeem[1] = 0x14;
    redeem[2..].copy_from_slice(&h160);
    hash160::Hash::hash(&redeem).to_byte_array()
}

pub fn parse_path(path: &str) -> Result<(DerivationPath, Vec<u32>)> {
    let path: DerivationPath = path
        .trim()
        .parse()
        .with_context(|| format!("invalid BIP32 path '{path}'"))?;
    let indices: Vec<u32> = path.as_ref().iter().copied().map(child_index).collect();
    anyhow::ensure!(
        indices.len() <= MAX_PATH_DEPTH,
        "derivation path is deeper than {MAX_PATH_DEPTH} levels"
    );
    Ok((path, indices))
}

fn child_index(child: ChildNumber) -> u32 {
    match child {
        ChildNumber::Normal { index } => index,
        ChildNumber::Hardened { index } => index | 0x8000_0000,
    }
}

pub fn parse_language(lang: &str) -> Result<Language> {
    match lang.to_lowercase().as_str() {
        "english" => Ok(Language::English),
        "portuguese" => Ok(Language::Portuguese),
        "spanish" => Ok(Language::Spanish),
        "french" => Ok(Language::French),
        "italian" => Ok(Language::Italian),
        "czech" => Ok(Language::Czech),
        "korean" => Ok(Language::Korean),
        "japanese" => Ok(Language::Japanese),
        "chinese-simplified" => Ok(Language::SimplifiedChinese),
        "chinese-traditional" => Ok(Language::TraditionalChinese),
        _ => anyhow::bail!(
            "unknown language: {lang}. Supported: english, portuguese, spanish, french, italian, czech, korean, japanese, chinese-simplified, chinese-traditional"
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bitcoin::script::ScriptBuf;
    use bitcoin::secp256k1::{Secp256k1, SecretKey};
    use bitcoin::CompressedPublicKey;

    fn sample_keys() -> (PublicKey, CompressedPublicKey) {
        let secp = Secp256k1::new();
        let sk = SecretKey::from_slice(&[0x11; 32]).unwrap();
        let compressed = CompressedPublicKey(sk.public_key(&secp));
        (PublicKey::new(compressed.0), compressed)
    }

    #[test]
    fn default_path_indices_set_the_hardened_bit() {
        let (_, idx) = parse_path("m/44'/0'/0'/0/1").unwrap();
        assert_eq!(idx, vec![0x8000_002C, 0x8000_0000, 0x8000_0000, 0, 1]);
    }

    #[test]
    fn master_path_has_no_indices() {
        let (_, idx) = parse_path("m").unwrap();
        assert!(idx.is_empty());
    }

    #[test]
    fn address_kinds_match_the_payload_derivation() {
        let (pk, compressed) = sample_keys();
        let h160 = derived_payload(&pk, 0);

        let p2pkh = Address::p2pkh(&pk, Network::Bitcoin);
        let target = parse_target(&p2pkh.to_string()).unwrap();
        assert_eq!(target.kind, 0);
        assert_eq!(target.hash, h160);

        let p2wpkh = Address::p2wpkh(&compressed, Network::Bitcoin);
        let target = parse_target(&p2wpkh.to_string()).unwrap();
        assert_eq!(target.kind, 0);
        assert_eq!(target.hash, h160);

        let wpkh = pk.wpubkey_hash().unwrap();
        let redeem = ScriptBuf::new_p2wpkh(&wpkh);
        let p2sh = Address::p2sh(&redeem, Network::Bitcoin).unwrap();
        let target = parse_target(&p2sh.to_string()).unwrap();
        assert_eq!(target.kind, 1);
        assert_eq!(target.hash, derived_payload(&pk, 1));
        assert_ne!(target.hash, h160);
    }

    #[test]
    fn config_accepts_a_word_list_or_a_phrase() {
        let list = r#"
            address = "1A1zP1eP5QGefi2DMPTfTL5SLmv7DivfNa"
            path = "m/84'/0'/0'/0/0"
            language = "Portuguese"
            words = ["one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"]
        "#;
        let raw: RawConfig = toml::from_str(list).unwrap();
        assert_eq!(raw.words.into_words().len(), 10);

        let phrase = r#"
            address = "1A1zP1eP5QGefi2DMPTfTL5SLmv7DivfNa"
            words = "a b c d e f g h i j k"
        "#;
        let raw: RawConfig = toml::from_str(phrase).unwrap();
        assert_eq!(raw.words.into_words().len(), 11);
        assert!(raw.path.is_none());
        assert!(!raw.cpu);
    }

    #[test]
    fn twelve_or_more_words_are_accepted_and_fewer_than_ten_are_not() {
        let address = "1A1zP1eP5QGefi2DMPTfTL5SLmv7DivfNa";
        let thirteen: Vec<String> = (0..13).map(|i| format!("w{i}")).collect();
        let req = build_request(address, thirteen, Some("english"), None, false, 0).unwrap();
        assert_eq!(req.words.len(), 13);

        let nine: Vec<String> = (0..9).map(|i| format!("w{i}")).collect();
        match build_request(address, nine, None, None, false, 0) {
            Err(err) => assert!(err.to_string().contains("at least 10")),
            Ok(_) => panic!("nine words should be rejected"),
        }
    }
}
