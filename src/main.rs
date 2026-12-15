use anyhow::{Context, Result};
use bip39::{Language, Mnemonic};
use bitcoin::bip32::Xpriv;
use bitcoin::secp256k1::Secp256k1;
use bitcoin::{Network, PublicKey};
use clap::Parser;
use rayon::iter::ParallelBridge;
use rayon::prelude::*;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Instant;

mod candidates;
mod config;
mod gpu;

#[derive(Parser, Debug)]
#[command(
    about = "Try BIP-39 word arrangements to match a Bitcoin address. \
10-12 words fill the gaps from the wordlist; more than 12 tries every 12-word selection. \
Settings can come from a TOML file: words-breaker words-breaker.toml",
    version
)]
struct Args {
    /// Target address, or a path to a TOML config file.
    /// Optional when --selftest is given or ./words-breaker.toml exists.
    target_address: Option<String>,

    /// 10 or more words. With 10-12, missing words come from the BIP-39 list.
    /// With more than 12, every ordered 12-word selection from the set is tried.
    words: Vec<String>,

    /// TOML file with address, path, words, and language.
    #[arg(long, short = 'c')]
    config: Option<PathBuf>,

    /// BIP32 path of the address. Defaults to m/44'/0'/0'/0/0, or to the config file.
    #[arg(long)]
    path: Option<String>,

    /// BIP-39 wordlist language. Defaults to english, or to the config file.
    #[arg(long, short)]
    language: Option<String>,

    /// Number of CPU threads. Defaults to all cores, or to the config file.
    #[arg(long, short)]
    threads: Option<usize>,

    /// Verify each GPU crypto primitive against the CPU reference and exit.
    #[arg(long)]
    selftest: bool,

    /// Force the CPU (rayon) search instead of the GPU. The GPU is used by
    /// default when a CUDA device is available.
    #[arg(long)]
    cpu: bool,
}

fn main() -> Result<()> {
    let args = Args::parse();

    if args.selftest {
        println!("Running GPU primitive selftests...");
        let ok = gpu::run_selftest()?;
        if ok {
            println!("All selftests passed.");
            return Ok(());
        } else {
            anyhow::bail!("One or more selftests FAILED");
        }
    }

    let req = resolve(args)?;
    println!(
        "Address: {} ({})",
        req.target.address, req.target.kind_label
    );
    println!("Path: {}", req.path);
    let start = Instant::now();

    // GPU by default; fall back to CPU if no CUDA device or on --cpu.
    let found = if req.cpu {
        run_cpu_search(&req)?
    } else {
        match search_permutations_gpu(&req) {
            Ok(found) => found,
            Err(e) => {
                eprintln!("GPU search unavailable ({e:#}); falling back to CPU.");
                run_cpu_search(&req)?
            }
        }
    };
    let elapsed = start.elapsed();

    if !found {
        println!(
            "Exhausted all permutations without a match (elapsed: {:?})",
            elapsed
        );
    }

    Ok(())
}

fn resolve(args: Args) -> Result<config::SearchRequest> {
    let over = config::Overrides {
        language: args.language.clone(),
        path: args.path.clone(),
        threads: args.threads,
        cpu: args.cpu,
    };
    if let Some(path) = &args.config {
        anyhow::ensure!(
            args.target_address.is_none() && args.words.is_empty(),
            "pass a config file or an address and words, not both"
        );
        anyhow::ensure!(path.is_file(), "config file not found: {}", path.display());
        return config::load(path, &over);
    }
    if let Some(first) = args.target_address.as_deref() {
        let path = Path::new(first);
        if path.is_file() {
            anyhow::ensure!(
                args.words.is_empty(),
                "pass a config file or an address and words, not both"
            );
            return config::load(path, &over);
        }
    } else if args.words.is_empty() && Path::new("words-breaker.toml").is_file() {
        return config::load(Path::new("words-breaker.toml"), &over);
    }

    let address = args.target_address.as_deref().context(
        "missing target address. Pass an address and at least 10 words, or run:\n  \
         words-breaker words-breaker.toml\n\
         Copy words-breaker.example.toml to words-breaker.toml and edit it.",
    )?;
    config::from_cli(
        address,
        args.words,
        over.language.as_deref(),
        over.path.as_deref(),
        over.cpu,
        over.threads.unwrap_or(0),
    )
}

/// Configures the rayon pool and runs the CPU search.
fn run_cpu_search(req: &config::SearchRequest) -> Result<bool> {
    let num_threads = if req.threads == 0 {
        num_cpus::get()
    } else {
        req.threads
    };
    // build_global can only be called once; ignore an already-initialized pool.
    let _ = rayon::ThreadPoolBuilder::new()
        .num_threads(num_threads)
        .build_global();
    println!("Using CPU with {} threads", num_threads);
    search_permutations_parallel(req)
}

/// GPU equivalent of `search_permutations_parallel`. Maps the supplied words to
/// BIP-39 indices, streams candidates to the GPU in batches, and reports a hit.
fn search_permutations_gpu(req: &config::SearchRequest) -> Result<bool> {
    let gpu = gpu::Gpu::new()?;
    println!("Using GPU (CUDA)");

    let language = req.language;
    let words = &req.words;
    let wordlist: &'static [&'static str] = language.words_by_prefix("");
    let gpu_wordlist = gpu::GpuWordlist::new(wordlist)?;
    let known_idx = known_indices(words, wordlist, &language)?;
    let (total, pool) = search_plan(words.len(), wordlist.len())?;
    println!(
        "Searching {} candidates on GPU (streamed)...",
        format_number(total)
    );

    let candidates = index_stream(known_idx, wordlist.len(), pool);
    let batch_size = 1 << 20;
    let hit = gpu.search(
        candidates,
        &gpu_wordlist,
        &req.target.hash,
        &req.path_indices,
        req.target.kind,
        batch_size,
    )?;

    match hit {
        Some(h) => {
            let phrase: Vec<&str> = h.indices.iter().map(|&i| wordlist[i as usize]).collect();
            let phrase = phrase.join(" ");
            println!("Found matching mnemonic: {}", phrase);
            report_word_diff(words, &phrase, pool);
            println!("Candidate index (0-based): {}", h.global_index);
            println!("Derived address: {}", req.target.address);
            Ok(true)
        }
        None => Ok(false),
    }
}

pub fn format_number(n: usize) -> String {
    if n >= 1_000_000_000 {
        format!("{:.1}G", n as f64 / 1_000_000_000.0)
    } else if n >= 1_000_000 {
        format!("{:.1}M", n as f64 / 1_000_000.0)
    } else if n >= 1_000 {
        format!("{:.1}K", n as f64 / 1_000.0)
    } else {
        n.to_string()
    }
}

fn search_permutations_parallel(req: &config::SearchRequest) -> Result<bool> {
    let language = req.language;
    let words = &req.words;
    let derivation_path = req.path.clone();
    let target_hash = req.target.hash;
    let addr_kind = req.target.kind;
    let target_str = req.target.address.to_string();

    // Create shared Secp256k1 context (thread-safe)
    let secp = Arc::new(Secp256k1::new());

    // `words_by_prefix("")` matches every word, so it yields the full wordlist.
    let wordlist: &'static [&'static str] = language.words_by_prefix("");
    let (total, pool) = search_plan(words.len(), wordlist.len())?;
    println!(
        "Searching {} candidates (streamed, not held in memory)...",
        format_number(total)
    );
    let _ = io::stdout().flush();

    // Same index stream as the GPU search, joined back into phrases. Nothing
    // is collected up front, so memory stays flat regardless of how many
    // candidates exist.
    let known_idx = known_indices(words, wordlist, &language)?;
    let candidates = index_stream(known_idx, wordlist.len(), pool).map(move |idx| {
        let mut phrase = String::new();
        for (n, i) in idx.into_iter().enumerate() {
            if n > 0 {
                phrase.push(' ');
            }
            phrase.push_str(wordlist[i as usize]);
        }
        phrase
    });

    let counter = Arc::new(AtomicUsize::new(0));
    let found = Arc::new(AtomicBool::new(false));
    let found_phrase = Arc::new(std::sync::Mutex::new(String::new()));
    let found_index = Arc::new(AtomicUsize::new(0));

    candidates.par_bridge().for_each(|phrase| {
        if found.load(Ordering::Relaxed) {
            return;
        }

        let i = counter.fetch_add(1, Ordering::Relaxed);
        if i % 100000 == 0 && i > 0 {
            println!("Checked {} candidates...", format_number(i));
            let _ = io::stdout().flush();
        }

        let mnemonic = match Mnemonic::parse_in_normalized(language, &phrase) {
            Ok(m) => m,
            Err(_) => return,
        };

        let seed = mnemonic.to_seed("");

        let master_xprv = match Xpriv::new_master(Network::Bitcoin, &seed) {
            Ok(x) => x,
            Err(_) => return,
        };

        let child_xprv = match master_xprv.derive_priv(&secp, &derivation_path) {
            Ok(x) => x,
            Err(_) => return,
        };

        let child_priv = child_xprv.private_key;
        let child_pub = PublicKey::new(child_priv.public_key(&secp));
        let payload = config::derived_payload(&child_pub, addr_kind);

        if payload == target_hash {
            found.store(true, Ordering::SeqCst);
            found_index.store(i, Ordering::SeqCst);
            let mut fp = found_phrase.lock().unwrap();
            *fp = phrase;
        }
    });

    if found.load(Ordering::SeqCst) {
        let fp = found_phrase.lock().unwrap();
        let idx = found_index.load(Ordering::SeqCst);
        println!("Found matching mnemonic: {}", *fp);
        report_word_diff(words, &fp, pool);
        println!("Candidate index (0-based): {}", idx);
        println!("Derived address: {}", target_str);
        Ok(true)
    } else {
        Ok(false)
    }
}

/// `pool` is the more-than-12 mode: every ordered 12-word selection. Otherwise
/// the 10-12 mode fills the gaps from the wordlist.
fn search_plan(word_count: usize, wordlist_len: usize) -> Result<(usize, bool)> {
    if word_count > 12 {
        let total = candidates::total_ordered_selections(word_count, 12).context(
            "too many candidate words; the number of 12-word selections does not fit in a counter",
        )?;
        println!(
            "Got {} candidate words; trying every ordered selection of 12 ({} left out of each phrase).",
            word_count,
            word_count - 12
        );
        Ok((total, true))
    } else {
        let missing = 12 - word_count;
        if missing > 0 {
            println!(
                "Got {} words; completing {} missing word(s) from the {}-word BIP-39 list.",
                word_count, missing, wordlist_len
            );
        }
        Ok((
            candidates::total_candidates(word_count, wordlist_len, missing),
            false,
        ))
    }
}

fn index_stream(
    known_idx: Vec<u16>,
    wordlist_len: usize,
    pool: bool,
) -> Box<dyn Iterator<Item = [u16; 12]> + Send> {
    if pool {
        Box::new(candidates::stream_pool(known_idx))
    } else {
        Box::new(candidates::stream(known_idx, wordlist_len))
    }
}

fn report_word_diff(words: &[String], phrase: &str, pool: bool) {
    if pool {
        let unused = words_left_out(words, phrase);
        if !unused.is_empty() {
            println!("Unused word(s): {}", unused.join(" "));
        }
    } else if words.len() < 12 {
        let recovered = recovered_words(words, phrase);
        println!("Recovered missing word(s): {}", recovered.join(" "));
    }
}

/// Words from `pool` that do not appear in `phrase`, as a multiset difference.
fn words_left_out(pool: &[String], phrase: &str) -> Vec<String> {
    let mut used: Vec<String> = phrase.split_whitespace().map(str::to_string).collect();
    let mut unused = Vec::new();
    for word in pool {
        if let Some(pos) = used.iter().position(|got| got == word) {
            used.remove(pos);
        } else {
            unused.push(word.clone());
        }
    }
    unused
}

/// Maps each supplied word to its BIP-39 index. Both searches consume the same
/// index stream from `candidates`.
fn known_indices(words: &[String], wordlist: &[&str], language: &Language) -> Result<Vec<u16>> {
    let mut known_idx = Vec::with_capacity(words.len());
    for w in words {
        let pos = wordlist
            .iter()
            .position(|x| *x == w)
            .with_context(|| format!("Word '{w}' is not in the {language} BIP-39 wordlist"))?;
        known_idx.push(pos as u16);
    }
    Ok(known_idx)
}

/// Returns the words in `phrase` that were not part of the originally supplied
/// `known` words (i.e. the words recovered from the wordlist), as a multiset
/// difference.
fn recovered_words(known: &[String], phrase: &str) -> Vec<String> {
    let mut remaining: Vec<String> = known.to_vec();
    let mut recovered = Vec::new();
    for word in phrase.split_whitespace() {
        if let Some(pos) = remaining.iter().position(|k| k == word) {
            remaining.remove(pos);
        } else {
            recovered.push(word.to_string());
        }
    }
    recovered
}
