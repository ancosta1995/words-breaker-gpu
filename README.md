# Words Breaker

A command-line tool that attempts to recover a BIP-39 mnemonic seed phrase by testing permutations of known words against a target Bitcoin address.

## Use Case

If you have at least 10 BIP-39 mnemonic words but don't remember which 12 form the phrase, or in which order, this tool tries the arrangements that derive to your known Bitcoin address at a chosen BIP32 path. With 10 to 12 words it fills the gaps from the wordlist. With more than 12 it tries every ordered selection of 12 from that set.

## Prerequisites

- [Rust](https://www.rust-lang.org/tools/install) (1.70 or later recommended)
- An **NVIDIA GPU** plus the **CUDA toolkit** (`nvcc`) — the search runs on the GPU
  by default. The build compiles the CUDA kernels (`src/cuda/kernels.cu`) to PTX
  with `nvcc`. If no CUDA device is present at runtime, the tool falls back to the
  CPU automatically (or pass `--cpu`).

### CUDA library path

`cust` locates the CUDA driver library via `CUDA_LIBRARY_PATH`, which must point at
a CUDA root containing `lib64/` and `include/cuda.h`. On a distro-packaged CUDA
install (`nvcc` in `/usr/bin`) that is `/usr/lib/cuda`, and `.cargo/config.toml`
already sets it. For a standard toolkit install, export your root, e.g.:

```bash
export CUDA_LIBRARY_PATH=/usr/local/cuda
```

## Building

### Windows

```powershell
cargo build --release
```

The binary will be located at `target\release\words-breaker.exe`.

### Linux / macOS

```bash
cargo build --release
```

The binary will be located at `target/release/words-breaker`.

## Usage

Edit `words-breaker.toml` (copy it from `words-breaker.example.toml`) and run that file:

```bash
cp words-breaker.example.toml words-breaker.toml
./target/release/words-breaker words-breaker.toml
```

With no arguments, `./target/release/words-breaker` reads `./words-breaker.toml` when that file exists. `words-breaker.toml` is gitignored so the seed phrase is not committed.

The file sets the address, the BIP32 path of that address, the words, and the language. A `3...` address is treated as BIP49 nested SegWit. `bc1q...` is native SegWit. An address starting with `1` is legacy.

Two word modes:

- **10 to 12 words.** Those words are all in the phrase. Each missing word is taken from the full BIP-39 list.
- **More than 12 words.** The phrase is some ordered selection of 12 words from that set. The others are left out. No other wordlist entries are tried. A word listed twice is a separate entry, so it can appear twice in one phrase.

The same search can still be started from the command line:

```
words-breaker <TARGET_ADDRESS> <WORD1> <WORD2> ... <WORD12> [OPTIONS]
```

### Arguments

| Argument | Description |
|----------|-------------|
| `TARGET_ADDRESS` | Mainnet address (`1...`, `3...`, or `bc1q...`), or a path to a TOML config file |
| `WORD1..WORDN` | At least 10 BIP-39 words. With 10-12, missing words come from the wordlist. With more than 12, every ordered 12-word selection is tried. |

### Options

| Option | Default | Description |
|--------|---------|-------------|
| `-c, --config` | | TOML file with address, path, words, and language |
| `--path` | `m/44'/0'/0'/0/0` | BIP32 path of the target address |
| `-l, --language` | `english` | BIP-39 wordlist language |
| `-t, --threads` | `0` (all cores) | CPU threads (CPU path only) |
| `--cpu` | off | Force the CPU (rayon) search instead of the GPU |
| `--selftest` | | Verify each GPU crypto primitive against the CPU reference and exit |
| `-h, --help` | | Print help |
| `-V, --version` | | Print version |

The search runs on the **GPU by default**, streaming candidates in batches. Each
batch is filtered by BIP-39 checksum on the GPU (a cheap pass that keeps ~1/16 of
candidates), then only the survivors run the full seed/derivation/address
pipeline. Use `--selftest` to confirm the GPU primitives (SHA-256/512, RIPEMD-160,
HMAC, PBKDF2, secp256k1, BIP32) match the reference CPU crates bit-for-bit.

**Supported languages:** `english`, `portuguese`, `spanish`, `french`, `italian`, `czech`, `korean`, `japanese`, `chinese-simplified`, `chinese-traditional`

### Examples

**Windows:**
```powershell
.\target\release\words-breaker.exe 1A1zP1eP5QGefi2DMPTfTL5SLmv7DivfNa abandon ability able about above absent absorb abstract absurd abuse access accident
```

**Linux / macOS:**
```bash
./target/release/words-breaker 1A1zP1eP5QGefi2DMPTfTL5SLmv7DivfNa abandon ability able about above absent absorb abstract absurd abuse access accident
```

**Verify the GPU implementation:**
```bash
./target/release/words-breaker --selftest
```

**With Portuguese wordlist:**
```bash
./target/release/words-breaker 1CfntEjWHwCc7moXnMHUX8QuBJaakAnv8U bexiga bonde curativo nevoeiro mundial vareta urubu megafone cozinha livro surpresa senador -l portuguese
```

## How It Works

1. Streams permutations of the provided words (completing missing words when 10/11
   are given), as compact 12-index arrays — nothing is held fully in memory
2. On the GPU, each candidate is checksum-filtered, then survivors are derived:
   PBKDF2-HMAC-SHA512 seed → the BIP32 path from the config (default
   `m/44'/0'/0'/0/0`) → secp256k1 public key → the 20-byte payload of the
   target address
3. That payload is compared against the target address
4. Stops and outputs the correct phrase when a match is found

## Performance Notes

- 12 known words: 479,001,600 (12!) candidates. 11 known words: 12! × 2048.
  10 known words: (12! / 2) × 2048², with each pair of open positions filled once
- The whole space is streamed and searched (there is no fixed permutation cap)
- Invalid BIP-39 checksums are filtered out cheaply before the expensive work,
  which removes 15/16 of candidates for the cost of one SHA-256

On an RTX 3050 the full 12! space takes a little over 3 minutes, at roughly
2.5M permutations/s (~155k full derivations/s after checksum filtering).

The cost per surviving candidate is dominated by PBKDF2-HMAC-SHA512, whose 2048
iterations are fixed by the BIP-39 spec — measured at ~92% of GPU time, with all
of BIP32 + secp256k1 + hash160 making up the rest. Three things matter most:

1. **PBKDF2 runs entirely in registers.** With `dkLen == 64` every one of the
   4096 SHA-512 compressions per candidate is a single block of fixed layout
   (`W[8] = 0x80…`, `W[9..14] = 0`, `W[15] = 1536`), so the loop carries its
   state and message as `u64` registers instead of streaming bytes through a
   context struct in local memory. This was worth ~6.5x on its own; a generic
   streaming SHA-512 spends more time on local-memory traffic than on hashing.
2. **All three scalar multiplications are fixed-base.** Both non-hardened BIP32
   levels and the final public key are `k*G`, so a precomputed table of multiples
   of G (4-bit windows, built once at startup by `k_init_gtable`) replaces
   double-and-add: 64 point additions and no doublings.
3. **Field inversion uses an addition chain** (255 squarings + 15 multiplies)
   rather than a full exponentiation by `p-2`.

Candidate batches are generated on a producer thread so the CPU-side permutation
stream overlaps with the GPU work rather than running between launches.

## License

MIT
