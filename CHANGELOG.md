# Changelog

All notable changes to this project will be documented in this file.

## [0.1.4] - 2026-12-04

### Fixed
- Added `--load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU` to `llama-bench` commands in `qwen4_engine.py` so the 11.5 GB Engram table stays lazy-mapped on NVMe SSD during benchmarks (preventing 99% RAM saturation on 32 GB laptops).

### Changed
- Expanded default `bench --mode threads` sweep from `8,12,16` to `8,12,16,20` while keeping `threads: 12` in `profiles.json` as the responsive daily-driver default.
- Added verified Lenovo Legion 5 Pro benchmark results (`llama.cpp b12977`, CUDA 12.4, `UD-IQ4_XS`) to `README.md`.

## [0.1.3] - 2026-12-04

### Fixed
- Fixed `setup.ps1` prebuilt release resolver for `ggml-org/llama.cpp`'s new release layout: `/releases/latest` (e.g., `v1.1.1`) now points to the nightly binary tag via `nightly-tag.txt` (e.g., `b12977`). `setup.ps1` now follows `nightly-tag.txt` (with fallback to recent releases) to fetch both `llama-*-bin-win-cuda-12.*-x64.zip` and the matching `cudart-llama-bin-win-cuda-12.*-x64.zip` runtime DLLs.
- Added `-CudaVersion` (`12` default, or `13`) parameter to `setup.ps1` and silenced PowerShell 5.1's `Invoke-WebRequest` progress bar for fast downloads.

## [0.1.2] - 2026-12-04

### Added
- Added `262144` (256K) to the default multi-context TPS benchmark sweep (`0, 8192, 32768, 65536, 131072, 262144`).
- Added `ultra-context` profile in `profiles.json` (`UD-IQ4_XS`, 256K context, `q8_0` KV cache, `512 MiB` GPU MoE cache) with updated VRAM baseline clamping for 256K runs on 8 GB VRAM.

## [0.1.1] - 2026-12-04

### Added
- Multi-context TPS benchmark sweep in `qwen4_engine.py bench`: sweeps KV depths `0, 8192, 32768, 65536, 131072` (`--mode context`, `--mode threads`, `--mode all`) using `llama-bench` `-d` depth prefill and matched `-ctk`/`-ctv` KV quantization.
- Added `--depths`, `--threads-list`, `--kv-type` (`f16`/`q8_0`/`q4_0`), `--repetitions`, `--format`, `--csv <path>`, and `--print-only` options to `bench`.

## [0.1.0] - 2026-12-04

### Added
- Hardware-tuned `llama.cpp` launcher and server manager (`qwen4_engine.py`, zero external Python dependencies) for Lenovo Legion 5 Pro (Intel Core Ultra 9 275HX, 32 GB DDR5, RTX 5070 8 GB GDDR7 `sm_120`, Windows 11).
- Four curated hardware profiles in `profiles.json`: `balanced` (`UD-IQ4_XS`, 32K), `max-quality` (`UD-Q4_K_XL`, 32K), `long-context` (`UD-IQ4_XS`, 128K), and `fast-compact` (`UD-Q3_K_XL`, 32K).
- NVMe SSD Engram offload (`--load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU`) and dynamic `nvidia-smi` VRAM budgeting with automatic `--moe-cache-mib` clamping to prevent Windows shared-VRAM spillover.
- Built-in Multi-Token Prediction (MTP) speculative decoding (`--spec-type draft-mtp --spec-draft-n-max 2`), reasoning-effort control (`xhigh`/`high`/`low`/`off`), automatic Qwen4 sampling presets, and optional vision (`mmproj-BF16.gguf`) and `Q8_0` Engram (`--ple`) support.
- Windows 11 setup & Blackwell `sm_120` builder (`setup.ps1`) with automatic discrete GPU pinning (`UserGpuPreferences`), quick-start launcher (`start.bat`), streaming terminal `chat`, and `bench` thread-sweep mode.
