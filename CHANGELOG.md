# Changelog

All notable changes to this project will be documented in this file.

## [0.2.2] - 2026-12-05

### Changed
- **0-VRAM Vision by default**: `--vision` / `--mmproj` now passes `--no-mmproj-offload` to keep the vision projector on CPU at 0 VRAM cost (preserving ~950 MiB of RTX 5070 GDDR7 for `--moe-cache-mib`). Pass `--mmproj-gpu` to offload vision to GPU.
- **Faster prefill & bounded prompt cache**: Raised default batch/ubatch across profiles to `-b 2048 -ub 1024` and added `--cache-ram 2048` (configurable via `--cache-ram <MiB>`).
- **Upgraded `ultra-context` (256K) profile**: Switched 256K KV cache to `q4_0/q4_0` (~1.4 GB instead of ~2.8 GB), raising its GPU MoE cache from `512 MiB` to `1536 MiB`.

## [0.2.1] - 2026-12-05

### Fixed
- `qwen4_engine.py serve --vision` now fails fast with a clear download command when `mmproj-*.gguf` is missing from `models/`, instead of silently launching `llama-server` in text-only mode.
- Added `--mmproj <path>` CLI override and printed the loaded vision projector filename in the startup banner.

## [0.2.0] - 2026-12-05

### Added
- Multi-model GGUF support (`generic-moe`, `dense-vram`, `--model`, `--hf`, `--alias`, `--no-engram`, `--no-reasoning`, per-profile capability flags, and `-HfRepo`/`-IncludePattern`/`-SkipBinaryInstall` in `setup.ps1`).

## [0.1.4] - 2026-12-04

### Fixed
- Added `--load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU` to `llama-bench` commands and expanded default thread sweep to `8,12,16,20`.

## [0.1.3] - 2026-12-04

### Fixed
- Fixed `setup.ps1` prebuilt release resolver for `ggml-org/llama.cpp` `nightly-tag.txt` and matching `cudart` DLLs.

## [0.1.2] - 2026-12-04

### Added
- Added `262144` (256K) context depth and `ultra-context` profile.

## [0.1.1] - 2026-12-04

### Added
- Multi-context TPS benchmark sweep (`--mode context`, `--depths`, `--kv-type`, `--csv`, `--print-only`).

## [0.1.0] - 2026-12-04

### Added
- Initial Lenovo Legion 5 Pro Qwen4-35B-A3B Windows 11 inference engine.
