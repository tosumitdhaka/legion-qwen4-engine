# Changelog

All notable changes to this project will be documented in this file.

## [0.2.1] - 2026-12-05

### Fixed
- `qwen4_engine.py serve --vision` now fails fast with a clear download command when `mmproj-*.gguf` is missing from `models/`, instead of silently launching `llama-server` in text-only mode.
- Added `--mmproj <path>` CLI override and printed the loaded vision projector filename in the startup banner.

## [0.2.0] - 2026-12-05

### Added
- **Multi-model GGUF support** across `qwen4_engine.py`, `profiles.json`, and `setup.ps1`:
  - Added per-profile capability toggles (`is_moe`, `engram_offload`, `engram_tensor`, `mtp`, `reasoning_supported`, `sampling_preset`) and dynamic profile discovery from `profiles.json`.
  - Added `generic-moe` profile (any sparse MoE GGUF with GPU attention + CPU MoE split and dynamic 8 GB VRAM clamping) and `dense-vram` profile (any dense 4B–14B GGUF running 100% in RTX 5070 VRAM).
  - Added `--model <path.gguf>`, `--hf <user/repo:quant>`, `--alias <name>`, `--no-engram`, and `--no-reasoning` CLI flags to `serve`, `print-cmd`, and `bench`.
  - Added `-HfRepo`, `-IncludePattern`, and `-SkipBinaryInstall` parameters to `setup.ps1` for downloading any Hugging Face GGUF repo into `models/`.

## [0.1.4] - 2026-12-04

### Fixed
- Added `--load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU` to `llama-bench` commands in `qwen4_engine.py` so the 11.5 GB Engram table stays lazy-mapped on NVMe SSD during benchmarks (preventing 99% RAM saturation on 32 GB laptops).

### Changed
- Expanded default `bench --mode threads` sweep from `8,12,16` to `8,12,16,20` while keeping `threads: 12` in `profiles.json` as the responsive daily-driver default.
- Added verified Lenovo Legion 5 Pro benchmark results (`llama.cpp b12977`, CUDA 12.4, `UD-IQ4_XS`) to `README.md`.

## [0.1.3] - 2026-12-04

### Fixed
- Fixed `setup.ps1` prebuilt release resolver for `ggml-org/llama.cpp`'s new release layout (`/releases/latest` -> `nightly-tag.txt` -> nightly binary tag) and added matching `cudart-llama-bin-win-cuda-12.*-x64.zip` DLL download.
- Added `-CudaVersion` (`12` default, or `13`) parameter to `setup.ps1` and silenced PowerShell 5.1's `Invoke-WebRequest` progress bar for fast downloads.

## [0.1.2] - 2026-12-04

### Added
- Added `262144` (256K) to the default multi-context TPS benchmark sweep (`0, 8192, 32768, 65536, 131072, 262144`).
- Added `ultra-context` profile in `profiles.json` (`UD-IQ4_XS`, 256K context, `q8_0` KV cache, `512 MiB` GPU MoE cache).

## [0.1.1] - 2026-12-04

### Added
- Multi-context TPS benchmark sweep in `qwen4_engine.py bench` (`--mode context`, `--mode threads`, `--mode all`, `--depths`, `--kv-type`, `--csv`, `--print-only`).

## [0.1.0] - 2026-12-04

### Added
- Initial Lenovo Legion 5 Pro Qwen4-35B-A3B Windows 11 inference engine (`qwen4_engine.py`, `profiles.json`, `setup.ps1`, `start.bat`).
