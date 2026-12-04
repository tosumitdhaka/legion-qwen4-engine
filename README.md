# Legion 5 Pro — Qwen4-35B-A3B Local Inference Engine (`v0.1.2`)

Hardware-tuned local inference runtime and OpenAI-compatible server built on [`llama.cpp`](https://github.com/ggml-org/llama.cpp) for running [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) on a **Lenovo Legion 5 Pro** with:

- **CPU**: [Intel Core Ultra 9 275HX](https://www.intel.com/content/www/us/en/products/sku/242293/intel-core-ultra-9-processor-275hx-36m-cache-up-to-5-40-ghz/specifications.html) (8 Lion Cove P-cores + 16 Skymont E-cores, 24 threads, AVX2, dual-channel DDR5)
- **RAM**: 32 GB DDR5
- **GPU**: [NVIDIA GeForce RTX 5070 Laptop GPU](https://www.notebookcheck.net/Nvidia-GeForce-RTX-5070-Laptop-Benchmarks-and-Specs.934942.0.html) (8 GB GDDR7, 512 GB/s, Blackwell `sm_120`)

## Why This Runs Fast on 8 GB VRAM + 32 GB RAM

[Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) totals ~56–57B parameters, yet is engineered for local hybrid execution:
1. **SSD Engram Offload**: Its 20.5B n-gram Engram table (11.5 GB at `IQ4_NL`) stays memory-mapped on your NVMe SSD via `--load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU`, reading only 16 small slices per token ([Unsloth Qwen4 Guide](https://unsloth.ai/docs/models/qwen4)). That brings `UD-IQ4_XS` down to **20.5 GB resident weights**.
2. **GPU-Resident Attention + MoE Hot-Cache**: All 40 layers' attention (30 Gated DeltaNet + 10 Qwen Sparse Attention), shared experts, routers, `q8_0` KV cache, and the embedded MTP head sit in the RTX 5070's 512 GB/s GDDR7 VRAM (`-ngl 99`), while routed MoE experts stream from DDR5 (`-ncmoe 40`) and hot experts are cached in the remaining ~2.5 GB of VRAM via `--moe-cache-mib 2560`. On 8 GB VRAM + 32 GB RAM systems, this setup reaches **~35–40+ tok/s** ([r/LocalLLaMA 8 GB VRAM benchmark](https://www.reddit.com/r/LocalLLaMA/comments/1ycdxl0/qwen435ba3b_benchmarks_evaluations_ts_stats/)).
3. **Built-In MTP Speculative Decoding**: Every [Unsloth Qwen4 GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) embeds the Multi-Token Prediction head inside split 1, giving ~1.2x–1.35x faster decode with `--spec-type draft-mtp --spec-draft-n-max 2` ([Unsloth MTP Guide](https://unsloth.ai/docs/models/mtp)).
4. **Windows 11 + Blackwell Guardrails**: `setup.ps1` pins `llama-server.exe` to the discrete RTX 5070 (`GpuPreference=2;`) and supports compiling native `sm_120` CUDA kernels ([llama.cpp #22696](https://github.com/ggml-org/llama.cpp/issues/22696)), while `qwen4_engine.py` queries `nvidia-smi` before launch to clamp `--moe-cache-mib` and prevent Windows shared-VRAM spillover.

## Quick Start (Windows 11 PowerShell)

```powershell
git clone https://github.com/tosumitdhaka/legion-qwen4-engine.git
cd legion-qwen4-engine
.\setup.ps1 -Quant UD-IQ4_XS
python .\qwen4_engine.py status
python .\qwen4_engine.py serve --profile balanced
```

- **Web UI**: `http://127.0.0.1:8080`
- **OpenAI API**: `http://127.0.0.1:8080/v1`
- **Terminal Chat** (second window): `python .\qwen4_engine.py chat`
- **Multi-Context TPS Sweep** (`0 / 8K / 32K / 64K / 128K / 256K`):
  ```powershell
  python .\qwen4_engine.py bench --profile balanced --mode context --csv bench_context.csv
  ```
- **Full Benchmark** (thread sweep + multi-context sweep):
  ```powershell
  python .\qwen4_engine.py bench --profile balanced --mode all
  ```

## Profiles (`profiles.json`)

| Profile | Quant | Resident RAM+VRAM | Context | GPU/CPU Split | Best For |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `balanced` | `UD-IQ4_XS` | ~20.5 GB (+11.5 GB SSD) | 32K | `-ncmoe 40`, `2560 MiB` cache | Daily coding, reasoning & chat (default) |
| `max-quality` | `UD-Q4_K_XL` | ~24.1 GB (+11.5 GB SSD) | 32K | `-ncmoe 40`, `2048 MiB` cache | Max 4-bit quality (close heavy browser tabs) |
| `long-context` | `UD-IQ4_XS` | ~20.5 GB (+11.5 GB SSD) | 128K | `-ncmoe 40`, `1536 MiB` cache | Large codebases & long documents |
| `ultra-context` | `UD-IQ4_XS` | ~20.5 GB (+11.5 GB SSD) | 256K | `-ncmoe 40`, `512 MiB` cache | Full-repo / book-length context (close GPU apps) |
| `fast-compact` | `UD-Q3_K_XL` | ~17.5 GB (+11.5 GB SSD) | 32K | `-ncmoe 36`, `2560 MiB` cache | Multitasking with IDE/Docker open |

## Useful Flags

- **Override context size on the fly**:
  ```powershell
  python .\qwen4_engine.py serve --profile balanced --ctx 65536
  ```
- **Disable thinking for fast direct answers** (auto-switches to Qwen4's non-thinking sampling preset: `temp=0.7, top_p=0.80, presence_penalty=1.5`):
  ```powershell
  python .\qwen4_engine.py serve --profile balanced --reasoning off
  ```
- **Enable image/video vision** (requires `-IncludeVision` during setup):
  ```powershell
  python .\qwen4_engine.py serve --profile balanced --vision
  ```
- **Inspect exact raw `llama-server.exe` or `llama-bench.exe` command**:
  ```powershell
  python .\qwen4_engine.py print-cmd --profile ultra-context
  python .\qwen4_engine.py bench --profile balanced --mode context --print-only
  ```

## Troubleshooting

- **Slow generation (<10 tok/s)**: Open Task Manager → Performance → GPU. If Dedicated GPU Memory hits 8.0/8.0 GB and Shared GPU Memory climbs, Windows is spilling VRAM over PCIe. Lower `--moe-cache-mib 1536` or close GPU-accelerated browser tabs.
- **Legion Thermal Mode**: Switch Lenovo Vantage to **Performance Mode** (`Fn + Q` red LED) so the Ultra 9 275HX and RTX 5070 sustain full DDR5/GDDR7 clocks.
- **CUDA DLL mismatch**: If you have both CUDA 12.x and 13.x installed, use the CUDA 12.x prebuilt release or compile with `-BuildFromSource` targeting `CMAKE_CUDA_ARCHITECTURES="120"`.
