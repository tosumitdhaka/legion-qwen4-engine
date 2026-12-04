# Legion 5 Pro — Qwen4-35B-A3B Local Inference Engine (`v0.1.4`)

Hardware-tuned local inference runtime and OpenAI-compatible server built on [`llama.cpp`](https://github.com/ggml-org/llama.cpp) for running [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) (56.4B total: 35B MoE + 20.5B Engram + MTP) on a **Lenovo Legion 5 Pro** with **8 GB VRAM + 32 GB RAM**:

- **CPU**: [Intel Core Ultra 9 275HX](https://www.intel.com/content/www/us/en/products/sku/242293/intel-core-ultra-9-processor-275hx-36m-cache-up-to-5-40-ghz/specifications.html) (8 Lion Cove P-cores + 16 Skymont E-cores, 24 threads, AVX2, dual-channel DDR5)
- **RAM**: 32 GB DDR5
- **GPU**: [NVIDIA GeForce RTX 5070 Laptop GPU](https://www.notebookcheck.net/Nvidia-GeForce-RTX-5070-Laptop-Benchmarks-and-Specs.934942.0.html) (8 GB GDDR7, 512 GB/s, Blackwell `sm_120`)

## Verified Benchmarks (Lenovo Legion 5 Pro, Windows 11)

Measured on `llama.cpp` [`b12977`](https://github.com/ggml-org/llama.cpp/releases/tag/b12977) (CUDA 12.4) with `unsloth/Qwen4-35B-A3B-GGUF` (`UD-IQ4_XS`, 4.25 bpw, `-ngl 99 -ncmoe 40 --load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU -fa 1 -ctk q8_0 -ctv q8_0`):

### Multi-Context TPS Scaling (`0` → `256K` Context, `t=12`, lazy SSD Engram, no MTP)

| Prefilled Context Depth | Prompt Processing (`pp512`) | Token Generation (`tg128`) |
| :--- | :--- | :--- |
| **`0` (empty)** | `295.69 ± 60.49 tok/s` | **`44.78 ± 0.11 tok/s`** |
| **`8K` (`8,192`)** | `541.23 ± 9.40 tok/s` | **`42.75 ± 0.44 tok/s`** |
| **`32K` (`32,768`)** | `541.08 ± 4.85 tok/s` | **`38.67 ± 0.49 tok/s`** |
| **`64K` (`65,536`)** | `531.15 ± 51.86 tok/s` | **`35.09 ± 0.58 tok/s`** |
| **`128K` (`131,072`)** | `514.37 ± 52.69 tok/s` | **`27.44 ± 0.20 tok/s`** |
| **`256K` (`262,144`)** | `370.71 ± 115.45 tok/s` | **`19.43 ± 0.05 tok/s`** |

### Thread Scaling (`llama-bench`, `pp512` / `tg128`, depth=0, lazy SSD Engram, no MTP)

| CPU Threads (`-t`) | Prompt Processing (`pp512`) | Token Generation (`tg128`) | Notes |
| :--- | :--- | :--- | :--- |
| `8` | `134.91 ± 52.35 tok/s` | `36.72 ± 1.00 tok/s` | Low CPU load |
| **`12` (default)** | **`290.43 ± 18.52 tok/s`** | **`41.37 ± 1.29 tok/s`** | Daily-driver sweet spot (leaves 12 physical cores free for OS/IDE) |
| `16` | `380.73 ± 13.30 tok/s` | `42.77 ± 0.95 tok/s` | High throughput |
| **`20` (peak)** | **`449.95 ± 3.94 tok/s`** | **`44.35 ± 0.13 tok/s`** | Peak throughput & lowest variance (leaves 4 E-cores free) |

### Interactive Server (`llama-server`, `balanced` profile, 32K ctx, MTP depth=2)

- **Sustained generation**: `32–34.6 tok/s` (peaking at `42.0 tok/s`) with `1408 MiB` clamped GPU MoE cache and ~2.0–2.6 MTP accepted tokens/step.
- **Lazy SSD Engram offload**: Keeps active system RAM around **~63% (~20 GB resident)** out of 32 GB, eliminating paging jitter at 32K–256K context (`19.43 ± 0.05 tok/s` at 256K).

## Why This Runs Fast on 8 GB VRAM + 32 GB RAM

[Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) totals ~56–57B parameters, yet is engineered for local hybrid execution:
1. **SSD Engram Offload**: Its 20.5B n-gram Engram table (11.5 GB at `IQ4_NL`) stays memory-mapped on your NVMe SSD via `--load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU`, reading only 16 small slices per token ([Unsloth Qwen4 Guide](https://unsloth.ai/docs/models/qwen4)). That brings `UD-IQ4_XS` down to **20.5 GB resident weights**.
2. **GPU-Resident Attention + MoE Hot-Cache**: All 40 layers' attention (30 Gated DeltaNet + 10 Qwen Sparse Attention), shared experts, routers, `q8_0` KV cache, and the embedded MTP head sit in the RTX 5070's 512 GB/s GDDR7 VRAM (`-ngl 99`), while routed MoE experts stream from DDR5 (`-ncmoe 40`) and hot experts are cached in the remaining VRAM via `--moe-cache-mib`.
3. **Built-In MTP Speculative Decoding**: Every [Unsloth Qwen4 GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) embeds the Multi-Token Prediction head inside split 1, giving faster decode with `--spec-type draft-mtp --spec-draft-n-max 2` ([Unsloth MTP Guide](https://unsloth.ai/docs/models/mtp)).
4. **Windows 11 + Blackwell Guardrails**: `setup.ps1` pins `llama-server.exe` to the discrete RTX 5070 (`GpuPreference=2;`) and supports compiling native `sm_120` CUDA kernels ([llama.cpp #22696](https://github.com/ggml-org/llama.cpp/issues/22696)), while `qwen4_engine.py` queries `nvidia-smi` before launch to clamp `--moe-cache-mib` and prevent Windows shared-VRAM spillover.

## Quick Start (Windows 11 PowerShell)

```powershell
git clone https://github.com/trishul-developers/legion-qwen4-engine.git
cd legion-qwen4-engine
.\setup.ps1 -Quant UD-IQ4_XS
python .\qwen4_engine.py status
python .\qwen4_engine.py serve --profile balanced
```

- **Web UI**: `http://127.0.0.1:8080`
- **OpenAI API**: `http://127.0.0.1:8080/v1`
- **Terminal Chat** (second window): `python .\qwen4_engine.py chat`
- **Thread Sweep (`8 / 12 / 16 / 20`)**:
  ```powershell
  python .\qwen4_engine.py bench --profile balanced --mode threads --csv bench_threads.csv
  ```
- **Multi-Context TPS Sweep (`0 / 8K / 32K / 64K / 128K / 256K`)**:
  ```powershell
  python .\qwen4_engine.py bench --profile balanced --mode context --csv bench_context.csv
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
- **CUDA DLL mismatch**: If you have both CUDA 12.x and 13.x installed, use the CUDA 12.x prebuilt release (`-CudaVersion 12`) or compile with `-BuildFromSource` targeting `CMAKE_CUDA_ARCHITECTURES="120"`.
