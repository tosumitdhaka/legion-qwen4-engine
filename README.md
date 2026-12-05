# Legion 5 Pro — Local MoE & Qwen4-35B-A3B Inference Engine (`v0.2.0`)

Hardware-tuned local inference runtime, OpenAI-compatible server, and benchmark suite built on [`llama.cpp`](https://github.com/ggml-org/llama.cpp) for running [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) (56.4B total: 35B MoE + 20.5B Engram + MTP) — **and any compatible MoE or dense GGUF model** — on a **Lenovo Legion 5 Pro** with **8 GB VRAM + 32 GB RAM**:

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

## Running Other Models (`v0.2.0` Multi-Model Support)

Any GGUF supported by `llama.cpp` (Qwen3/3.5/3.8, Gemma 4, DeepSeek, Llama, Mistral, gpt-oss) works out of the box using `generic-moe` or `dense-vram`, or by adding your own profile to `profiles.json`:

```powershell
# Run any sparse MoE directly from Hugging Face (GPU attention + CPU MoE + dynamic VRAM clamp)
python .\qwen4_engine.py serve --profile generic-moe --hf unsloth/Qwen3.5-35B-A3B-GGUF:UD-Q4_K_XL

# Run any dense 4B-14B GGUF 100% inside the RTX 5070 8 GB VRAM
python .\qwen4_engine.py serve --profile dense-vram --model .\models\gemma-4-12b-it-Q4_K_M.gguf

# Benchmark any local GGUF across threads or context depths
python .\qwen4_engine.py bench --profile generic-moe --model .\models\my-moe.gguf --mode all

# Download any other HF GGUF repo without reinstalling llama.cpp binaries
.\setup.ps1 -HfRepo unsloth/Qwen3.5-35B-A3B-GGUF -IncludePattern "*UD-IQ4_XS*" -SkipBinaryInstall
```

## Profiles (`profiles.json`)

| Profile | Target Model | Resident RAM+VRAM | Context | Mode / Split |
| :--- | :--- | :--- | :--- | :--- |
| `balanced` | Qwen4-35B-A3B `UD-IQ4_XS` | ~20.5 GB (+11.5 GB SSD) | 32K | MoE (`-ncmoe 40`, `2560 MiB` cache) + Engram + MTP |
| `max-quality` | Qwen4-35B-A3B `UD-Q4_K_XL` | ~24.1 GB (+11.5 GB SSD) | 32K | MoE (`-ncmoe 40`, `2048 MiB` cache) + Engram + MTP |
| `long-context` | Qwen4-35B-A3B `UD-IQ4_XS` | ~20.5 GB (+11.5 GB SSD) | 128K | MoE (`-ncmoe 40`, `1536 MiB` cache) + Engram + MTP |
| `ultra-context` | Qwen4-35B-A3B `UD-IQ4_XS` | ~20.5 GB (+11.5 GB SSD) | 256K | MoE (`-ncmoe 40`, `512 MiB` cache) + Engram + MTP |
| `fast-compact` | Qwen4-35B-A3B `UD-Q3_K_XL` | ~17.5 GB (+11.5 GB SSD) | 32K | MoE (`-ncmoe 36`, `2560 MiB` cache) + Engram + MTP |
| `generic-moe` | Any sparse MoE GGUF | Model-dependent | 32K | MoE (`-ncmoe 40`, `2560 MiB` cache), no Engram/MTP |
| `dense-vram` | Any dense 4B–14B GGUF | ≤7 GB VRAM | 32K | Full VRAM (`-ngl 99`), no MoE/Engram/MTP |

## Useful Flags

- **Override context size on the fly**: `--ctx 65536`
- **Disable thinking mode** (auto-switches to Qwen4 non-thinking sampling): `--reasoning off`
- **Omit reasoning flags for non-thinking models**: `--no-reasoning`
- **Disable SSD Engram or MTP flags**: `--no-engram`, `--no-mtp`
- **Enable image/video vision** (requires `-IncludeVision` during setup): `--vision`
- **Preview exact `llama-server` / `llama-bench` command**: `print-cmd` or `bench --print-only`

## Troubleshooting

- **Slow generation (<10 tok/s)**: Open Task Manager → Performance → GPU. If Dedicated GPU Memory hits 8.0/8.0 GB and Shared GPU Memory climbs, Windows is spilling VRAM over PCIe. Lower `--moe-cache-mib 1536` or close GPU-accelerated browser tabs.
- **Legion Thermal Mode**: Switch Lenovo Vantage to **Performance Mode** (`Fn + Q` red LED) so the Ultra 9 275HX and RTX 5070 sustain full DDR5/GDDR7 clocks.
- **CUDA DLL mismatch**: If you have both CUDA 12.x and 13.x installed, use the CUDA 12.x prebuilt release (`-CudaVersion 12`) or compile with `-BuildFromSource` targeting `CMAKE_CUDA_ARCHITECTURES="120"`.
