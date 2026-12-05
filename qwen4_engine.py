#!/usr/bin/env python3
"""
Legion 5 Pro Local LLM / MoE Inference Engine Launcher & Manager (v0.2.2)
Target: Lenovo Legion 5 Pro | Intel Core Ultra 9 275HX | 32 GB DDR5 | RTX 5070 8 GB (sm_120) | Windows 11

Zero external Python dependencies (standard library only).
Built for Qwen4-35B-A3B and generalized for any GGUF MoE or dense model via llama.cpp:
  - Per-profile capability toggles (SSD Engram offload, built-in MTP, MoE CPU/GPU split, reasoning)
  - 0-VRAM CPU vision projector (--no-mmproj-offload by default; override with --mmproj-gpu)
  - Bounded prompt-cache RAM (--cache-ram 2048) and faster prefill (-b 2048 -ub 1024)
  - Dynamic RTX 5070 8 GB VRAM budgeting + --moe-cache-mib clamping
  - Custom --model <path.gguf>, --hf <repo:quant>, and --mmproj <path.gguf> overrides
  - Interactive streaming CLI chat & thread / multi-context (0 -> 256K) TPS benchmarks
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import platform
import shutil
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

__version__ = "0.2.2"

ROOT_DIR = Path(__file__).resolve().parent
PROFILES_PATH = ROOT_DIR / "profiles.json"
DEFAULT_BIN_DIR = ROOT_DIR / "bin"
DEFAULT_MODELS_DIR = ROOT_DIR / "models"


def load_config() -> Dict[str, Any]:
    with PROFILES_PATH.open("r", encoding="utf-8") as f:
        return json.load(f)


def query_nvidia_vram_mib() -> Optional[Tuple[int, int, str]]:
    """Returns (free_mib, total_mib, gpu_name) from nvidia-smi, or None."""
    nvsmi = shutil.which("nvidia-smi")
    if not nvsmi:
        return None
    try:
        out = subprocess.check_output(
            [
                nvsmi,
                "--query-gpu=memory.free,memory.total,name",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        ).strip()
        if not out:
            return None
        first_line = out.splitlines()[0]
        parts = [p.strip() for p in first_line.split(",")]
        return int(float(parts[0])), int(float(parts[1])), parts[2]
    except Exception:
        return None


def query_system_ram_gb() -> Optional[Tuple[float, float]]:
    """Returns (available_gb, total_gb) on Windows or Linux."""
    if platform.system() == "Windows":
        try:
            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                gb = 1024.0 ** 3
                return stat.ullAvailPhys / gb, stat.ullTotalPhys / gb
        except Exception:
            return None
    else:
        try:
            meminfo = {}
            with open("/proc/meminfo", "r", encoding="utf-8") as f:
                for line in f:
                    k, v = line.split(":", 1)
                    meminfo[k.strip()] = int(v.strip().split()[0])
            kb_to_gb = 1024.0 ** 2
            return meminfo["MemAvailable"] / kb_to_gb, meminfo["MemTotal"] / kb_to_gb
        except Exception:
            return None
    return None


def find_binary(name: str, bin_dir: Path) -> Optional[Path]:
    exe = f"{name}.exe" if platform.system() == "Windows" else name
    candidates = [
        bin_dir / exe,
        ROOT_DIR / "llama.cpp" / "build" / "bin" / "Release" / exe,
        ROOT_DIR / "llama.cpp" / "build" / "bin" / exe,
        ROOT_DIR / "llama.cpp" / exe,
    ]
    for c in candidates:
        if c.is_file():
            return c
    on_path = shutil.which(exe) or shutil.which(name)
    return Path(on_path) if on_path else None


def find_local_gguf(models_dir: Path, quant: str) -> Optional[Path]:
    """Locate split 1 (or single GGUF) for the selected quant."""
    if not quant:
        return None
    quant_dir = models_dir / quant
    search_roots = [quant_dir, models_dir]
    for root in search_roots:
        if not root.exists():
            continue
        for p in sorted(root.rglob("*.gguf")):
            name_u = p.name.upper()
            if quant.upper() in name_u and "MMPROJ" not in name_u:
                if "00001-OF-" in name_u:
                    return p
        for p in sorted(root.rglob("*.gguf")):
            name_u = p.name.upper()
            if quant.upper() in name_u and "MMPROJ" not in name_u:
                return p
    return None


def find_mmproj(models_dir: Path) -> Optional[Path]:
    for fname in ("mmproj-BF16.gguf", "mmproj-F16.gguf", "mmproj-F32.gguf"):
        matches = list(models_dir.rglob(fname))
        if matches:
            return matches[0]
    any_mmproj = sorted(models_dir.rglob("*mmproj*.gguf"))
    return any_mmproj[0] if any_mmproj else None


def compute_safe_moe_cache_mib(
    requested_mib: int,
    reserve_mib: int,
    free_vram_mib: Optional[int],
    baseline_vram_mib: int = 3900,
    vision_on_gpu: bool = False,
) -> int:
    """
    Clamp --moe-cache-mib so RTX 5070 8 GB VRAM never spills into slow Windows
    shared GPU memory (which tanks token generation speed by 3-5x).
    """
    if free_vram_mib is None or requested_mib <= 0:
        return requested_mib
    vision_overhead = 950 if vision_on_gpu else 0
    available_for_cache = free_vram_mib - reserve_mib - baseline_vram_mib - vision_overhead
    if available_for_cache <= 512:
        return 512
    safe = (available_for_cache // 128) * 128
    return min(requested_mib, safe)


def derive_alias(profile_name: str, prof: Dict[str, Any], model_override: Optional[str], hf_override: Optional[str]) -> str:
    if model_override:
        return Path(model_override).stem.lower()
    if hf_override:
        return hf_override.split("/")[-1].replace(":", "-").lower()
    if prof.get("quant"):
        return f"qwen4-35b-a3b-{prof['quant'].lower()}"
    return profile_name


def build_server_command(
    cfg: Dict[str, Any],
    profile_name: str,
    bin_dir: Path,
    models_dir: Path,
    host: str,
    port: int,
    reasoning: str,
    vision: bool,
    ctx_override: Optional[int],
    threads_override: Optional[int],
    ncmoe_override: Optional[int],
    moe_cache_override: Optional[int],
    ple_path: Optional[Path],
    no_mtp: bool,
    no_engram: bool = False,
    no_reasoning: bool = False,
    model_override: Optional[str] = None,
    hf_override: Optional[str] = None,
    mmproj_override: Optional[str] = None,
    mmproj_gpu: bool = False,
    cache_ram_override: Optional[int] = None,
    alias_override: Optional[str] = None,
    auto_clamp_vram: bool = True,
) -> Tuple[List[str], Dict[str, Any]]:
    prof = cfg["profiles"][profile_name]
    server_bin = find_binary("llama-server", bin_dir)
    exe_str = str(server_bin) if server_bin else ("bin\\llama-server.exe" if platform.system() == "Windows" else "bin/llama-server")

    ctx_size = ctx_override if ctx_override is not None else prof["ctx_size"]
    threads = threads_override if threads_override is not None else prof["threads"]
    threads_batch = max(threads, prof["threads_batch"])
    is_moe = bool(prof.get("is_moe", True))
    ncmoe = ncmoe_override if ncmoe_override is not None else int(prof.get("ncmoe", 0))
    engram_offload = bool(prof.get("engram_offload", False)) and not no_engram
    use_mtp = bool(prof.get("mtp", False)) and not no_mtp
    use_reasoning = bool(prof.get("reasoning_supported", False)) and not no_reasoning
    vision_enabled = vision or (mmproj_override is not None)
    cache_ram_mib = cache_ram_override if cache_ram_override is not None else int(prof.get("cache_ram_mib", 2048))

    vram_info = query_nvidia_vram_mib()
    free_vram = vram_info[0] if vram_info else None
    requested_cache = moe_cache_override if moe_cache_override is not None else int(prof.get("moe_cache_mib", 0))

    kv_is_q4 = prof["cache_type_k"] == "q4_0" and prof["cache_type_v"] == "q4_0"
    if is_moe and requested_cache > 0:
        if ctx_size <= 32768:
            baseline_vram = 3900
        elif ctx_size <= 131072:
            baseline_vram = 4300 if kv_is_q4 else 4600
        else:
            baseline_vram = 4600 if kv_is_q4 else 5900

        if auto_clamp_vram and moe_cache_override is None:
            moe_cache_mib = compute_safe_moe_cache_mib(
                requested_cache,
                prof["vram_reserve_mib"],
                free_vram,
                baseline_vram_mib=baseline_vram,
                vision_on_gpu=(vision_enabled and mmproj_gpu),
            )
        else:
            moe_cache_mib = requested_cache
    else:
        moe_cache_mib = 0

    cmd: List[str] = [exe_str]
    model_source = ""

    if model_override:
        cmd += ["-m", model_override]
        model_source = model_override
    elif hf_override:
        cmd += ["-hf", hf_override]
        model_source = f"hf:{hf_override}"
    else:
        local_gguf = find_local_gguf(models_dir, prof.get("quant", ""))
        if local_gguf:
            cmd += ["-m", str(local_gguf)]
            model_source = str(local_gguf)
        elif prof.get("hf_repo") and prof.get("quant"):
            hf_spec = f"{prof['hf_repo']}:{prof['quant']}"
            cmd += ["-hf", hf_spec]
            model_source = f"hf:{hf_spec}"
        else:
            raise ValueError(
                f"Profile '{profile_name}' requires --model <path.gguf> or --hf <user/repo:quant>."
            )

    if ple_path is not None:
        cmd += ["--ple", str(ple_path)]

    mmproj_used: Optional[str] = None
    if vision_enabled:
        if mmproj_override:
            mmproj_path = Path(mmproj_override)
            if not mmproj_path.is_file():
                raise ValueError(f"Vision projector not found: {mmproj_path}")
            cmd += ["--mmproj", str(mmproj_path)]
            mmproj_used = str(mmproj_path)
        else:
            mmproj = find_mmproj(models_dir)
            if not mmproj:
                raise ValueError(
                    f"Vision requested (--vision) but no mmproj-*.gguf was found in '{models_dir}'.\n"
                    "Download Qwen4's vision projector first without re-downloading the model:\n"
                    '  .\\setup.ps1 -SkipBinaryInstall -IncludePattern "mmproj-BF16.gguf"'
                )
            cmd += ["--mmproj", str(mmproj)]
            mmproj_used = str(mmproj)
        if not mmproj_gpu:
            cmd += ["--no-mmproj-offload"]

    cmd += ["-ngl", str(prof["ngl"])]
    if is_moe and ncmoe > 0:
        cmd += ["-ncmoe", str(ncmoe)]
    if is_moe and moe_cache_mib > 0:
        cmd += ["--moe-cache-mib", str(moe_cache_mib)]

    if engram_offload:
        cmd += ["--load-mode", "mmap", "--lazy-mode", "on"]
        if prof.get("engram_tensor"):
            cmd += ["-ot", prof["engram_tensor"]]

    if cache_ram_mib > 0:
        cmd += ["--cache-ram", str(cache_ram_mib)]

    cmd += [
        "-fa", "on",
        "-c", str(ctx_size),
        "--cache-type-k", prof["cache_type_k"],
        "--cache-type-v", prof["cache_type_v"],
        "-t", str(threads),
        "-tb", str(threads_batch),
        "-b", str(prof["batch_size"]),
        "-ub", str(prof["ubatch_size"]),
        "--parallel", "1",
        "--jinja",
    ]

    if use_mtp:
        cmd += [
            "--spec-type", "draft-mtp",
            "--spec-draft-n-max", str(prof.get("mtp_draft_n_max", 2)),
        ]

    if use_reasoning:
        if reasoning == "off":
            samp = cfg["sampling_presets"]["non_thinking"]
            cmd += ["--reasoning", "off"]
        else:
            samp = cfg["sampling_presets"]["thinking"]
            cmd += ["--reasoning", "on", "--reasoning-effort", reasoning]
    else:
        preset_key = prof.get("sampling_preset", "generic")
        samp = cfg["sampling_presets"].get(preset_key, cfg["sampling_presets"]["generic"])

    alias = alias_override or derive_alias(profile_name, prof, model_override, hf_override)
    cmd += [
        "--temp", str(samp["temp"]),
        "--top-p", str(samp["top_p"]),
        "--top-k", str(samp["top_k"]),
        "--min-p", str(samp["min_p"]),
        "--presence-penalty", str(samp["presence_penalty"]),
        "--repeat-penalty", str(samp["repeat_penalty"]),
        "--host", host,
        "--port", str(port),
        "--alias", alias,
    ]

    meta = {
        "version": __version__,
        "profile": profile_name,
        "model": model_source,
        "mmproj": mmproj_used,
        "mmproj_device": ("GPU" if mmproj_gpu else "CPU (0 VRAM)") if mmproj_used else None,
        "alias": alias,
        "is_moe": is_moe,
        "engram_offload": engram_offload,
        "cache_ram_mib": cache_ram_mib,
        "kv_cache": f"{prof['cache_type_k']}/{prof['cache_type_v']}",
        "free_vram_mib": free_vram,
        "moe_cache_mib": moe_cache_mib,
        "ncmoe": ncmoe if is_moe else 0,
        "ctx_size": ctx_size,
        "threads": threads,
        "threads_batch": threads_batch,
        "reasoning": reasoning if use_reasoning else "disabled",
        "mtp": use_mtp,
    }
    return cmd, meta


def parse_int_csv(raw: str) -> List[int]:
    vals = [int(x.strip()) for x in raw.split(",") if x.strip()]
    if not vals:
        raise ValueError("Expected at least one integer value.")
    return vals


def build_bench_commands(
    cfg: Dict[str, Any],
    profile_name: str,
    bin_dir: Path,
    models_dir: Path,
    mode: str,
    threads_list: List[int],
    depths: List[int],
    repetitions: int,
    kv_type: Optional[str],
    output_format: str,
    model_override: Optional[str] = None,
    no_engram: bool = False,
) -> List[Tuple[str, List[str]]]:
    prof = cfg["profiles"][profile_name]
    bench_bin = find_binary("llama-bench", bin_dir)
    exe_str = str(bench_bin) if bench_bin else ("bin\\llama-bench.exe" if platform.system() == "Windows" else "bin/llama-bench")

    if model_override:
        model_str = model_override
    else:
        gguf = find_local_gguf(models_dir, prof.get("quant", ""))
        if gguf:
            model_str = str(gguf)
        elif prof.get("quant"):
            model_str = f"models/{prof['quant']}/Qwen4-35B-A3B-{prof['quant']}-00001-of-00002.gguf"
        else:
            raise ValueError(f"Profile '{profile_name}' requires --model <path.gguf> for bench.")

    ctk = kv_type or prof["cache_type_k"]
    ctv = kv_type or prof["cache_type_v"]
    is_moe = bool(prof.get("is_moe", True))
    engram_offload = bool(prof.get("engram_offload", False)) and not no_engram

    base = [
        exe_str,
        "-m", model_str,
        "-ngl", str(prof["ngl"]),
    ]
    if is_moe and int(prof.get("ncmoe", 0)) > 0:
        base += ["-ncmoe", str(prof["ncmoe"])]
    if engram_offload:
        base += ["--load-mode", "mmap", "--lazy-mode", "on"]
        if prof.get("engram_tensor"):
            base += ["-ot", prof["engram_tensor"]]

    base += [
        "-fa", "1",
        "-ctk", ctk,
        "-ctv", ctv,
        "-b", str(prof["batch_size"]),
        "-ub", str(prof["ubatch_size"]),
        "-r", str(repetitions),
        "-o", output_format,
    ]

    jobs: List[Tuple[str, List[str]]] = []
    if mode in ("threads", "all"):
        cmd_t = base + [
            "-p", "512",
            "-n", "128",
            "-d", "0",
            "-t", ",".join(str(t) for t in threads_list),
        ]
        jobs.append(("Thread Sweep (pp512 / tg128 @ depth=0)", cmd_t))

    if mode in ("context", "all"):
        cmd_c = base + [
            "-p", "512",
            "-n", "128",
            "-t", str(prof["threads"]),
        ]
        for d in depths:
            cmd_c += ["-d", str(d)]
        jobs.append((f"Multi-Context TPS Sweep (depths={depths}, kv={ctk}/{ctv}, t={prof['threads']})", cmd_c))

    return jobs


def make_runtime_env() -> Dict[str, str]:
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = env.get("CUDA_VISIBLE_DEVICES", "0")
    if env["CUDA_VISIBLE_DEVICES"] == "-1":
        env["CUDA_VISIBLE_DEVICES"] = "0"
    env["CUDA_MODULE_LOADING"] = "LAZY"
    return env


def cmd_status(args: argparse.Namespace, cfg: Dict[str, Any]) -> int:
    print(f"=== Legion 5 Pro Local Inference Engine v{__version__} Status ===")
    print(f"OS           : {platform.platform()}")
    print(f"CPU Count    : {os.cpu_count()} logical cores")

    ram = query_system_ram_gb()
    if ram:
        print(f"System RAM   : {ram[0]:.1f} GB free / {ram[1]:.1f} GB total")
    else:
        print("System RAM   : (unavailable)")

    vram = query_nvidia_vram_mib()
    if vram:
        print(f"NVIDIA GPU   : {vram[2]} ({vram[0]} MiB free / {vram[1]} MiB total)")
    else:
        print("NVIDIA GPU   : nvidia-smi not detected")

    server_bin = find_binary("llama-server", Path(args.bin_dir))
    bench_bin = find_binary("llama-bench", Path(args.bin_dir))
    mmproj = find_mmproj(Path(args.models_dir))
    print(f"llama-server : {server_bin if server_bin else 'NOT FOUND (run setup.ps1)'}")
    print(f"llama-bench  : {bench_bin if bench_bin else 'NOT FOUND (optional)'}")
    print(f"Vision mmproj: {mmproj if mmproj else 'not downloaded (run setup.ps1 -SkipBinaryInstall -IncludePattern mmproj-BF16.gguf)'}")

    models_dir = Path(args.models_dir)
    print("\nAvailable Profiles & Local Model Check:")
    for pname, p in cfg["profiles"].items():
        q = p.get("quant", "")
        if q:
            gguf = find_local_gguf(models_dir, q)
            status = f"READY ({gguf.name})" if gguf else "not downloaded (will stream via -hf or run setup.ps1)"
        else:
            status = "bring-your-own GGUF (--model <file.gguf> or --hf <repo:quant>)"
        print(f"  - {pname:13s} | {q or 'custom':10s} | ctx={p['ctx_size']:6d} | kv={p['cache_type_k']:4s} | {status}")
    return 0


def cmd_print(args: argparse.Namespace, cfg: Dict[str, Any]) -> int:
    cmd, meta = build_server_command(
        cfg=cfg,
        profile_name=args.profile,
        bin_dir=Path(args.bin_dir),
        models_dir=Path(args.models_dir),
        host=args.host,
        port=args.port,
        reasoning=args.reasoning,
        vision=args.vision,
        ctx_override=args.ctx,
        threads_override=args.threads,
        ncmoe_override=args.ncmoe,
        moe_cache_override=args.moe_cache_mib,
        ple_path=Path(args.ple) if args.ple else None,
        no_mtp=args.no_mtp,
        no_engram=args.no_engram,
        no_reasoning=args.no_reasoning,
        model_override=args.model,
        hf_override=args.hf,
        mmproj_override=args.mmproj,
        mmproj_gpu=args.mmproj_gpu,
        cache_ram_override=args.cache_ram,
        alias_override=args.alias,
    )
    print("# Resolved configuration:")
    print(json.dumps(meta, indent=2))
    print("\n# PowerShell command:")
    quoted = [f'"{c}"' if " " in c else c for c in cmd]
    print("& " + " `\n  ".join(quoted))
    return 0


def cmd_serve(args: argparse.Namespace, cfg: Dict[str, Any]) -> int:
    bin_dir = Path(args.bin_dir)
    if not find_binary("llama-server", bin_dir):
        print("ERROR: llama-server executable not found. Run .\\setup.ps1 first.", file=sys.stderr)
        return 1

    ram = query_system_ram_gb()
    prof = cfg["profiles"][args.profile]
    if ram and prof.get("resident_weights_gb", 0) > 0 and ram[0] < prof["resident_weights_gb"] * 0.75:
        print(
            f"WARNING: Only {ram[0]:.1f} GB RAM currently free; profile '{args.profile}' "
            f"needs ~{prof['resident_weights_gb']:.1f} GB resident RAM+VRAM. "
            "Close heavy apps/tabs or use a smaller quant to avoid pagefile slowdowns."
        )

    cmd, meta = build_server_command(
        cfg=cfg,
        profile_name=args.profile,
        bin_dir=bin_dir,
        models_dir=Path(args.models_dir),
        host=args.host,
        port=args.port,
        reasoning=args.reasoning,
        vision=args.vision,
        ctx_override=args.ctx,
        threads_override=args.threads,
        ncmoe_override=args.ncmoe,
        moe_cache_override=args.moe_cache_mib,
        ple_path=Path(args.ple) if args.ple else None,
        no_mtp=args.no_mtp,
        no_engram=args.no_engram,
        no_reasoning=args.no_reasoning,
        model_override=args.model,
        hf_override=args.hf,
        mmproj_override=args.mmproj,
        mmproj_gpu=args.mmproj_gpu,
        cache_ram_override=args.cache_ram,
        alias_override=args.alias,
    )

    print(f"=== Launching Legion 5 Pro Inference Engine v{__version__} ===")
    print(f"Profile       : {meta['profile']} | Alias: {meta['alias']}")
    print(f"Model         : {meta['model']}")
    if meta["mmproj"]:
        print(f"Vision        : ON ({Path(meta['mmproj']).name} on {meta['mmproj_device']})")
    if meta["is_moe"]:
        engram_str = " | SSD Engram mmap+lazy" if meta["engram_offload"] else ""
        print(f"GPU/CPU Split : -ngl 99 | -ncmoe {meta['ncmoe']} | --moe-cache-mib {meta['moe_cache_mib']}{engram_str}")
    else:
        print("GPU Mode      : Dense full-VRAM (-ngl 99)")
    print(f"Context / KV  : {meta['ctx_size']} tokens | KV={meta['kv_cache']} | PromptCache={meta['cache_ram_mib']} MiB")
    print(f"MTP / Think   : MTP={'ON (depth 2)' if meta['mtp'] else 'OFF'} | Reasoning={meta['reasoning']}")
    print(f"CPU Threads   : decode={meta['threads']} / prefill={meta['threads_batch']}")
    print(f"Endpoint      : http://{args.host}:{args.port}  (OpenAI API: http://{args.host}:{args.port}/v1)\n")

    creationflags = 0
    if platform.system() == "Windows":
        creationflags = 0x00000080  # HIGH_PRIORITY_CLASS

    proc = subprocess.Popen(cmd, env=make_runtime_env(), creationflags=creationflags)

    def _handle_sig(_sig: int, _frame: Any) -> None:
        proc.terminate()

    signal.signal(signal.SIGINT, _handle_sig)
    return proc.wait()


def cmd_chat(args: argparse.Namespace, cfg: Dict[str, Any]) -> int:
    url = f"http://{args.host}:{args.port}/v1/chat/completions"
    print(f"Connected to {url}. Type '/exit' to quit, '/clear' to reset history.\n")
    history: List[Dict[str, str]] = []
    if args.system:
        history.append({"role": "system", "content": args.system})

    while True:
        try:
            user_text = input("You> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not user_text:
            continue
        if user_text in ("/exit", "/quit"):
            break
        if user_text == "/clear":
            history = history[:1] if args.system else []
            print("[History cleared]\n")
            continue

        history.append({"role": "user", "content": user_text})
        payload = {
            "model": args.model_name,
            "messages": history,
            "stream": True,
        }
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        t0 = time.perf_counter()
        t_first = None
        token_chunks = 0
        assistant_reply = []
        in_reasoning = False

        try:
            with urllib.request.urlopen(req, timeout=300) as resp:
                for raw in resp:
                    line = raw.decode("utf-8", errors="replace").strip()
                    if not line.startswith("data: "):
                        continue
                    data_str = line[6:]
                    if data_str == "[DONE]":
                        break
                    chunk = json.loads(data_str)
                    delta = chunk["choices"][0].get("delta", {})
                    r_tok = delta.get("reasoning_content")
                    c_tok = delta.get("content")
                    if r_tok:
                        if t_first is None:
                            t_first = time.perf_counter()
                        if not in_reasoning:
                            print("\n[Thinking] ", end="", flush=True)
                            in_reasoning = True
                        if not args.hide_thinking:
                            print(r_tok, end="", flush=True)
                        token_chunks += 1
                    if c_tok:
                        if t_first is None:
                            t_first = time.perf_counter()
                        if in_reasoning:
                            print("\n\nAssistant> ", end="", flush=True)
                            in_reasoning = False
                        elif not assistant_reply:
                            print("Assistant> ", end="", flush=True)
                        print(c_tok, end="", flush=True)
                        assistant_reply.append(c_tok)
                        token_chunks += 1
        except urllib.error.URLError as exc:
            print(f"\n[Error] Could not reach server at {url}: {exc}")
            history.pop()
            continue

        elapsed = max(time.perf_counter() - (t_first or t0), 1e-6)
        ttft = (t_first - t0) if t_first else 0.0
        print(f"\n\n[TTFT: {ttft:.2f}s | Streamed chunks: {token_chunks} | ~{token_chunks / elapsed:.1f} tok/s]\n")
        history.append({"role": "assistant", "content": "".join(assistant_reply)})
    return 0


def cmd_bench(args: argparse.Namespace, cfg: Dict[str, Any]) -> int:
    threads_list = parse_int_csv(args.threads_list)
    depths = parse_int_csv(args.depths)
    output_format = "csv" if args.csv else args.format

    jobs = build_bench_commands(
        cfg=cfg,
        profile_name=args.profile,
        bin_dir=Path(args.bin_dir),
        models_dir=Path(args.models_dir),
        mode=args.mode,
        threads_list=threads_list,
        depths=depths,
        repetitions=args.repetitions,
        kv_type=args.kv_type,
        output_format=output_format,
        model_override=args.model,
        no_engram=args.no_engram,
    )

    if args.print_only:
        for title, cmd in jobs:
            print(f"# {title}")
            quoted = [f'"{c}"' if " " in c else c for c in cmd]
            print("& " + " `\n  ".join(quoted) + "\n")
        return 0

    if not find_binary("llama-bench", Path(args.bin_dir)):
        print("ERROR: llama-bench not found in bin/. Run .\\setup.ps1 first.", file=sys.stderr)
        return 1

    if not args.model:
        prof = cfg["profiles"][args.profile]
        if not find_local_gguf(Path(args.models_dir), prof.get("quant", "")):
            print(f"ERROR: Local GGUF for profile '{args.profile}' not found. Pass --model <path.gguf> or run setup.ps1.", file=sys.stderr)
            return 1

    csv_chunks: List[str] = []
    for title, cmd in jobs:
        print(f"=== {title} ===")
        if args.csv:
            res = subprocess.run(cmd, env=make_runtime_env(), capture_output=True, text=True)
            if res.stdout:
                print(res.stdout.strip())
                csv_chunks.append(res.stdout.strip())
            if res.returncode != 0:
                if res.stderr:
                    print(res.stderr, file=sys.stderr)
                return res.returncode
        else:
            rc = subprocess.call(cmd, env=make_runtime_env())
            if rc != 0:
                return rc
        print()

    if args.csv and csv_chunks:
        out_path = Path(args.csv)
        lines: List[str] = []
        for idx, chunk in enumerate(csv_chunks):
            chunk_lines = chunk.splitlines()
            if idx == 0:
                lines.extend(chunk_lines)
            elif len(chunk_lines) > 1:
                lines.extend(chunk_lines[1:])
        out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"Saved CSV benchmark results to {out_path}")
    return 0


def parse_args(cfg: Dict[str, Any], argv: Optional[List[str]] = None) -> argparse.Namespace:
    profile_names = list(cfg["profiles"].keys())
    parser = argparse.ArgumentParser(
        description="Lenovo Legion 5 Pro Local LLM / MoE Inference Engine"
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument("--bin-dir", default=str(DEFAULT_BIN_DIR), help="Directory containing llama-server.exe")
    parser.add_argument("--models-dir", default=str(DEFAULT_MODELS_DIR), help="Directory containing GGUF models")

    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("status", help="Inspect GPU/RAM, binaries, and available profiles")

    for name in ("serve", "print-cmd"):
        p = sub.add_parser(name, help="Launch server" if name == "serve" else "Print resolved llama-server command")
        p.add_argument("--profile", default="balanced", choices=profile_names)
        p.add_argument("--model", default=None, help="Path to any local .gguf model file")
        p.add_argument("--hf", default=None, help="Hugging Face GGUF spec (e.g. unsloth/Qwen3.5-35B-A3B-GGUF:UD-Q4_K_XL)")
        p.add_argument("--mmproj", default=None, help="Explicit path to a vision mmproj-*.gguf file")
        p.add_argument("--mmproj-gpu", action="store_true", help="Offload vision projector to GPU instead of CPU (uses ~950 MiB VRAM)")
        p.add_argument("--alias", default=None, help="Custom OpenAI API model alias")
        p.add_argument("--host", default="127.0.0.1")
        p.add_argument("--port", type=int, default=8080)
        p.add_argument("--reasoning", default="high", choices=["xhigh", "high", "low", "off"])
        p.add_argument("--no-reasoning", action="store_true", help="Omit --reasoning flags (for non-thinking models)")
        p.add_argument("--vision", action="store_true", help="Load mmproj-*.gguf (runs on CPU by default for 0 VRAM cost)")
        p.add_argument("--ctx", type=int, default=None, help="Override context size")
        p.add_argument("--threads", type=int, default=None, help="Override decode CPU threads")
        p.add_argument("--ncmoe", type=int, default=None, help="Override number of MoE layers on CPU")
        p.add_argument("--moe-cache-mib", type=int, default=None, help="Override GPU MoE hot-cache MiB")
        p.add_argument("--cache-ram", type=int, default=None, help="Prompt cache RAM limit in MiB (default: 2048; 0 to disable)")
        p.add_argument("--ple", default=None, help="Optional path to custom Engram file (e.g. Q8_0)")
        p.add_argument("--no-mtp", action="store_true", help="Disable built-in MTP speculative decoding")
        p.add_argument("--no-engram", action="store_true", help="Disable SSD Engram lazy-mmap & tensor override")

    p_chat = sub.add_parser("chat", help="Interactive streaming terminal client for the local server")
    p_chat.add_argument("--host", default="127.0.0.1")
    p_chat.add_argument("--port", type=int, default=8080)
    p_chat.add_argument("--model-name", default="local-model", help="Model ID sent in OpenAI API payload")
    p_chat.add_argument("--system", default=None, help="Optional system prompt")
    p_chat.add_argument("--hide-thinking", action="store_true", help="Hide internal reasoning tokens")

    p_bench = sub.add_parser("bench", help="Run thread and/or multi-context (0 -> 256K) TPS benchmarks via llama-bench")
    p_bench.add_argument("--profile", default="balanced", choices=profile_names)
    p_bench.add_argument("--model", default=None, help="Path to any local .gguf model file to benchmark")
    p_bench.add_argument("--mode", default="context", choices=["context", "threads", "all"], help="Benchmark sweep type (default: context)")
    p_bench.add_argument("--depths", default="0,8192,32768,65536,131072,262144", help="Comma-separated KV context depths to sweep")
    p_bench.add_argument("--threads-list", default="8,12,16,20", help="Comma-separated CPU thread counts for thread sweep")
    p_bench.add_argument("--kv-type", default=None, choices=["f16", "q8_0", "q4_0"], help="Override matching -ctk/-ctv KV quantization")
    p_bench.add_argument("--repetitions", type=int, default=2, help="Repetitions per test point (default: 2)")
    p_bench.add_argument("--format", default="md", choices=["md", "csv", "json"], help="llama-bench output format")
    p_bench.add_argument("--csv", default=None, help="Optional path to save CSV output")
    p_bench.add_argument("--no-engram", action="store_true", help="Disable SSD Engram lazy-mmap & tensor override")
    p_bench.add_argument("--print-only", action="store_true", help="Print the resolved llama-bench command(s) without executing")

    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    cfg = load_config()
    args = parse_args(cfg, argv)
    try:
        if args.command == "status":
            return cmd_status(args, cfg)
        if args.command == "print-cmd":
            return cmd_print(args, cfg)
        if args.command == "serve":
            return cmd_serve(args, cfg)
        if args.command == "chat":
            return cmd_chat(args, cfg)
        if args.command == "bench":
            return cmd_bench(args, cfg)
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
