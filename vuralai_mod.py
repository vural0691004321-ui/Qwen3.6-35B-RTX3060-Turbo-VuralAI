"""VuralAI Mod: Hybrid VRAM+RAM MoE Optimizer & Launcher for Consumer GPUs."""

import argparse
import ctypes
import os
import re
import struct
import subprocess
import sys


def get_gpu_vram_mb() -> tuple[str, int]:
    """Detect primary NVIDIA GPU name and free VRAM in MiB via nvidia-smi."""
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.free",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        first_line = out.splitlines()[0]
        name, free_mb = [x.strip() for x in first_line.split(",")]
        return name, int(free_mb)
    except Exception:
        return "CPU-Only / Unknown GPU", 0


def get_system_ram_gb() -> float:
    """Detect total physical RAM in GB cross-platform."""
    if os.name == "nt":
        class MemoryStatusEx(ctypes.Structure):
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

        mem = MemoryStatusEx()
        mem.dwLength = ctypes.sizeof(MemoryStatusEx)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(mem))
        return round(mem.ullTotalPhys / (1024**3), 2)
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    kb = int(line.split()[1])
                    return round(kb / (1024**2), 2)
    except Exception:
        pass
    return 0.0


def read_gguf_info(path: str) -> dict:
    """Read key architecture and layer metadata from a GGUF file header."""
    info = {"file_size_gb": round(os.path.getsize(path) / (1024**3), 2)}
    with open(path, "rb") as f:
        if f.read(4) != b"GGUF":
            raise ValueError(f"Not a valid GGUF file: {path}")
        _ver = struct.unpack("<I", f.read(4))[0]
        n_tensors, n_kv = struct.unpack("<QQ", f.read(16))
        info["tensors"] = n_tensors

        def read_str() -> str:
            length = struct.unpack("<Q", f.read(8))[0]
            return f.read(length).decode("utf-8", "replace")

        def read_val(vtype: int):
            if vtype in (0, 1, 7):
                return struct.unpack("<b" if vtype == 1 else "<B", f.read(1))[0]
            if vtype in (2, 3):
                return struct.unpack("<h" if vtype == 3 else "<H", f.read(2))[0]
            if vtype in (4, 5, 6):
                fmt = "<I" if vtype == 4 else ("<i" if vtype == 5 else "<f")
                return struct.unpack(fmt, f.read(4))[0]
            if vtype == 8:
                return read_str()
            if vtype == 9:
                et, al = struct.unpack("<IQ", f.read(12))
                if al > 16:
                    for _ in range(al):
                        read_val(et)
                    return f"[array len={al}]"
                return [read_val(et) for _ in range(al)]
            if vtype in (10, 11, 12):
                fmt = "<Q" if vtype == 10 else ("<q" if vtype == 11 else "<d")
                return struct.unpack(fmt, f.read(8))[0]
            raise ValueError(f"Unknown GGUF value type: {vtype}")

        for _ in range(n_kv):
            key = read_str()
            vt = struct.unpack("<I", f.read(4))[0]
            val = read_val(vt)
            if any(
                k in key
                for k in (
                    "architecture",
                    "block_count",
                    "expert_count",
                    "expert_used_count",
                    "nextn_predict_layers",
                    "file_type",
                )
            ):
                info[key] = val
    return info


def build_cpu_range_regex(start_layer: int, total_layers: int) -> str:
    """Build a compact llama.cpp -ot regex for layers [start_layer, total_layers - 1]."""
    if start_layer >= total_layers:
        return ""
    if start_layer <= 0:
        return r".ffn_.*_exps.=CPU"
    layers = "|".join(str(i) for i in range(start_layer, total_layers))
    return rf"blk\.({layers})\.ffn_.*_exps\.=CPU"


def compute_hybrid_plan(gguf_info: dict, free_vram_mb: int) -> dict:
    """Compute how many MoE expert layers fit in VRAM vs System RAM."""
    arch = gguf_info.get("general.architecture", "unknown")
    block_count = int(gguf_info.get(f"{arch}.block_count", 40))
    nextn = int(gguf_info.get(f"{arch}.nextn_predict_layers", 0))
    effective_layers = block_count - nextn if nextn > 0 else block_count
    size_mb = gguf_info["file_size_gb"] * 1024

    # Reserve ~2.4 GB for attention/shared weights, KV cache, and CUDA compute buffers.
    usable_vram_for_experts_mb = max(0, free_vram_mb - 2400)
    est_expert_mb_per_layer = max(1.0, (size_mb * 0.85) / max(1, effective_layers))
    vram_expert_layers = min(
        effective_layers, int(usable_vram_for_experts_mb // est_expert_mb_per_layer)
    )
    return {
        "arch": arch,
        "effective_layers": effective_layers,
        "vram_expert_layers": vram_expert_layers,
        "ram_expert_layers": effective_layers - vram_expert_layers,
        "ot_regex": build_cpu_range_regex(vram_expert_layers, effective_layers),
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="VuralAI Mod - Smart Hybrid VRAM+RAM MoE Optimizer & Runner"
    )
    parser.add_argument("--model", required=True, help="Path to the GGUF model file")
    parser.add_argument(
        "--llama-bin",
        default=r"C:\model_lab\llama_cpp\llama-completion.exe",
        help="Path to llama-completion or llama-cli executable",
    )
    parser.add_argument("--ctx", type=int, default=2048, help="Context size")
    parser.add_argument("--threads", type=int, default=os.cpu_count() or 8)
    parser.add_argument("--prompt", default="", help="Optional prompt to run immediately")
    parser.add_argument(
        "--run",
        action="store_true",
        help="Execute the generated command instead of only printing it",
    )
    args = parser.parse_args()

    if not os.path.exists(args.model):
        print(f"Error: Model not found: {args.model}", file=sys.stderr)
        return 1

    gpu_name, free_vram_mb = get_gpu_vram_mb()
    ram_gb = get_system_ram_gb()
    gguf_info = read_gguf_info(args.model)
    plan = compute_hybrid_plan(gguf_info, free_vram_mb)

    print("=== VuralAI Mod Hardware & Model Analysis ===")
    print(f"GPU          : {gpu_name} ({free_vram_mb} MiB free VRAM)")
    print(f"System RAM   : {ram_gb} GB")
    print(f"Model        : {os.path.basename(args.model)} ({gguf_info['file_size_gb']} GB)")
    print(f"Architecture : {plan['arch']} ({plan['effective_layers']} active layers)")
    print(
        f"Hybrid Split : {plan['vram_expert_layers']} expert layers in VRAM | "
        f"{plan['ram_expert_layers']} expert layers in RAM"
    )

    cmd = [
        args.llama_bin,
        "-m",
        args.model,
        "-ngl",
        "99",
        "--load-mode",
        "none",
        "-c",
        str(args.ctx),
        "-t",
        str(args.threads),
        "-ctk",
        "q8_0",
        "-ctv",
        "q8_0",
        "-no-cnv",
        "--temp",
        "0.2",
    ]
    if plan["ot_regex"]:
        cmd.extend(["-ot", plan["ot_regex"]])
    if args.prompt:
        cmd.extend(["-p", args.prompt])

    print("\n=== Recommended Command ===")
    print(subprocess.list2cmdline(cmd))

    if args.run:
        print("\n=== Launching VuralAI Mod ===")
        return subprocess.call(cmd)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
