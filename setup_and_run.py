"""One-Click Auto-Setup & Launcher for Qwen3.6-35B-RTX3060-Turbo-VuralAI (No Ollama Needed).

Supports:
  - Default (v2.0): Biome-176 + Beehive Top-6 (9.66 GB, 100% 12GB VRAM, ~92.9 t/s)
  - --v1          : VuralAI Mod IQ3_XS Hybrid (13.48 GB, ~50.8 t/s)
"""

import json
import os
import shutil
import subprocess
import sys
import urllib.request
import zipfile

ROOT = os.path.dirname(os.path.abspath(__file__))
RUNTIME_DIR = os.path.join(ROOT, "runtime")
MODEL_DIR = os.path.join(ROOT, "models")

USE_V1 = "--v1" in sys.argv
MODEL_NAME = (
    "Qwen3.6-35B-Coding-IQ3_XS-VuralAI-Mod.gguf"
    if USE_V1
    else "qwen36_35b_biome176_iq3xs.gguf"
)
MODEL_URL = f"https://huggingface.co/vural6634/Qwen3.6-35B-Coding-VuralAI-Mod/resolve/main/{MODEL_NAME}"


def find_llama_server() -> str | None:
    for c in [
        os.path.join(RUNTIME_DIR, "llama-server.exe"),
        shutil.which("llama-server.exe") or "",
        shutil.which("llama-server") or "",
        r"C:\model_lab\llama_cpp\llama-server.exe",
    ]:
        if c and os.path.isfile(c):
            return c
    return None


def download_llama_cpp_cuda() -> str:
    os.makedirs(RUNTIME_DIR, exist_ok=True)
    print("[1/2] Downloading llama.cpp CUDA 12.4 runtime...")
    req = urllib.request.Request(
        "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=5",
        headers={"User-Agent": "VuralAI-Installer"},
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        releases = json.loads(resp.read().decode("utf-8"))
    target_rel = next(
        (r for r in releases if any("win-cuda-12.4-x64.zip" in a["name"] for a in r.get("assets", []))),
        None,
    )
    if not target_rel:
        raise RuntimeError("Windows CUDA 12.4 release not found")
    for asset in target_rel["assets"]:
        if "win-cuda-12.4-x64.zip" in asset["name"]:
            zpath = os.path.join(RUNTIME_DIR, asset["name"])
            subprocess.check_call(["curl.exe", "-L", "-C", "-", "-o", zpath, asset["browser_download_url"]])
            with zipfile.ZipFile(zpath, "r") as zf:
                zf.extractall(RUNTIME_DIR)
            os.remove(zpath)
    exe = find_llama_server()
    if not exe:
        raise RuntimeError("llama-server.exe not found after extraction")
    return exe


def ensure_model() -> str:
    local_alt = r"C:\model_lab\qwen36_35b_iq3xs.gguf" if USE_V1 else r"C:\model_lab\qwen36_35b_biome176_iq3xs.gguf"
    min_bytes = 10_000_000_000 if USE_V1 else 8_000_000_000
    for local in [os.path.join(MODEL_DIR, MODEL_NAME), local_alt]:
        if os.path.isfile(local) and os.path.getsize(local) > min_bytes:
            return local
    os.makedirs(MODEL_DIR, exist_ok=True)
    dest = os.path.join(MODEL_DIR, MODEL_NAME)
    size_label = "13.48 GB" if USE_V1 else "9.66 GB"
    print(f"[2/2] Downloading {MODEL_NAME} ({size_label}, resumable)...")
    subprocess.check_call(["curl.exe", "-L", "-C", "-", "-o", dest, MODEL_URL])
    return dest


def main() -> int:
    mode = "v1 (13.48 GB Hybrid)" if USE_V1 else "v2 Biome-176 + Top-6 (9.66 GB, 100% VRAM)"
    print(f"=== Qwen3.6-35B-RTX3060-Turbo Standalone Launcher [{mode}] (No Ollama) ===")
    llama_bin = find_llama_server() or download_llama_cpp_cuda()
    gguf_path = ensure_model()
    print(f"Engine Binary : {llama_bin}")
    print(f"Model Weights : {gguf_path}")
    print("Starting OpenAI-compatible server & Web UI on http://127.0.0.1:8095 ...")
    cmd = [
        llama_bin,
        "-m",
        gguf_path,
        "-ngl",
        "99",
        "--load-mode",
        "none",
        "-c",
        "4096",
        "-t",
        str(os.cpu_count() or 8),
        "-ctk",
        "q8_0",
        "-ctv",
        "q8_0",
        "-fa",
        "on",
        "--host",
        "127.0.0.1",
        "--port",
        "8095",
    ]
    if USE_V1:
        cmd += ["-ot", r"blk\.(3[1-8])\.ffn_.*_exps\.=CPU", "--override-kv", "qwen35moe.nextn_predict_layers=int:0"]
    else:
        cmd += ["--override-kv", "qwen35moe.nextn_predict_layers=int:0,qwen35moe.expert_used_count=int:6"]
    return subprocess.call(cmd)


if __name__ == "__main__":
    raise SystemExit(main())
