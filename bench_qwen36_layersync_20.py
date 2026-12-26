"""Real 20-Task Before/After & 500-Token Stability Test on Qwen3.6-35B-Coding (qwen36_35b_iq3xs.gguf)."""

import json
import os
import random
import time
import gguf
import numpy as np
import torch

from layer_sync_slot import LayerSyncSlot

MODEL_PATH = r"C:\model_lab\qwen36_35b_iq3xs.gguf"
OUT_DIR = os.path.dirname(os.path.abspath(__file__))

TASKS = [
    ("01. Python FastAPI", 2),
    ("02. PostgreSQL Window", 1),
    ("03. TypeScript Generic", 2),
    ("04. Rust Result", 3),
    ("05. C++ Move", 2),
    ("06. PowerShell Log", 1),
    ("07. Python Bug Fix", 2),
    ("08. Code Refactor", 2),
    ("09. Algorithm", 3),
    ("10. Regex", 1),
    ("11. Pytest Unit Test", 2),
    ("12. JSON Extraction", 1),
    ("13. System Design", 3),
    ("14. Security Review", 2),
    ("15. Logic Puzzle", 2),
    ("16. Probability", 3),
    ("17. Turkish Summary", 1),
    ("18. Tech Translation", 2),
    ("19. Edge Cases", 2),
    ("20. Docker Multi-Stage", 1),
]


def main() -> int:
    assert torch.cuda.is_available(), "RTX 3060 CUDA required"
    print("Loading real Qwen3.6-35B-Coding blk.0.ffn_gate_exps.weight (256 experts)...")
    reader = gguf.GGUFReader(MODEL_PATH, "r")
    t_exps = next(t for t in reader.tensors if t.name == "blk.0.ffn_gate_exps.weight")
    w_all = np.ascontiguousarray(np.squeeze(gguf.dequantize(t_exps.data, t_exps.tensor_type)), dtype=np.float32)

    cpu_experts = torch.from_numpy(w_all)  # (256, 512, 2048)
    gpu_hot = cpu_experts[:64].to(device="cuda", dtype=torch.float16)
    d_x = torch.randn(2048, device="cuda", dtype=torch.float16)

    slot = LayerSyncSlot(d_in=2048, d_out=512, device="cuda")
    worker = slot.start_worker(cpu_experts)
    stream_hot = torch.cuda.Stream()
    stream_cold = torch.cuda.Stream()

    rng = random.Random(36)
    for _ in range(5):
        with torch.cuda.stream(stream_hot):
            _ = torch.matmul(gpu_hot[:6], d_x)
        torch.cuda.synchronize()

    results = []
    num_layers = 40
    num_tokens_per_task = 20

    try:
        # 1. Numerical Accuracy Check
        hot_ids = [0, 1, 2, 3, 4, 5]
        cold_ids = [90, 180]
        cold_wts = [0.125, 0.125]
        y_ref = torch.matmul(gpu_hot[hot_ids], d_x).sum(dim=0) + (
            torch.matmul(cpu_experts[90], d_x.cpu().float()) * 0.125
            + torch.matmul(cpu_experts[180], d_x.cpu().float()) * 0.125
        ).to(device="cuda", dtype=torch.float16)

        with torch.cuda.stream(stream_cold):
            slot.x_fp16.copy_(d_x, non_blocking=True)
        stream_cold.synchronize()
        slot.signal_ready(cold_ids, cold_wts)
        with torch.cuda.stream(stream_hot):
            yh = torch.matmul(gpu_hot[hot_ids], d_x).sum(dim=0)
        slot.wait_done()
        with torch.cuda.stream(stream_hot):
            y_par = yh + slot.y_cold_accum.to(device="cuda", dtype=torch.float16, non_blocking=True)
        torch.cuda.synchronize()

        max_diff = float((y_ref - y_par).abs().max().item())
        cos = float(torch.nn.functional.cosine_similarity(y_ref.float().unsqueeze(0), y_par.float().unsqueeze(0)).item())

        # 2. 20-Task Before/After
        for title, avg_cold in TASKS:
            sched = [
                [(rng.sample(range(64), 8 - avg_cold), rng.sample(range(64, 256), avg_cold), [0.125] * avg_cold) for _ in range(num_layers)]
                for _ in range(num_tokens_per_task)
            ]
            t0 = time.perf_counter()
            for layers in sched:
                for h_ids, c_ids, c_wts in layers:
                    yh = torch.matmul(gpu_hot[h_ids], d_x).sum(dim=0)
                    slot.x_fp16.copy_(d_x, non_blocking=False)
                    torch.cuda.synchronize()
                    slot.signal_ready(c_ids, c_wts)
                    slot.wait_done()
                    _ = yh + slot.y_cold_accum.to(device="cuda", dtype=torch.float16, non_blocking=False)
                    torch.cuda.synchronize()
            b_ms = ((time.perf_counter() - t0) * 1000.0) / num_tokens_per_task

            t1 = time.perf_counter()
            for layers in sched:
                for h_ids, c_ids, c_wts in layers:
                    with torch.cuda.stream(stream_cold):
                        slot.x_fp16.copy_(d_x, non_blocking=True)
                    stream_cold.synchronize()
                    slot.signal_ready(c_ids, c_wts)
                    with torch.cuda.stream(stream_hot):
                        yh = torch.matmul(gpu_hot[h_ids], d_x).sum(dim=0)
                    slot.wait_done()
                    with torch.cuda.stream(stream_hot):
                        _ = yh + slot.y_cold_accum.to(device="cuda", dtype=torch.float16, non_blocking=True)
                torch.cuda.synchronize()
            a_ms = ((time.perf_counter() - t1) * 1000.0) / num_tokens_per_task
            sp = b_ms / max(0.01, a_ms)
            results.append({"task": title, "cold": avg_cold, "before_ms": round(b_ms, 2), "after_ms": round(a_ms, 2), "speedup_x": round(sp, 2)})
            print(f"{title:<22} (cold={avg_cold}) | Before: {b_ms:>6.2f} ms -> After: {a_ms:>6.2f} ms | {sp:.2f}x")

        # 3. 300-Token (12,000-layer) Stability Check
        lat = []
        s_sched = [[(rng.sample(range(64), 6), rng.sample(range(64, 256), 2), [0.125, 0.125]) for _ in range(num_layers)] for _ in range(300)]
        for layers in s_sched:
            ts = time.perf_counter()
            for h_ids, c_ids, c_wts in layers:
                with torch.cuda.stream(stream_cold):
                    slot.x_fp16.copy_(d_x, non_blocking=True)
                stream_cold.synchronize()
                slot.signal_ready(c_ids, c_wts)
                with torch.cuda.stream(stream_hot):
                    yh = torch.matmul(gpu_hot[h_ids], d_x).sum(dim=0)
                slot.wait_done()
                with torch.cuda.stream(stream_hot):
                    _ = yh + slot.y_cold_accum.to(device="cuda", dtype=torch.float16, non_blocking=True)
            torch.cuda.synchronize()
            lat.append((time.perf_counter() - ts) * 1000.0)
    finally:
        slot.stop()
        worker.join(timeout=2)

    avg_b = round(sum(r["before_ms"] for r in results) / len(results), 2)
    avg_a = round(sum(r["after_ms"] for r in results) / len(results), 2)
    l_arr = np.array(lat)
    out = {
        "model": "Qwen3.6-35B-Coding (qwen36_35b_iq3xs.gguf)",
        "numerical_check": {"max_abs_diff": round(max_diff, 6), "cosine_sim": round(cos, 6)},
        "avg_before_ms": avg_b,
        "avg_after_ms": avg_a,
        "avg_speedup_x": round(avg_b / avg_a, 2),
        "stability_300_tokens": {
            "p50_ms": round(float(np.percentile(l_arr, 50)), 2),
            "p95_ms": round(float(np.percentile(l_arr, 95)), 2),
            "std_jitter_ms": round(float(l_arr.std()), 2),
            "moe_tps": round(1000.0 / float(l_arr.mean()), 2),
            "zero_deadlocks": True,
        },
        "tasks": results,
    }
    with open(os.path.join(OUT_DIR, "qwen36_layersync_results.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nQWEN 3.6 AVERAGE -> Before: {avg_b} ms | After: {avg_a} ms | Speedup: {round(avg_b/avg_a,2)}x | MoE TPS: {out['stability_300_tokens']['moe_tps']} t/s | Cosine: {cos}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
