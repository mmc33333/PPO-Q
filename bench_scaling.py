import argparse
import json
import os
import sys
import time
import torch
import torchquantum as tq
from model.models import PQCLayer

gw = sys.modules["torchquantum.functional.gate_wrapper"]


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


def main():
    parser = argparse.ArgumentParser(description="Micro-benchmark PQCLayer forward+backward scaling across qubit counts and batch sizes.")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument(
        "--mode",
        type=str,
        choices=["real_decomp", "naive", "autograd_4gemm", "autograd_3gemm", "triton", "native"],
        default="real_decomp",
    )
    parser.add_argument("--wires", type=str, default="4,8,10,12,14,16,18")
    parser.add_argument("--batches", type=str, default="16,64,256")
    parser.add_argument("--n-blocks", type=int, default=2)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iters", type=int, default=10)
    parser.add_argument("--out", type=str, default="")
    args = parser.parse_args()

    device = torch.device(args.device)
    dev_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"

    backend_mode = "naive" if args.mode == "real_decomp" else args.mode
    os.environ["TQ_COMPLEX_BACKEND"] = backend_mode
    if backend_mode == "native":
        gw._complex_bmm = lambda a, b: a.bmm(b)
        gw._complex_einsum = lambda eq, a, b: torch.einsum(eq, a, b)

    wires_list = [int(x) for x in args.wires.split(",")]
    batch_list = [int(x) for x in args.batches.split(",")]
    results = []

    for n_wires in wires_list:
        for bsz in batch_list:
            # Skip extreme CPU runs that would take > 60s per iter
            if device.type == "cpu" and (bsz * (2 ** n_wires) > 2 ** 22):
                results.append({
                    "device": dev_name, "mode": args.mode, "n_wires": n_wires,
                    "batch_size": bsz, "status": "SKIPPED_CPU_TOO_LARGE"
                })
                continue

            try:
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                    torch.cuda.reset_peak_memory_stats()

                torch.manual_seed(42)
                layer = PQCLayer(n_wires=n_wires, n_blocks=args.n_blocks).to(device)
                x = torch.randn(bsz, n_wires, device=device, dtype=torch.float32)

                for _ in range(args.warmup):
                    layer.zero_grad(set_to_none=True)
                    out = layer(x)
                    (out ** 2).mean().backward()
                sync(device)

                t0 = time.perf_counter()
                for _ in range(args.iters):
                    layer.zero_grad(set_to_none=True)
                    out = layer(x)
                    (out ** 2).mean().backward()
                sync(device)
                elapsed = time.perf_counter() - t0

                ms_per_iter = (elapsed / args.iters) * 1000.0
                samples_per_sec = (bsz * args.iters) / elapsed
                peak_mem_mb = (
                    torch.cuda.max_memory_allocated() / (1024 * 1024)
                    if device.type == "cuda" else 0.0
                )

                row = {
                    "device": dev_name,
                    "mode": args.mode,
                    "n_wires": n_wires,
                    "n_blocks": args.n_blocks,
                    "batch_size": bsz,
                    "ms_per_iter": round(ms_per_iter, 3),
                    "samples_per_sec": round(samples_per_sec, 1),
                    "peak_mem_mb": round(peak_mem_mb, 2),
                    "status": "OK",
                }
                results.append(row)
                print(
                    f"[SCALE] dev={dev_name} ({args.mode}) | wires={n_wires:2d} | bsz={bsz:3d} | "
                    f"{ms_per_iter:8.2f} ms/iter | {samples_per_sec:8.1f} samples/s | peak_mem={peak_mem_mb:7.1f} MB",
                    flush=True,
                )
                if args.out:
                    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
                    with open(args.out, "w") as f:
                        json.dump(results, f, indent=2)
                del layer, x, out
                if device.type == "cuda":
                    torch.cuda.empty_cache()
            except Exception as e:
                status = "OOM" if "out of memory" in str(e).lower() else f"ERR:{type(e).__name__}"
                results.append({
                    "device": dev_name, "mode": args.mode, "n_wires": n_wires,
                    "batch_size": bsz, "status": status, "error": str(e)[:200],
                })
                print(f"[SCALE] dev={dev_name} ({args.mode}) | wires={n_wires:2d} | bsz={bsz:3d} | {status}", flush=True)
                if args.out:
                    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
                    with open(args.out, "w") as f:
                        json.dump(results, f, indent=2)
                if device.type == "cuda":
                    try:
                        torch.cuda.empty_cache()
                    except Exception:
                        pass
                if status == "OOM":
                    break

    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
