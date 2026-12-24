"""Matched public API timings and incremental allocator peaks for 17 gates."""
import argparse
import json
import random
import statistics
import time
from pathlib import Path
from unittest.mock import patch

import torch

from test_remaining_gates import GATES, SEED, call_gate, is_triton_available, tq, triton


def measure(q, x, g, p, name, wires, backward, warmup, repeats, iters, rng):
    """Inputs, cotangent, and device already exist. No state survives a step."""
    inputs = (x,) if p is None else (x, p)

    def step(level):
        dev = q[level]
        call_gate(dev, name, wires, p)
        y = dev.states
        dev.states = x
        if backward:
            torch.autograd.grad(y, inputs, g)

    def sync():
        torch.cuda.synchronize()

    result = {}
    with torch.set_grad_enabled(backward):
        # Verify dispatch and numerical agreement outside both timing and peak.
        outputs = []
        for level in (1, 2):
            dev = q[level]
            dev.states = x
            call_gate(dev, name, wires, p)
            y = dev.states
            dev.states = x
            grads = torch.autograd.grad(y, inputs, g) if backward else ()
            outputs.append([v.detach() for v in (y, *grads)])
        for left, right in zip(*outputs):
            torch.testing.assert_close(left, right, atol=1e-5, rtol=1e-5)
        del outputs, left, right, y, grads
        with patch("torchquantum.functional.gate_wrapper._build_gate_matrix",
                   side_effect=AssertionError(f"{name} missed the specialized path")):
            step(2)
        for level in (1, 2):
            for _ in range(warmup):
                step(level)
            sync()
            torch.cuda.reset_peak_memory_stats()
            allocated = torch.cuda.memory_allocated()
            step(level)
            sync()
            result[level] = dict(peak_bytes=torch.cuda.max_memory_allocated() - allocated, us=[])
        for _ in range(repeats):
            for level in rng.sample([1, 2], k=2):
                sync()
                start = time.perf_counter_ns()
                for _ in range(iters):
                    step(level)
                sync()
                result[level]["us"].append((time.perf_counter_ns() - start) / (1000 * iters))
    for row in result.values():
        row["median_us"] = statistics.median(row["us"])
    return dict(generic=result[1], special=result[2],
                speedup=result[1]["median_us"] / result[2]["median_us"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", type=Path, required=True)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--iters", type=int, default=10)
    parser.add_argument("--gates", nargs="+", choices=list(GATES), default=list(GATES))
    args = parser.parse_args()
    if not is_triton_available():
        parser.error("An active CUDA/PPU Triton backend is required")
    if min(args.warmup, args.repeats, args.iters) < 1:
        parser.error("Iteration counts must be positive")
    torch.manual_seed(SEED)
    rng = random.Random(SEED)
    report = dict(device=torch.cuda.get_device_name(), torch=torch.__version__, triton=triton.__version__,
                  warmup=args.warmup, repeats=args.repeats, iters=args.iters, seed=SEED,
                  levels=[1, 2], memory_mode="none", fusion=False, dtype="complex64", results=[])
    for n, batch, shared in [(12, 32, False), (18, 8, True)]:
        shape = (batch,) + (2,) * n
        x = (torch.randn(shape, device="cuda", dtype=torch.complex64) / (2**(n / 2))).requires_grad_()
        g = torch.randn_like(x) / (x.numel() ** 0.5)
        devices = {level: tq.QuantumDevice(n, bsz=batch, device="cuda", triton_level=level,
                                           fusion=False, memory_mode="none") for level in (1, 2)}
        for name in args.gates:
            k, width = GATES[name]
            wires = [n - 1, 0, n // 2, 1, n - 2][:k]
            p = torch.randn(1 if shared else batch, width, device="cuda", requires_grad=True) if width else None
            row = dict(gate=name, n=n, batch=batch, shared=shared if width else None, wires=wires)
            for phase in ("forward", "train"):
                row[phase] = measure(devices, x, g, p, name, wires, phase == "train",
                                     args.warmup, args.repeats, args.iters, rng)
            report["results"].append(row)
            args.json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
            print(n, name, round(row["train"]["speedup"], 3), flush=True)


if __name__ == "__main__":
    main()
