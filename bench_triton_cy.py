"""Compare CY, CX and CZ through the same device API. Run with python bench_triton_cy.py."""

import argparse
import json
import os
import platform
import random
import statistics
import sys
import time
from contextlib import nullcontext
from importlib import import_module
from pathlib import Path
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent / "third_party" / "torchquantum"))
import torchquantum as tq
from torchquantum.functional import _x_mat_dict, _y_mat_dict, _z_mat_dict
from torchquantum.functional.triton_kernels import is_triton_available, triton

GATES = {"cy": (_y_mat_dict, "cy"), "cx": (_x_mat_dict, "cnot"), "cz": (_z_mat_dict, "cz")}
# HGGC on PPU does not implement complex batched GEMM. Label the actual
# reference in both the timing rows and the result metadata.
REFERENCE = ("autograd_4gemm" if torch.cuda.is_available() and
             torch.cuda.get_device_name().upper().startswith("PPU") else "native")
LEVELS = {REFERENCE: 0, "generic": 1, "resident": 1, "special": 2}
# Wires are ordered (control, target). Include adjacent and both MSB/LSB orders.
CASES = [
    (4, 256, [0, 1], False),
    (8, 32, [7, 0], False),
    (12, 128, [0, 11], False),
    (16, 64, [8, 9], False),
    (20, 1, [19, 0], False),
    (20, 16, [0, 19], False),
    (20, 16, [19, 0], False),
    (8, 32, [7, 0], True),
]


def graph_timings(step, rounds, unroll=16):
    """Time device work with static inputs and no per-gate Python dispatch."""
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream):
        for _ in range(3):
            step()
        with torch.cuda.graph(graph, stream=stream):
            for _ in range(unroll):
                step()
        graph.replay()
        start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        samples = []
        for _ in range(rounds):
            start.record()
            graph.replay()
            stop.record()
            stop.synchronize()
            samples.append(start.elapsed_time(stop) * 1000 / unroll)
    return samples


def measure(dev, attr, x, g, wires, gate, path, count, graph_rounds=0):
    matrices, name = GATES[gate]
    # This extra control removes the framework's per-call CPU -> GPU matrix copy.
    context = (patch.dict(matrices, {name: matrices[name].to(x.device)})
               if path == "resident" else nullcontext())
    apply = getattr(dev, gate)

    def forward():
        setattr(dev, attr, x)
        apply(wires)
        return getattr(dev, attr)

    def backward():
        torch.autograd.grad(y, x, g, retain_graph=True)

    def train():
        torch.autograd.grad(forward(), x, g)

    def timed(fn):
        torch.cuda.synchronize()
        start = time.perf_counter_ns()
        for _ in range(count):
            fn()
        torch.cuda.synchronize()
        return (time.perf_counter_ns() - start) / (count * 1000)

    with context:
        # Check the actual route once outside all timed regions.
        gw = import_module("torchquantum.functional.gate_wrapper")
        with patch.object(gw, "_build_gate_matrix", wraps=gw._build_gate_matrix) as build:
            train()
            if build.called != (path != "special"):
                raise RuntimeError(f"unexpected route for {gate} {path}")
        setattr(dev, attr, x)
        torch.cuda.synchronize()
        start_bytes = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        train()
        peak = torch.cuda.max_memory_allocated() - start_bytes
        if graph_rounds:
            samples = graph_timings(train, graph_rounds)
            setattr(dev, attr, x)
            return samples
        fwd = timed(forward)
        y = forward()
        bwd = timed(backward)
        del y
        both = timed(train)
        setattr(dev, attr, x)
    return dict(fwd_us=fwd, bwd_us=bwd, train_us=both, peak_extra_bytes=peak)


def run_case(n, batch, wires, density, args, rng):
    shape = [batch] + [2] * (n * (2 if density else 1))
    x = torch.randn(shape, device="cuda", dtype=torch.complex64, requires_grad=True)
    g = torch.randn_like(x)
    attr = "densities" if density else "states"
    cls = tq.NoiseDevice if density else tq.QuantumDevice
    dev = cls(n, bsz=batch, device=x.device, fusion=False, memory_mode="none")
    # Verify both optimized routes at the actual benchmark size before timing.
    for level in (0, 1, 2):
        dev.set_triton_config(triton_level=level)
        setattr(dev, attr, x)
        dev.cy(wires)
        out = getattr(dev, attr)
        dx, = torch.autograd.grad(out, x, g)
        if level == 0:
            ref = (out.detach(), dx)
        elif not (torch.equal(out, ref[0]) and torch.equal(dx, ref[1])):
            raise AssertionError(f"CY output or gradient mismatch at level {level}")
    del ref, out, dx
    jobs = [(gate, path) for gate in GATES for path in LEVELS if gate == "cy" or path != REFERENCE]
    rows = {(gate, path): dict(gate=gate, path=path, n=n, batch=batch, wires=wires,
                               density=density, samples=[]) for gate, path in jobs}
    for i in range(args.rounds + 1):
        rng.shuffle(jobs)
        for gate, path in jobs:
            dev.set_triton_config(triton_level=LEVELS[path])
            sample = measure(dev, attr, x, g, wires, gate, path, args.iters if i else args.warmup)
            if i:
                rows[gate, path]["samples"].append(sample)
    for row in rows.values():
        for key in row["samples"][0]:
            row[key] = statistics.median(s[key] for s in row["samples"])
    if args.cuda_graph:
        for gate, path in jobs:
            if path in ("resident", "special"):
                dev.set_triton_config(triton_level=LEVELS[path])
                times = measure(dev, attr, x, g, wires, gate, path, args.iters, args.rounds)
                rows[gate, path].update(graph_samples_us=times, graph_train_us=statistics.median(times))
    print(f"{'rho' if density else 'psi'} n={n:2} B={batch:3} {str(wires):9}  "
          "train us (generic/resident/special, speedup vs generic)", flush=True)
    for gate in GATES:
        base, hot, spec = (rows[gate, p]["train_us"] for p in ("generic", "resident", "special"))
        print(f"  {gate}  {base:8.1f} / {hot:8.1f} / {spec:8.1f}   {base/spec:.2f}x", flush=True)
    return list(rows.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=30)
    parser.add_argument("--rounds", type=int, default=7)
    parser.add_argument("--cuda-graph", action="store_true",
                        help="also compare GPU replay times for resident and specialized gates")
    parser.add_argument("--output", type=Path, default=Path("bench_results/triton_cy.json"))
    args = parser.parse_args()
    if min(args.warmup, args.iters, args.rounds) < 1:
        parser.error("all repetition counts must be positive")
    if not is_triton_available():
        parser.error("CUDA/PPU Triton runtime required")
    torch.manual_seed(158)
    rng = random.Random(158)
    data = dict(reference_backend=REFERENCE, gpu=torch.cuda.get_device_name(), torch=torch.__version__, triton=triton.__version__,
                python=platform.python_version(), platform=platform.platform(), warmup=args.warmup,
                iters=args.iters, rounds=args.rounds, dtype="complex64", fusion=False,
                memory_mode="none", seed=158, cuda_graph=args.cuda_graph, rows=[])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with patch.dict(os.environ, TQ_COMPLEX_BACKEND=REFERENCE):
        for case in CASES:
            data["rows"].extend(run_case(*case, args, rng))
            args.output.write_text(json.dumps(data, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
