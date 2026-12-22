"""Compare public torchquantum gates at levels 0/1/2, including state and angle gradients."""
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
from torchquantum import functional as tqf
from torchquantum.functional.triton_kernels import is_triton_available, triton
from bench_tier2 import LAYER_SIZES, PLUGIN_GATES
from bench_triton_cy import REFERENCE, graph_timings
from test_triton_gates import GATES
from test_triton_cy import random_input

gw = import_module("torchquantum.functional.gate_wrapper")
SPECS = {**GATES, "cy": (2, 0), "cx": (2, 0), "cz": (2, 0), "swap": (2, 0),
         "toffoli": (3, 0), "ry": (1, 1), "crz": (2, 1), "cu1": (2, 1)}
# Actual per-module tables read by each public gate, used for the GPU-resident control.
TABLES = {"ch": tqf._hadamard_mat_dict, "csx": tqf._sx_mat_dict, "cy": tqf._y_mat_dict,
          "cx": tqf._x_mat_dict, "cz": tqf._z_mat_dict, "toffoli": tqf._x_mat_dict,
          "c3x": tqf._x_mat_dict, "c4x": tqf._x_mat_dict, "swap": tqf._swap_mat_dict,
          "iswap": tqf._swap_mat_dict, "sswap": tqf._swap_mat_dict}
LEVELS = {REFERENCE: 0, "generic": 1, "resident": 1, "special": 2}
# n, batch, density, wire order, shared angles
CASES = [(6, 256, False, False, True), (8, 32, False, True, False),
         (12, 128, False, False, False), (16, 64, False, True, True),
         (20, 16, False, False, False), (8, 32, True, True, False)]
SWEEP_CASES = [(n, b, False, False, False)
               for n, b in (*LAYER_SIZES, (8, 1), (14, 1), (20, 1))]


def measure(step, iters):
    torch.cuda.synchronize()
    start = time.perf_counter_ns()
    for _ in range(iters):
        step()
    torch.cuda.synchronize()
    return (time.perf_counter_ns() - start) / (1000 * iters)


def benchmark(dev, name, x, g, p, wires, density, args, rng):
    attr = "densities" if density else "states"
    gate = getattr(dev, name)
    inputs = (x,) if p is None else (x, p)
    paths = list(LEVELS) if p is None else [REFERENCE, "generic", "special"]
    samples = {path: [] for path in paths}
    if p is None:
        table = TABLES[name]
        key = tq.get_triton_gate_spec(name).name
        resident = {key: table[key].to(x.device)}

    def forward():
        setattr(dev, attr, x)
        gate(wires, params=p)
        return getattr(dev, attr)

    def backward():
        torch.autograd.grad(y, inputs, g, retain_graph=True)

    def train():
        torch.autograd.grad(forward(), inputs, g)

    # Use the same state, loss gradient, parameters and wire order on all paths.
    # The matrix-builder check also catches unintended fallback in the timed setup.
    errors = {}
    for path in paths:
        dev.set_triton_config(triton_level=LEVELS[path])
        with patch.dict(table, resident) if path == "resident" else nullcontext(), \
             patch.object(gw, "_build_gate_matrix", wraps=gw._build_gate_matrix) as build:
            out = forward()
            result = (out.detach(), *torch.autograd.grad(out, inputs, g))
            if build.called != (path != "special"):
                raise AssertionError(f"unexpected route for {name} {path}")
            if path == REFERENCE:
                ref = result
            else:
                errors[path] = [(a - b).abs().max().item() for a, b in zip(result, ref)]
                if not all(error <= 1e-5 for error in errors[path]):
                    raise AssertionError((name, path, wires, errors[path]))
            del out, result
    del ref
    if args.sweep:
        # Level 0 remains the correctness reference. Time the two Triton paths
        # and the preloaded fixed-matrix control for the complete training step.
        paths.remove(REFERENCE)
        del samples[REFERENCE]
    for iteration in range(args.rounds + 1):
        rng.shuffle(paths)
        for path in paths:
            dev.set_triton_config(triton_level=LEVELS[path])
            with patch.dict(table, resident) if path == "resident" else nullcontext():
                if iteration == 0:
                    measure(train, args.warmup)
                    continue
                if args.sweep:
                    samples[path].append(dict(train_us=measure(train, args.iters)))
                    continue
                fwd = measure(forward, args.iters)
                y = forward()
                bwd = measure(backward, args.iters)
                del y
                both = measure(train, args.iters)
                samples[path].append(dict(fwd_us=fwd, bwd_us=bwd, train_us=both))
    setattr(dev, attr, x)
    medians = {path: {k: statistics.median(s[k] for s in rows) for k in rows[0]}
               for path, rows in samples.items()}
    if args.cuda_graph and p is None:
        for path in ("resident", "special"):
            dev.set_triton_config(triton_level=LEVELS[path])
            with patch.dict(table, resident) if path == "resident" else nullcontext():
                times = graph_timings(train, args.rounds)
                medians[path]["graph_train_us"] = statistics.median(times)
                for sample, value in zip(samples[path], times):
                    sample["graph_train_us"] = value
            setattr(dev, attr, x)
    return dict(gate=name, wires=wires, parameter_shape=None if p is None else list(p.shape),
                median=medians, samples=samples, errors=errors)


def placements(n, arity, reverse, sweep, both_orders):
    order = [0, n - 1, 1, n - 2, 2][:arity]
    if reverse:
        order = [n - 1 - i for i in order]
    yield "outer", order
    if sweep:
        start = n // 2 if arity == 1 else (n - arity) // 2
        yield "middle", list(range(start, start + arity))
    if both_orders and arity > 1:
        yield "reversed", order[::-1]


def run_case(case, args, rng):
    n, batch, density, reverse, shared = case
    cls = tq.NoiseDevice if density else tq.QuantumDevice
    dev = cls(n, bsz=batch, device="cuda", fusion=False, memory_mode="none")
    x = random_input(n, batch, density).cuda().requires_grad_()
    g = torch.randn_like(x) / batch**0.5
    print(f"{'rho' if density else 'psi'} n={n} B={batch}, shared={shared}", flush=True)
    for name in args.gates:
        arity, width = SPECS[name]
        if arity > n:
            print(f"  {name:8s} N/A (requires {arity} wires)", flush=True)
            yield dict(gate=name, n=n, batch=batch, density=density, status="N/A",
                       reason=f"requires {arity} wires")
            continue
        p = torch.randn(1 if shared else batch, width, device=x.device, requires_grad=True) if width else None
        for layout, wires in placements(n, arity, reverse, args.sweep, args.both_orders):
            row = benchmark(dev, name, x, g, p, wires, density, args, rng)
            row.update(n=n, batch=batch, density=density, layout=layout)
            med = row["median"]
            base, spec = (med[k]["train_us"] for k in ("generic", "special"))
            print(f"  {name:8s} {wires} {base:8.1f} / {spec:8.1f} us   {base/spec:5.2f}x", flush=True)
            yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--gates", nargs="+", choices=list(SPECS))
    parser.add_argument("--sweep", action="store_true",
                        help="time combined forward/backward at all layer sizes plus batch 1, on outer and middle wires")
    parser.add_argument("--size", nargs=2, type=int, metavar=("QUBITS", "BATCH"),
                        help="repeat one of the --sweep sizes with the same wire layouts")
    parser.add_argument("--both-orders", action="store_true", help="also reverse the wire list")
    parser.add_argument("--cuda-graph", action="store_true",
                        help="also compare resident and specialized GPU replay times for fixed gates")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    cases = SWEEP_CASES if args.sweep else CASES
    if args.size is not None:
        cases = [case for case in cases if case[:2] == tuple(args.size)]
        if not args.sweep or not cases:
            parser.error("--size requires --sweep and a size in the sweep")
    if args.gates is None:
        args.gates = list(PLUGIN_GATES if args.sweep else SPECS)
    if args.output is None:
        stem = "triton_gate_sweep" if args.sweep else "triton_gates"
        if args.size is not None:
            stem += f"_{args.size[0]}q_b{args.size[1]}"
        args.output = Path("bench_results") / (stem + ".json")
    if min(args.warmup, args.iters, args.rounds) < 1 or not is_triton_available():
        parser.error("positive repetition counts and CUDA/PPU Triton required")
    torch.manual_seed(2718)
    rng = random.Random(2718)
    data = dict(reference_backend=REFERENCE, gpu=torch.cuda.get_device_name(), torch=torch.__version__, triton=triton.__version__,
                python=platform.python_version(), platform=platform.platform(), seed=2718,
                dtype="complex64", fusion=False, memory_mode="none", inverse=False,
                warmup=args.warmup, iters=args.iters, rounds=args.rounds, cuda_graph=args.cuda_graph,
                both_orders=args.both_orders, sweep=args.sweep, rows=[])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with patch.dict(os.environ, TQ_COMPLEX_BACKEND=REFERENCE):
        for case in cases:
            data["rows"].extend(run_case(case, args, rng))
            args.output.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
