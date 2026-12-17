"""End-to-end Tier 1 vs Tier 2 gate dispatch, including matrix construction."""
import argparse
import csv
import statistics
import sys
import time
from pathlib import Path

import torch
import triton

sys.path.insert(0, str(Path(__file__).resolve().parent / "third_party" / "torchquantum"))
import torchquantum as tq
import torchquantum.functional as tqf
from torchquantum.functional.gate_wrapper import _apply_gate_direct_tensor
from torchquantum.functional.triton_kernels import is_triton_available
from torchquantum.functional.triton_tier2_gates import FIXED_1Q, ROT_2Q


def measure(args, name, train):
    n = args.qubits
    state = torch.randn([args.batch] + [2] * n, device="cuda", dtype=torch.complex64,
                        requires_grad=train)
    wires = [n - 1]
    theta = None
    if name in ROT_2Q:
        wires.insert(0, 0)
        theta = torch.randn(args.batch, 1, device="cuda", requires_grad=train)
    inputs = (state,) if theta is None else (state, theta)
    grad = torch.randn_like(state)
    mat = tqf.mat_dict[name]
    configs = {level: tq.TritonConfig(level, fusion=False) for level in (1, 2)}
    if tqf.try_apply_registered_triton_gate(state, False, name, wires, theta, False) is None:
        raise RuntimeError(f"{name}: specialized kernel unavailable")

    def step(level):
        y = _apply_gate_direct_tensor(state, False, name, mat, "bmm", wires, theta,
                                      None, False, configs[level])
        return (y, *torch.autograd.grad(y, inputs, grad)) if train else (y,)

    for ref, out in zip(step(1), step(2)):
        torch.testing.assert_close(out, ref, rtol=1e-4, atol=1e-4)
    for _ in range(args.warmup):
        step(1)
        step(2)
    samples = {1: [], 2: []}
    torch.cuda.synchronize()
    for r in range(args.rounds):
        for level in ((1, 2) if r % 2 == 0 else (2, 1)):
            start = time.perf_counter()
            for _ in range(args.iters):
                step(level)
            torch.cuda.synchronize()
            samples[level].append((time.perf_counter() - start) * 1e6 / args.iters)
    generic, specialized = (statistics.median(samples[k]) for k in (1, 2))
    return [name, n, args.batch, "fwd_bwd" if train else "fwd",
            round(generic, 3), round(specialized, 3), round(generic / specialized, 3)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qubits", type=int, default=12)
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=50)
    parser.add_argument("--rounds", type=int, default=7)
    args = parser.parse_args()
    if args.qubits < 2 or min(args.batch, args.iters, args.rounds) < 1 or args.warmup < 0:
        parser.error("need >=2 qubits, positive batch/iters/rounds and nonnegative warmup")
    if not is_triton_available():
        parser.error("requires CUDA/PPU and Triton")
    print(torch.cuda.get_device_name(), torch.__version__, triton.__version__, args, file=sys.stderr)
    torch.manual_seed(23)
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["gate", "qubits", "batch", "mode", "tier1_us", "tier2_us", "speedup"])
    for name in FIXED_1Q + ROT_2Q:
        for train in (False, True):
            writer.writerow(measure(args, name, train))


if __name__ == "__main__":
    main()
