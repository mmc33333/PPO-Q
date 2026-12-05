"""Compare and time TorchQuantum three- and four-qubit BMM gate paths."""

import argparse
import io
import json
import math
import os
import sys
import time
from contextlib import redirect_stdout
from importlib import import_module
from pathlib import Path
from unittest.mock import patch

import torch
from torch import nn

from bench_accuracy_v2 import max_errors, native_reference, run, worst


BACKENDS = ("autograd_4gemm", "autograd_3gemm", "triton")
WIRES_3 = (4, 1, 3)
WIRES_4 = (5, 0, 3, 2)


def gate_module():
    return sys.modules["torchquantum.functional.gate_wrapper"]


def random_state(n, batch):
    state = torch.randn(batch, 2 ** n, dtype=torch.complex64)
    return (state / state.norm(dim=1, keepdim=True)).reshape(batch, *([2] * n))


def random_density(n, batch):
    factor = torch.randn(batch, 2 ** n, 2 ** n, dtype=torch.complex64)
    rho = factor.bmm(factor.mH)
    trace = rho.diagonal(dim1=-2, dim2=-1).real.sum(-1)
    return (rho / trace[:, None, None]).reshape(batch, *([2] * (2 * n)))


def random_matrix(wires, batch, batched):
    dim = 2 ** len(wires)
    shape = (batch, dim, dim) if batched else (dim, dim)
    return torch.linalg.qr(torch.randn(shape, dtype=torch.complex64)).Q.contiguous()


class NamedGate(nn.Module):
    def __init__(self, name, wires, inverse):
        super().__init__()
        self.name = name
        self.wires = wires
        self.inverse = inverse

    def forward(self, state=None, angles=None, density=None):
        import torchquantum as tq
        import torchquantum.functional as tqf

        gate = getattr(tqf, self.name)
        if density is not None:
            qdev = tq.NoiseDevice(n_wires=(density.ndim - 1) // 2, bsz=density.size(0),
                                  device=density.device)
            qdev.densities = density
            # The vendored density wrapper prints its shape on every call.
            with redirect_stdout(io.StringIO()):
                gate(qdev, self.wires, inverse=self.inverse)
            return {"density": qdev.densities}

        qdev = tq.QuantumDevice(n_wires=state.ndim - 1, bsz=state.size(0), device=state.device)
        qdev.set_states(state)
        for i, wire in enumerate(self.wires):
            tqf.ry(qdev, wire, params=angles[:, 2 * i])
            tqf.rz(qdev, wire, params=angles[:, 2 * i + 1])
        gate(qdev, self.wires, inverse=self.inverse)
        tqf.ry(qdev, self.wires[-1], params=angles[:, -1])
        return {"state": qdev.states, "z": tq.MeasureAll(tq.PauliZ)(qdev)}


class DenseGate(nn.Module):
    def __init__(self, wires):
        super().__init__()
        self.wires = wires

    def forward(self, mat, state=None, density=None):
        gw = gate_module()
        if density is not None:
            return {"density": gw.apply_unitary_density_bmm(density, mat, self.wires)}
        return {"state": gw.apply_unitary_bmm(state, mat, self.wires)}


def gate_cases():
    for suite, name in enumerate(("toffoli", "cswap"), start=1):
        for n in (4, 8, 12):
            torch.manual_seed(42 + n)
            inputs = {"state": random_state(n, 16), "angles": torch.randn(16, 7)}
            for wires in ([0, 1, 2], [3, 0, 2], [7, 2, 5]):
                if max(wires) >= n:
                    continue
                for inverse in (False, True):
                    yield (dict(suite=suite, case=name, n_wires=n, batch_size=16,
                                wires=wires, inverse=inverse), NamedGate(name, wires, inverse), inputs)

    for n in (3, 4):
        torch.manual_seed(42 + n)
        inputs = {"density": random_density(n, 8)}
        wires = [n - 1, 0, 1]
        for name in ("toffoli", "cswap"):
            for inverse in (False, True):
                yield (dict(suite=3, case=name, n_wires=n, batch_size=8, wires=wires,
                            inverse=inverse), NamedGate(name, wires, inverse), inputs)

    for n, batch, kind in ((6, 16, "state"), (10, 16, "state"), (4, 8, "density")):
        torch.manual_seed(42 + n)
        initial = random_density(n, batch) if kind == "density" else random_state(n, batch)
        orders = ([3, 0, 2],) if kind == "density" else (WIRES_3, WIRES_4)
        for wires in orders:
            for batched in (False, True):
                layout = "batch" if batched else "shared"
                yield (dict(suite=4, case=f"{kind}-{layout}", n_wires=n, batch_size=batch,
                            wires=wires), DenseGate(wires),
                       {kind: initial, "mat": random_matrix(wires, batch, batched)})


class DirectBmm(nn.Module):
    def __init__(self, kernel, batch, layout, frozen):
        super().__init__()
        self.kernel = kernel
        self.batch = batch
        self.layout = layout
        for name, operand in frozen.items():
            self.register_buffer(name, operand)

    def forward(self, a=None, b=None):
        a = self.a if a is None else a
        b = self.b if b is None else b
        # Build views *after* the harness copies leaves to the target device.
        if self.layout == "expanded":
            a = a.expand(self.batch, -1, -1)
        if self.layout == "transposed":
            b = b.transpose(-2, -1)
        op = torch.bmm if os.environ["TQ_COMPLEX_BACKEND"] == "native" else self.kernel
        return {"product": op(a, b)}


def direct_cases(kernel):
    for batch, m, k, n, layout in (
        (16, 8, 8, 64, "contiguous"), (64, 8, 8, 2048, "contiguous"),
        (64, 16, 16, 1024, "contiguous"), (8, 32, 32, 512, "contiguous"),
        (64, 8, 8, 2048, "expanded"), (64, 8, 8, 2048, "transposed"),
    ):
        torch.manual_seed(42)
        a_batch = 1 if layout == "expanded" else batch
        b_shape = (batch, n, k) if layout == "transposed" else (batch, k, n)
        operands = {"a": torch.randn(a_batch, m, k, dtype=torch.complex64) / math.sqrt(k),
                    "b": torch.randn(b_shape, dtype=torch.complex64) / math.sqrt(k)}
        for train in ("ab", "a", "b"):
            inputs = {key: v for key, v in operands.items() if key in train}
            frozen = {key: v for key, v in operands.items() if key not in train}
            yield (dict(suite=5, case=f"{layout}-{train}", batch_size=batch, shape=[m, k, n]),
                   DirectBmm(kernel, batch, layout, frozen), inputs)


def accuracy_rows(cases, backends, device, tol):
    for metadata, model, inputs in cases:
        # All target backends see the same CPU inputs, oracle, and seeded loss probe.
        try:
            with native_reference(gate_module()):
                ref_out, ref_grad = run(model, inputs, "cpu")
            reference_error = None
        except Exception as exc:
            reference_error = f"reference: {type(exc).__name__}: {exc}"

        for backend in backends:
            os.environ["TQ_COMPLEX_BACKEND"] = backend
            row = {**metadata, "backend": backend, "pass": False, "status": "FAIL"}
            if reference_error:
                row["error"] = reference_error
            else:
                try:
                    out, grad = run(model, inputs, device)
                    row["forward"] = max_errors(ref_out, out)
                    row["gradients"] = max_errors(ref_grad, grad)
                    errors = [*row["forward"].values(), *row["gradients"].values()]
                    if all(e is not None and e < tol for e in errors):
                        row.update({"pass": True, "status": "PASS"})
                except Exception as exc:
                    row["error"] = f"target: {type(exc).__name__}: {exc}"
            yield row


def accuracy_suite(backends, device, tol):
    yield from accuracy_rows(gate_cases(), backends, device, tol)
    if "triton" not in backends:
        return
    if device.type != "cuda":
        reason = "direct Triton BMM requires a CUDA device"
    else:
        for module in ("torchquantum.functional.triton_3q_bmm", "triton_3q_bmm"):
            try:
                kernel = import_module(module).triton_complex_bmm
            except ModuleNotFoundError as exc:
                reason = str(exc)
                if exc.name != module:
                    break
            except ImportError as exc:
                reason = str(exc)
                break
            else:
                yield from accuracy_rows(direct_cases(kernel), ["triton"], device, tol)
                return
        else:
            reason = "triton_3q_bmm is not installed"
    yield dict(suite=5, case="direct-bmm", backend="triton", status="SKIP", reason=reason)


def benchmark_cases():
    for name in ("toffoli", "cswap", "dense3-shared", "dense3-batch", "dense4-shared", "dense4-batch"):
        first = 10 if name.startswith("dense") else 8
        for n, batch in ((first, 256), (12, 256), (14, 256), (16, 64)):
            yield name, n, batch


def time_case(name, n, batch, device, warmup, iters):
    import torchquantum as tq
    import torchquantum.functional as tqf

    torch.manual_seed(42)
    state = random_state(n, batch).to(device).requires_grad_()
    leaves = [state]
    if name.startswith("dense"):
        wires = WIRES_4 if name.startswith("dense4") else WIRES_3
        mat = random_matrix(wires, batch, name.endswith("batch")).to(device).requires_grad_()
        leaves.append(mat)
        apply = gate_module().apply_unitary_bmm

        def forward():
            return apply(state, mat, wires)
    else:
        gate = getattr(tqf, name)
        qdev = tq.QuantumDevice(n_wires=n, bsz=1, device=device)

        def forward():
            qdev.set_states(state)
            gate(qdev, WIRES_3)
            result = qdev.states
            qdev.states = state
            return result

    # A fixed upstream gradient isolates gate forward + backward from loss construction.
    probe = torch.randn_like(state)

    def step():
        for leaf in leaves:
            leaf.grad = None
        forward().backward(probe)

    for _ in range(warmup):
        step()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    start = time.perf_counter()
    for _ in range(iters):
        step()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - start
    peak = torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0
    return dict(ms_per_iter=round(1000 * elapsed / iters, 3),
                samples_per_sec=round(batch * iters / elapsed, 1), peak_mem_mb=round(peak, 2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("accuracy", "bench", "all"), default="all")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--backends", default=",".join(BACKENDS), help="Comma-separated backend names")
    parser.add_argument("--tol", type=float, default=1e-5)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--out", type=Path, help="Write detailed results to JSON")
    args = parser.parse_args()
    backends = [s.strip() for s in args.backends.split(",")]
    if any(s not in BACKENDS for s in backends):
        parser.error(f"--backends must use names from {','.join(BACKENDS)}")
    if not math.isfinite(args.tol) or args.tol <= 0:
        parser.error("--tol must be finite and positive")
    if args.warmup < 0 or args.iters < 1:
        parser.error("--warmup must be nonnegative and --iters must be positive")

    device = torch.device(args.device)
    os.environ["TQ_COMPLEX_BACKEND"] = backends[0]
    tqf = import_module("torchquantum.functional")
    paulix = import_module("torchquantum.functional.paulix")
    # Some vendored revisions reference mat_dict in toffoli without importing it.
    if not hasattr(paulix, "mat_dict"):
        with patch.object(paulix, "mat_dict", tqf.mat_dict, create=True):
            return run_suites(args, backends, device)
    return run_suites(args, backends, device)


def run_suites(args, backends, device):
    report = dict(mode=args.mode, device=str(device), backends=backends, tol=args.tol,
                  warmup=args.warmup, iters=args.iters)
    passed = True
    if args.mode in ("accuracy", "all"):
        print(f"Target {device}, native CPU complex64 reference, max absolute error < {args.tol:g}")
        print(f"{'Case':<20} {'Backend':<15} {'Q':>2} {'Batch':>5} {'Wires / M,K,N':<14} "
              f"{'Inv':>3} {'Forward max':>12} {'Grad max':>12}  Result")
        report["accuracy"] = []
        for row in accuracy_suite(backends, device, args.tol):
            report["accuracy"].append(row)
            label = f"{row['suite']}/{row['case']}"
            dims = ",".join(map(str, row.get("wires", row.get("shape", []))))
            inverse = int(row["inverse"]) if "inverse" in row else "-"
            print(f"{label:<20} {row['backend']:<15} {row.get('n_wires', '-'):>2} "
                  f"{row.get('batch_size', '-'):>5} {dims:<14} {inverse:>3} "
                  f"{worst(row.get('forward')):>12} {worst(row.get('gradients')):>12}  "
                  f"{row['status']}", flush=True)
            if row["status"] != "PASS":
                print(f"  {row.get('reason') or row.get('error') or row['gradients']}", flush=True)
            passed = passed and row["status"] != "FAIL"
        report["pass"] = passed

    if args.mode in ("bench", "all"):
        dev_name = torch.cuda.get_device_name(device) if device.type == "cuda" else str(device).upper()
        print(f"Steady-state forward + backward on {dev_name} ({args.warmup} warmup, {args.iters} timed)")
        print(f"{'Case':<15} {'Backend':<15} {'Wires':>5} {'Batch':>5} "
              f"{'ms/iter':>10} {'samples/s':>12} {'Peak MB':>9}  Status")
        report["bench"] = []
        for backend in backends:
            os.environ["TQ_COMPLEX_BACKEND"] = backend
            for name, n, batch in benchmark_cases():
                row = dict(device=dev_name, backend=backend, case=name, n_wires=n, batch_size=batch)
                try:
                    row.update(time_case(name, n, batch, device, args.warmup, args.iters))
                    row["status"] = "OK"
                except Exception as exc:
                    row["status"] = "OOM" if "out of memory" in str(exc).lower() else f"ERR:{type(exc).__name__}"
                    row["error"] = str(exc)[:200]
                report["bench"].append(row)
                print(f"{name:<15} {backend:<15} {n:5} {batch:5} {row.get('ms_per_iter', '-'):>10} "
                      f"{row.get('samples_per_sec', '-'):>12} {row.get('peak_mem_mb', '-'):>9}  "
                      f"{row['status']}", flush=True)
                if "error" in row:
                    print(f"  {row['error']}", flush=True)

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
