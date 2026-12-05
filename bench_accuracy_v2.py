"""Compare TorchQuantum forward values and gradients with native CPU complex64."""

import argparse
import copy
import json
import math
import os
from contextlib import contextmanager
from importlib import import_module
from pathlib import Path
from unittest.mock import patch

import torch
from torch import nn


def native_bmm(a, b):
    return a.bmm(b)


def native_einsum(eq, a, b):
    return torch.einsum(eq, a, b)


def native_gate(state, mat, wires, *, einsum=False):
    """Gather the addressed axes in wire order, leaving the batch axis first."""
    axes = tuple(w + 1 for w in wires)
    front = tuple(range(1, len(axes) + 1))
    ordered = state.movedim(axes, front)
    columns = ordered.reshape(state.size(0), mat.size(-1), -1)
    matrix = mat.expand(state.size(0), -1, -1)
    product = (native_einsum("bij,bjk->bik", matrix, columns) if einsum
               else native_bmm(matrix, columns))
    return product.reshape(ordered.shape).movedim(front, axes)


def native_gate_einsum(state, mat, wires):
    return native_gate(state, mat, wires, einsum=True)


def native_density(density, mat, wires):
    """Embed U by acting on identity columns, then evaluate the full U rho U†."""
    batch = density.size(0)
    n_wires = (density.ndim - 1) // 2
    dim = 2 ** n_wires
    eye = torch.eye(dim, dtype=torch.complex64).expand(batch, -1, -1)
    columns = eye.reshape(batch, *([2] * n_wires), dim)
    full = native_gate(columns, mat, wires).reshape(batch, dim, dim)
    rho = density.reshape(batch, dim, dim)
    return full.bmm(rho).bmm(full.mH).reshape_as(density)


@contextmanager
def native_reference(gw):
    # Replace the gate entry points as well as their helpers so a fused path
    # inside apply_unitary_* cannot turn the CPU oracle into the target.
    with patch.dict(os.environ, TQ_COMPLEX_BACKEND="native"), patch.multiple(
        gw, _complex_bmm=native_bmm, _complex_einsum=native_einsum,
        apply_unitary_bmm=native_gate, apply_unitary_einsum=native_gate_einsum,
        apply_unitary_density_bmm=native_density,
    ):
        yield


class ComplexMatrix(nn.Module):
    def __init__(self, dim, batch=None):
        super().__init__()
        shape = (dim, dim) if batch is None else (batch, dim, dim)
        # Start at a unitary so states and expectations are physical. Both
        # components are subsequently independent, unconstrained parameters.
        q, _ = torch.linalg.qr(torch.randn(shape, dtype=torch.complex64))
        self.real = nn.Parameter(q.real.contiguous())
        self.imag = nn.Parameter(q.imag.contiguous())

    def forward(self):
        return torch.complex(self.real, self.imag)


class GeneralGates(nn.Module):
    def __init__(self, n_wires, batch):
        super().__init__()
        self.n_wires = n_wires
        self.shared_2 = ComplexMatrix(2)
        self.shared_4 = ComplexMatrix(4)
        self.batch_2 = ComplexMatrix(2, batch)
        self.batch_4 = ComplexMatrix(4, batch)

    def forward(self, state, angles):
        import torchquantum as tq
        import torchquantum.functional as tqf

        gw = import_module("torchquantum.functional.gate_wrapper")
        last = self.n_wires - 1
        qdev = tq.QuantumDevice(n_wires=self.n_wires, bsz=state.size(0), device=state.device)
        qdev.set_states(state)
        tqf.u3(qdev, 0, params=angles[:, :3])
        tqf.rx(qdev, 1, params=angles[:, 3])
        tqf.ry(qdev, 2, params=angles[:, 4])
        tqf.rz(qdev, last, params=angles[:, 5], comp_method="einsum")
        tqf.crx(qdev, [last, 0], params=angles[:, 6])
        tqf.rzz(qdev, [1, last], params=angles[:, 7])
        tqf.cnot(qdev, [2, 0])
        tqf.cz(qdev, [last, 1], comp_method="einsum")

        state = gw.apply_unitary_bmm(qdev.states, self.shared_2(), [2])
        state = gw.apply_unitary_bmm(state, self.shared_4(), [last, 0])
        state = gw.apply_unitary_bmm(state, self.batch_2(), [1])
        state = gw.apply_unitary_bmm(state, self.batch_4(), [0, 2])
        qdev.set_states(state)
        return {"state": state, "z": tq.MeasureAll(tq.PauliZ)(qdev)}


class DensityGate(nn.Module):
    def __init__(self, wires, batch=None):
        super().__init__()
        self.wires = wires
        self.matrix = ComplexMatrix(2 ** len(wires), batch)

    def forward(self, density):
        gw = import_module("torchquantum.functional.gate_wrapper")
        return {"density": gw.apply_unitary_density_bmm(density, self.matrix(), self.wires)}


def cases():
    from model.models import PQCLayer

    for n in (4, 8, 12):
        torch.manual_seed(42)
        layer = PQCLayer(n_wires=n, n_blocks=2)
        yield "A/PQCLayer", n, 32, layer, {"x": torch.randn(32, n)}

    for n in (4, 8):
        torch.manual_seed(42 + n)
        state = torch.randn(16, 2 ** n, dtype=torch.complex64)
        state = state / state.norm(dim=1, keepdim=True)
        yield "B/GeneralGates", n, 16, GeneralGates(n, 16), {
            "state": state.reshape(16, *([2] * n)), "angles": torch.randn(16, 8),
        }

    for n in (3, 4):
        torch.manual_seed(42 + n)
        factor = torch.randn(8, 2 ** n, 2 ** n, dtype=torch.complex64)
        rho = factor.bmm(factor.mH)
        trace = rho.diagonal(dim1=-2, dim2=-1).real.sum(-1)
        density = (rho / trace[:, None, None]).reshape(8, *([2] * (2 * n)))
        for wires in ([1], [n - 1, 0]):
            for mode, batch in (("shared", None), ("batch", 8)):
                label = f"C/{2 ** len(wires)}x{2 ** len(wires)}-{mode}"
                yield label, n, 8, DensityGate(wires, batch), {"density": density}


def run(base, inputs, device):
    model = copy.deepcopy(base).to(device)
    leaves = {k: v.detach().to(device, copy=True).requires_grad_() for k, v in inputs.items()}
    outputs = model(**leaves)
    if isinstance(outputs, torch.Tensor):  # Original PQCLayer objective.
        outputs = {"z": outputs}
        loss = outputs["z"].square().mean()
    else:
        # A fixed CPU probe gives both runs the same upstream gradient, including
        # off-diagonal and imaginary components that a trace loss would miss.
        generator = torch.Generator().manual_seed(197)
        loss = 0
        for out in outputs.values():
            probe = torch.randn(out.shape, generator=generator, dtype=out.dtype).to(device)
            term = out.real * probe.real
            if out.is_complex():
                term = term + out.imag * probe.imag
            loss = loss + term.sum() / out.size(0)
    loss.backward()
    gradients = {}
    for name, tensor in {**dict(model.named_parameters()), **leaves}.items():
        if tensor.requires_grad:
            if tensor.grad is None:
                raise RuntimeError(f"Missing gradient for {name}")
            gradients[name] = tensor.grad.detach().cpu()
    return {k: v.detach().cpu() for k, v in outputs.items()}, gradients


def max_errors(reference, target):
    if reference.keys() != target.keys():
        raise ValueError("Reference and target tensor names differ")
    errors = {}
    for name, ref in reference.items():
        actual = target[name]
        if actual.shape != ref.shape or actual.dtype != ref.dtype:
            raise ValueError(f"{name}: expected {ref.shape} {ref.dtype}, got {actual.shape} {actual.dtype}")
        error = (actual - ref).abs().max().item()
        errors[name] = error if math.isfinite(error) else None
    return errors


def worst(errors):
    if not errors or None in errors.values():
        return "n/a"
    return f"{max(errors.values()):.3e}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--backend", help="Set TQ_COMPLEX_BACKEND for the target")
    parser.add_argument("--tol", type=float, default=1e-5)
    parser.add_argument("--out", type=Path, help="Write detailed per-tensor errors to JSON")
    args = parser.parse_args()
    if not math.isfinite(args.tol) or args.tol <= 0:
        parser.error("--tol must be finite and positive")
    if args.backend is not None:
        os.environ["TQ_COMPLEX_BACKEND"] = args.backend
    # Import after backend selection, including for backends configured at import.
    gw = import_module("torchquantum.functional.gate_wrapper")
    backend = os.environ.get("TQ_COMPLEX_BACKEND")
    rows = []
    print(f"Target {args.device}, TQ_COMPLEX_BACKEND={backend!r}, max absolute error < {args.tol:g}")
    print(f"{'Case':<16} {'Wires':>5} {'Batch':>5} {'Forward max':>12} {'Grad max':>12}  Result")
    for name, n, batch, model, inputs in cases():
        row = {"case": name, "n_wires": n, "batch_size": batch, "pass": False}
        rows.append(row)
        phase = "reference"
        try:
            with native_reference(gw):
                ref_out, ref_grad = run(model, inputs, "cpu")
            phase = "target"
            out, grad = run(model, inputs, args.device)
            phase = "comparison"
            row["forward"] = max_errors(ref_out, out)
            row["gradients"] = max_errors(ref_grad, grad)
            errors = [*row["forward"].values(), *row["gradients"].values()]
            row["pass"] = all(e is not None and e < args.tol for e in errors)
        except Exception as exc:
            row["error"] = f"{phase}: {type(exc).__name__}: {exc}"
        result = "PASS" if row["pass"] else "FAIL"
        print(f"{name:<16} {n:5} {batch:5} {worst(row.get('forward')):>12} "
              f"{worst(row.get('gradients')):>12}  {result}", flush=True)
        if "error" in row:
            print(f"  {row['error']}", flush=True)

    passed = all(row["pass"] for row in rows)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        report = {"device": args.device, "backend": backend, "tol": args.tol,
                  "pass": passed, "cases": rows}
        args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
