"""Independent CPU oracles, public device dispatch and long parameter reductions."""
import argparse
import json
import math
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent / "third_party" / "torchquantum"))
import torchquantum as tq
from torchquantum.functional.triton_gate_registry import try_registered_bwd_direct
from torchquantum.functional.triton_kernels import is_triton_available, triton


# Representative arity for variable-width gates, number of real parameters.
GATES = {
    "i": (1, 0), "shadamard": (1, 0), "dcx": (2, 0), "ecr": (2, 0),
    "rccx": (3, 0), "c3sx": (4, 0), "rc3x": (4, 0), "multicnot": (5, 0),
    "multixcnot": (5, 0), "qft": (4, 0), "r": (1, 2), "cu": (2, 4),
    "singleexcitation": (2, 1), "xxplusyy": (2, 2), "xxminyy": (2, 2),
    "multirz": (5, 1), "globalphase": (0, 1),
}
SEED = 7241
ERRORS = []
GPU = unittest.skipUnless(is_triton_available(), "Requires Triton on CUDA/PPU")


def matrix(name, p, k):
    """CPU complex128. Fixed gates use TorchQuantum's published complex64 constants."""
    size = 1 << k
    u = torch.eye(size, dtype=torch.complex128)
    if name == "qft":
        return torch.fft.ifft(u, norm="ortho")
    if name in ("multicnot", "multixcnot"):
        a = size - 2 if name == "multicnot" else 0
        u[[a, a + 1]] = u[[a + 1, a]]
        return u
    if p is None:
        return tq.functional.mat_dict[name].to(torch.complex128)
    if name == "globalphase":
        return u * torch.exp(1j * p[0])
    if name == "multirz":
        signs = p.new_tensor([(-1) ** j.bit_count() for j in range(size)])
        return torch.diag(torch.exp(-0.5j * signs * p[0]))
    c, s = torch.cos(p[0] / 2), torch.sin(p[0] / 2)
    if name == "cu":
        _, phi, lam, gamma = p
        block = torch.stack((c, -s * torch.exp(1j * lam), s * torch.exp(1j * phi),
                             c * torch.exp(1j * (phi + lam)))).view(2, 2)
        u[2:, 2:] = torch.exp(1j * gamma) * block
    else:
        a, b = {"r": (0, 1), "singleexcitation": (1, 2),
                "xxplusyy": (1, 2), "xxminyy": (0, 3)}[name]
        u[a, a] = u[b, b] = c
        if name == "singleexcitation":
            u[a, b], u[b, a] = -s, s
        else:
            beta = p[1] if name == "xxplusyy" else -p[1]
            u[a, b] = -1j * s * torch.exp(1j * beta)
            u[b, a] = -1j * s * torch.exp(-1j * beta)
    return u


def reference(name, x, p, wires, inverse, density, repeats):
    """Contract the matrix against the requested axes, including the conjugate bra."""
    k = len(wires)
    u = (matrix(name, None, k)[None] if p is None else
         torch.stack([matrix(name, row, k) for row in p.view(-1, GATES[name][1])]))
    if inverse:
        u = u.mH
    for _ in range(repeats):
        for offset, op in [(0, u)] + ([((x.ndim - 1) // 2, u.conj())] if density else []):
            axes = [1 + offset + w for w in wires]
            order = [0] + axes + [i for i in range(1, x.ndim) if i not in axes]
            y = x.permute(order)
            y = (op @ y.reshape(len(x), 1 << k, -1)).view_as(y)
            x = y.permute([order.index(i) for i in range(x.ndim)])
    return x


def call_gate(q, name, wires, param, inverse=False):
    getattr(tq.functional, name)(q, wires=wires, params=param,
                                 n_wires=len(wires), inverse=inverse)


def run(name, x, p, g, wires, inverse, density, mode, repeats, device):
    x = x.to(device, torch.complex64).detach().requires_grad_()
    if p is not None:
        p = p.to(device, torch.float32).detach().requires_grad_()
    n = (x.ndim - 1) // (2 if density else 1)
    q = (tq.NoiseDevice if density else tq.QuantumDevice)(
        n, bsz=len(x), device=device, triton_level=2, fusion=False, memory_mode=mode)
    attr = "densities" if density else "states"
    setattr(q, attr, x)
    for _ in range(repeats):
        call_gate(q, name, wires, p, inverse)
    y = getattr(q, attr)
    grads = torch.autograd.grad(y, (x, p) if p is not None else (x,), g.to(x))
    return (y, *grads)


def compare(name, case, got, ref, **details):
    errors = dict(gate=name, case=case, **details)
    assert len(got) == len(ref)
    for key, actual, expected in zip(("output", "input_grad", "param_grad"), got, ref):
        a, b = actual.detach().cpu(), expected.detach().cpu()
        a = a.to(b)
        errors[key] = (a - b).abs().max().item()
        torch.testing.assert_close(a, b, atol=1e-5, rtol=0, msg=lambda m: f"{errors}\n{m}")
    ERRORS.append(errors)


class RemainingGates(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(SEED)

    def check(self, name, wires, density, inverse, rows, mode, device, repeats=1):
        n = 5 if density else 6
        shape = (3,) + (2,) * (2 * n if density else n)
        width = GATES[name][1]
        x = torch.randn(shape, dtype=torch.complex64).to(torch.complex128)
        x = (x / x.flatten(1).norm(dim=1).view(-1, *([1] * (x.ndim - 1)))).requires_grad_()
        g = torch.randn_like(x, dtype=torch.complex64).to(x) / math.sqrt(x.numel())
        p = (torch.randn(rows, width).double().requires_grad_() if width else None)
        if p is not None and inverse and rows == 1:
            p = p.flatten().detach().requires_grad_()
        ref = reference(name, x, p, wires, inverse, density, repeats)
        grads = torch.autograd.grad(ref, (x, p) if width else (x,), g)
        got = run(name, x, p, g, wires, inverse, density, mode, repeats, device)
        compare(name, device, got, (ref, *grads), wires=wires, density=density,
                inverse=inverse, rows=rows, mode=mode, repeats=repeats)

    def test_registry_and_fallback(self):
        for name, (k, width) in GATES.items():
            spec = tq.get_triton_gate_spec(name)
            self.assertIsNotNone(spec, name)
            self.assertEqual(spec.bwd_direct is not None, bool(width))
            self.check(name, list(range(k)), False, True, 1, "none", "cpu")

    @GPU
    @patch("torchquantum.functional.gate_wrapper._build_gate_matrix",
           side_effect=AssertionError("unexpected matrix fallback"))
    def test_dispatch(self, _):
        for name, (k, width) in GATES.items():
            for density in (False, True):
                for inverse in (False, True):
                    wires = [4, 0, 3, 1, 2][:k]
                    if inverse:
                        wires.reverse()
                    for rows in ((1, 3) if width else (1,)):
                        with self.subTest(name=name, density=density, inverse=inverse, rows=rows):
                            self.check(name, wires, density, inverse, rows, "none", "cuda")
            for mode in ("checkpoint", "adjoint"):
                with self.subTest(name=name, mode=mode):
                    self.check(name, list(range(k)), False, True, 1, mode, "cuda", repeats=2)

    @GPU
    def test_long_reduction(self):
        # Repeating spectator amplitudes produces a known large reduction.
        # Even per-example gradients have >=1024 blocks, beyond the atomic path.
        for name, (k, width) in GATES.items():
            if not width:
                continue
            for rows in (1, 2):
                with self.subTest(name=name, rows=rows):
                    n = 19
                    copies = 1 << (n - k)
                    wires = list(range(k))
                    p = torch.randn(rows, width).double().requires_grad_()
                    x = torch.randn((2,) + (2,) * k, dtype=torch.complex64).to(torch.complex128).requires_grad_()
                    g = torch.randn_like(x, dtype=torch.complex64).to(x) / x.numel()
                    inv = rows == 2
                    y = reference(name, x, p, wires, inv, False, 1)
                    dx, dp = torch.autograd.grad(y, (x, p), g)

                    def lift(t):
                        return t.detach().to("cuda", torch.complex64).reshape(2, -1, 1).expand(
                            2, 1 << k, copies).contiguous().view((2,) + (2,) * n)

                    state, param = lift(x).requires_grad_(), p.detach().to("cuda", torch.float32).requires_grad_()
                    grad = lift(g / copies)
                    out = tq.try_apply_registered_triton_gate(state, False, name, wires, param, inv)
                    ds, da = torch.autograd.grad(out, (state, param), grad)
                    compare(name, "partials", (out, ds * copies, da), (lift(y), lift(dx), dp), rows=rows)
                    direct = try_registered_bwd_direct(name, state, param, grad, wires, inv, False)
                    self.assertIsNone(direct[0])
                    torch.testing.assert_close(direct[1], dp.to(da), atol=1e-5, rtol=0)

    @GPU
    def test_wide_qft(self):
        x = torch.randn(2, 4096, dtype=torch.complex64)
        for inv in (False, True):
            y = tq.try_apply_registered_triton_gate(x.cuda().reshape(2, *([2] * 12)), False,
                                                    "qft", list(range(12)), None, inv)
            ref = (torch.fft.fft if inv else torch.fft.ifft)(x.to(torch.complex128), norm="ortho")
            compare("qft", "wide", (y.view_as(x),), (ref,), inverse=inv)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--json", type=Path)
    args, argv = parser.parse_known_args()
    result = unittest.main(argv=[sys.argv[0], *argv], exit=False).result
    if args.json:
        data = dict(seed=SEED, torch=torch.__version__, triton=triton and triton.__version__,
                    device=torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu",
                    passed=result.wasSuccessful(), skipped=len(result.skipped), results=ERRORS)
        args.json.write_text(json.dumps(data, indent=2) + "\n", encoding="utf8")
    sys.exit(not result.wasSuccessful())
