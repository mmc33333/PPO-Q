"""Long Triton gradient reductions checked against one- and two-qubit CPU matrices."""
import math
import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent / "third_party" / "torchquantum"))
from torchquantum.functional.triton_gate_registry import (
    try_apply_registered_triton_gate, try_registered_bwd_direct,
)
from torchquantum.functional.triton_kernels import is_triton_available


PAULI = ("crx", "cry", "rxx", "ryy", "rzx")
EULER = ("u2", "u3", "rot", "cu2", "cu3", "crot")


def matrix(name, p):
    """Independent complex128 reference for one row of angles."""
    eye = torch.eye(2, dtype=torch.complex128)
    if name in PAULI:
        x = torch.tensor([[0, 1], [1, 0]], dtype=eye.dtype)
        y = torch.tensor([[0, -1j], [1j, 0]], dtype=eye.dtype)
        z = torch.tensor([[1, 0], [0, -1]], dtype=eye.dtype)
        a = {"crx": x, "cry": y, "rxx": torch.kron(x, x),
             "ryy": torch.kron(y, y), "rzx": torch.kron(z, x)}[name]
        t = p[0] / 2
        u = t.cos() * torch.eye(len(a), dtype=a.dtype) - 1j * t.sin() * a
    else:
        if name.endswith("rot"):
            lam, theta, phi = p
            phase = torch.exp(-0.5j * (phi + lam))
        else:
            theta = p.new_tensor(math.pi / 2) if name.endswith("u2") else p[0]
            phi, lam = p[-2:]
            phase = 1
        c, s = (theta / 2).cos(), (theta / 2).sin()
        u = phase * torch.stack((c, -s * torch.exp(1j * lam), s * torch.exp(1j * phi),
                                 c * torch.exp(1j * (phi + lam)))).reshape(2, 2)
    return torch.block_diag(eye, u) if name.startswith("c") else u


@unittest.skipUnless(is_triton_available(), "CUDA/PPU Triton runtime required")
class PluginReductionTests(unittest.TestCase):
    def check_gate(self, name, shared, inverse, density=False):
        width = 1 if name in PAULI else 2 if name.endswith("u2") else 3
        arity = 1 if name in ("rot", "u2", "u3") else 2
        rows = 1 if shared else 2
        p = torch.tensor([[0.71, -0.52, 1.17], [-0.23, 0.62, -1.34]],
                         dtype=torch.float64)[:rows, :width].requires_grad_()
        u = torch.stack([matrix(name, row) for row in p])
        if inverse:
            u = u.mH
        shape = (rows, 2**arity, 2**arity if density else 1)
        rng = torch.Generator().manual_seed(427)
        x = torch.randn(shape, dtype=torch.complex128, generator=rng).requires_grad_()
        g = torch.randn(shape, dtype=torch.complex128, generator=rng) / x[0].numel()
        y = u @ x @ u.mH if density else u @ x
        dx, dp = torch.autograd.grad(y, (x, p), g)

        # Either repeat each state over many samples, or put the gate on the
        # highest wires and repeat each amplitude over all spectator bits.
        # Scale the cotangent so d(params) stays identical to the CPU oracle.
        batch = 32768 if shared else rows
        n = arity if shared else (10 if density else 21)
        d, copies = 2**arity, 2**(n - arity)
        repeats = (batch // rows) * copies * (copies if density else 1)

        def lift(t):
            t = t.detach().to("cuda", torch.complex64)
            if density:
                t = t[:, :, None, :, None].expand(batch, d, copies, d, copies)
            else:
                t = t.expand(batch, d, copies)
            return t.contiguous().view((batch,) + (2,) * (n * (2 if density else 1)))

        state = lift(x).requires_grad_()
        param = p.detach().to("cuda", torch.float32).requires_grad_()
        grad = lift(g / repeats)
        wires = list(range(arity))
        out = try_apply_registered_triton_gate(state, density, name, wires, param, inverse)
        self.assertIsNotNone(out)
        ds, da = torch.autograd.grad(out, (state, param), grad)
        self.assertLess((out.detach() - lift(y)).abs().max().item(), 1e-5)
        self.assertLess((ds - lift(dx / repeats)).abs().max().item() * repeats, 1e-5)
        torch.testing.assert_close(da, dp.to(da), atol=1e-5, rtol=0)
        if not density:
            direct = try_registered_bwd_direct(name, state, param, grad, wires, inverse, shared)
            self.assertIsNotNone(direct)
            if shared:
                self.assertLess((direct[0] - ds).abs().max().item() * repeats, 1e-5)
            else:
                self.assertIsNone(direct[0])
            torch.testing.assert_close(direct[1], dp.to(da), atol=1e-5, rtol=0)

    def test_state(self):
        for name in PAULI + EULER:
            for shared in (True, False):
                with self.subTest(name=name, shared=shared):
                    self.check_gate(name, shared=shared, inverse=not shared)

    def test_euler_density(self):
        for name in EULER:
            with self.subTest(name=name):
                self.check_gate(name, shared=False, inverse=False, density=True)


if __name__ == "__main__":
    unittest.main()
