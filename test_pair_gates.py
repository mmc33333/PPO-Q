"""Compare specialized amplitude-pair gates with CPU matrix evaluation."""
import sys
import unittest
from itertools import product
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent / "third_party" / "torchquantum"))
import torchquantum as tq
import torchquantum.functional as tqf
from torchquantum.functional.gate_wrapper import _apply_gate_direct_tensor
from torchquantum.functional.triton_kernels import is_triton_available

FIXED = ("hadamard", "paulix", "pauliy", "sx", "sxdg")
ANGLES = ("crx", "cry", "rxx", "ryy", "rzx")


class PairGateTests(unittest.TestCase):
    def test_cpu_fallback(self):
        state = torch.ones(2, 2, 2, dtype=torch.complex64)
        for name in FIXED + ANGLES:
            spec = tqf.get_triton_gate_spec(name)
            self.assertEqual(spec.arity, 2 if name in ANGLES else 1)
            theta = torch.zeros(2) if name in ANGLES else None
            self.assertIsNone(tqf.try_apply_registered_triton_gate(
                state, False, name, list(range(spec.arity)), theta, False))

    def compare(self, actual, expected):
        self.assertIsNotNone(actual)
        torch.testing.assert_close(actual.cpu(), expected, atol=3e-5, rtol=2e-5)

    def check_case(self, name, density, inverse, wires, shape, n=3, batch=3):
        dims = [batch] + [2] * (2 * n if density else n)
        x = torch.randn(dims, dtype=torch.complex64).transpose(1, -1).requires_grad_()
        g = torch.randn_like(x).conj()
        p = torch.randn(shape, requires_grad=True) if shape is not None else None
        ref = _apply_gate_direct_tensor(x, density, name, tqf.mat_dict[name], "bmm",
                                        list(wires), p, None, inverse, tq.TritonConfig(0))
        expected = torch.autograd.grad(ref, (x,) if p is None else (x, p), g)
        state = x.detach().cuda().requires_grad_()
        theta = None if p is None else p.detach().cuda().requires_grad_()
        y = tqf.try_apply_registered_triton_gate(state, density, name, wires, theta, inverse)
        self.compare(y, ref)
        inputs = (state,) if theta is None else (state, theta)
        grads = torch.autograd.grad(y, inputs, g.cuda())
        for actual, target in zip(grads, expected):
            self.compare(actual, target)
        if p is not None and not density:
            for need_state in (False, True):
                dx, dt = tqf.try_registered_bwd_direct(
                    name, state, theta, g.cuda(), wires, inverse, need_state)
                if need_state:
                    self.compare(dx, expected[0])
                else:
                    self.assertIsNone(dx)
                self.compare(dt, expected[1])

    @unittest.skipUnless(is_triton_available(), "CUDA/PPU Triton runtime required")
    def test_states_and_densities(self):
        torch.manual_seed(17)
        for name, density, inverse in product(FIXED + ANGLES, (False, True), (False, True)):
            wires = [(0,), (1,), (2,)] if name in FIXED else [(0, 2), (2, 0), (1, 2)]
            shapes = [None] if name in FIXED else [(), (1,), (1, 1), (3,), (3, 1)]
            for ws, shape in product(wires, shapes):
                with self.subTest(name=name, density=density, inverse=inverse, wires=ws, shape=shape):
                    self.check_case(name, density, inverse, ws, shape)

    @unittest.skipUnless(is_triton_available(), "CUDA/PPU Triton runtime required")
    def test_frontend_circuit(self):
        torch.manual_seed(37)
        initial = torch.randn(3, 2, 2, 2, dtype=torch.complex64)
        angles = torch.randn(3, len(ANGLES))
        weights = torch.randn_like(initial)

        def circuit(device, level, mode):
            x = initial.to(device).requires_grad_()
            p = angles.to(device).requires_grad_()
            dev = tq.QuantumDevice(3, bsz=3, device=device, triton_level=level,
                                   fusion=False, memory_mode=mode)
            dev.states = x
            for i, name in enumerate(FIXED):
                getattr(dev, name)(i % 3, inverse=bool(i % 2))
            for i, name in enumerate(ANGLES):
                getattr(dev, name)([2, i % 2], params=p[:, i], inverse=bool(i % 2))
            out = dev.states
            return (out, *torch.autograd.grad(out, (x, p), weights.to(device)))

        ref = circuit("cpu", 0, "none")
        for mode in ("none", "checkpoint", "adjoint"):
            with self.subTest(mode=mode):
                for actual, expected in zip(circuit("cuda", 2, mode), ref):
                    self.compare(actual, expected)

    @unittest.skipUnless(is_triton_available(), "CUDA/PPU Triton runtime required")
    def test_multiblock_and_partial_grads(self):
        torch.manual_seed(19)
        for name in ANGLES:
            with self.subTest(name=name):
                self.check_case(name, False, True, (9, 1), (), n=10)
                for train_angle in (True, False):
                    x = torch.randn(1, 2, 2, dtype=torch.complex64, device="cuda",
                                    requires_grad=not train_angle)
                    p = torch.tensor(0.3, dtype=torch.float64, requires_grad=train_angle)
                    y = tqf.try_apply_registered_triton_gate(x, False, name, [1, 0], p, True)
                    ref = _apply_gate_direct_tensor(x.cpu(), False, name, tqf.mat_dict[name],
                                                    "bmm", [1, 0], p, None, True, tq.TritonConfig(0))
                    target = p if train_angle else x
                    dy = torch.autograd.grad(y.real.sum(), target)[0]
                    expected = torch.autograd.grad(ref.real.sum(), target)[0]
                    self.compare(dy, expected.cpu())


if __name__ == "__main__":
    unittest.main()
