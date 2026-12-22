"""Run with python test_triton_cy.py -v. GPU cases require CUDA/PPU Triton."""

import os
import sys
import unittest
from importlib import import_module
from itertools import permutations
from pathlib import Path
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent / "third_party" / "torchquantum"))
import torchquantum as tq
from torchquantum.functional import triton_gates_controlled as controlled
from torchquantum.functional.triton_kernels import is_triton_available

gw = import_module("torchquantum.functional.gate_wrapper")
gpu = unittest.skipUnless(is_triton_available(), "CUDA/PPU Triton runtime required")


def random_input(n, batch, density):
    # Two components give a mixed state with nontrivial ket/bra coherences.
    x = torch.randn(batch, 2 if density else 1, 2**n, dtype=torch.complex64)
    x /= x.norm(dim=-1, keepdim=True)
    x = x.mH @ x / 2 if density else x[:, 0]
    return x.reshape([batch] + [2] * (n * (2 if density else 1)))


def evaluate(x, grad, wires, inverse, density, level, mode="none", circuit=False):
    n = (x.ndim - 1) // (2 if density else 1)
    cls = tq.NoiseDevice if density else tq.QuantumDevice
    dev = cls(n, bsz=len(x), device=x.device, triton_level=level, fusion=False, memory_mode=mode)
    attr = "densities" if density else "states"
    x = x.detach().requires_grad_()
    setattr(dev, attr, x)
    inputs = [x]
    if circuit:
        theta = torch.tensor(0.37, device=x.device, requires_grad=True)
        inputs.append(theta)
        dev.ry(wires[0], params=theta)
    dev.cy(wires, inverse=inverse)
    if circuit:
        dev.rx(wires[1], params=theta, inverse=True)
    y = getattr(dev, attr)
    grads = torch.autograd.grad(y, inputs, grad)
    return tuple(t.detach().cpu() for t in (y, *grads))


class TestCY(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(158)
        env = patch.dict(os.environ, TQ_COMPLEX_BACKEND="native")
        env.start()
        self.addCleanup(env.stop)

    def test_basis_and_cpu_fallback(self):
        spec = tq.get_triton_gate_spec("CY")
        self.assertEqual(spec.arity, 2)
        self.assertFalse(spec.requires_params)
        self.assertTrue(spec.supports_inverse)
        basis = torch.eye(4, dtype=torch.complex64).reshape(4, 2, 2)
        expected = torch.stack([basis[0], basis[1], 1j * basis[3], -1j * basis[2]])
        self.assertIsNone(tq.try_apply_registered_triton_gate(basis, False, "cy", [0, 1], None, False))
        for device in (["cpu", "cuda"] if is_triton_available() else ["cpu"]):
            dev = tq.QuantumDevice(2, bsz=4, device=device, triton_level=2, fusion=False)
            dev.states = basis.to(device)
            dev.cy([0, 1])
            self.assertTrue(torch.equal(dev.states.cpu(), expected))
            dev.cy([0, 1], inverse=True)
            self.assertTrue(torch.equal(dev.states.cpu(), basis))

    @gpu
    def test_route_and_ineligible_inputs(self):
        state = random_input(3, 3, False).cuda()
        for x, wires, p in [(state.to(torch.complex128), [0, 1], None),
                            (state, [0, 0], None), (state, [0], None),
                            (state, [0, 3], None), (state, [0, 1], torch.tensor(1.))]:
            self.assertIsNone(tq.try_apply_registered_triton_gate(x, False, "cy", wires, p, False))
        # This route test also runs level 0 on device. HGGC has no complex
        # batched GEMM. Keep the CPU numerical references on native PyTorch.
        if torch.cuda.get_device_name().upper().startswith("PPU"):
            os.environ["TQ_COMPLEX_BACKEND"] = "autograd_4gemm"
        for level in (0, 1, 2):
            with patch.object(gw, "_build_gate_matrix", wraps=gw._build_gate_matrix) as matrix, \
                 patch.object(gw, "triton_apply_unitary_2q", wraps=gw.triton_apply_unitary_2q) as generic, \
                 patch.object(controlled, "_cy_forward", wraps=controlled._cy_forward) as direct:
                evaluate(state, state, [0, 2], True, False, level)
                self.assertEqual(matrix.called, level < 2)
                self.assertEqual(generic.called, level == 1)
                self.assertEqual(direct.call_count, 2 if level == 2 else 0)

    @gpu
    def test_forward_backward(self):
        cases = [(4, 3, list(w), density) for w in permutations(range(4), 2)
                 for density in (False, True)]
        cases += [(2, 1, [1, 0], False), (7, 128, [4, 2], False),
                  (13, 32, [0, 12], False), (2, 1, [0, 1], True),
                  (3, 128, [2, 0], True), (5, 32, [3, 1], True)]
        worst = [0., 0.]
        for n, batch, wires, density in cases:
            x = random_input(n, batch, density)
            grad = torch.randn_like(x)
            for inv in (False, True):
                with self.subTest(n=n, batch=batch, wires=wires, density=density, inverse=inv):
                    # Inverse cases also stress noncontiguous inputs and lazy conjugation.
                    a, g = x.cuda(), grad.cuda()
                    if inv:
                        a = a.transpose(1, 2).contiguous().transpose(1, 2).conj()
                        g = g.transpose(1, 2).contiguous().transpose(1, 2).conj()
                    ref = evaluate(a.cpu(), g.cpu(), wires, inv, density, 0)
                    with patch.object(gw, "_build_gate_matrix", side_effect=AssertionError("CY fell back")):
                        got = evaluate(a, g, wires, inv, density, 2)
                    self.assertTrue(torch.equal(a.cpu(), x.conj() if inv else x))
                    for i, (actual, expected) in enumerate(zip(got, ref)):
                        err = (actual - expected).abs().max().item()
                        self.assertLess(err, 1e-5)
                        worst[i] = max(worst[i], err)
        print(f"{len(cases)*2} CY cases, max abs error (output, input gradient): {worst}")

    @gpu
    def test_memory_modes_with_trainable_neighbors(self):
        worst = [0., 0., 0.]
        for density in (False, True):
            x = random_input(4, 3, density)
            g = torch.randn_like(x) / x.numel()
            ref = evaluate(x, g, [3, 0], True, density, 0, circuit=True)
            for mode in ("none", "checkpoint", "adjoint"):
                with self.subTest(density=density, mode=mode):
                    got = evaluate(x.cuda(), g.cuda(), [3, 0], True, density, 2, mode, circuit=True)
                    for i, (actual, expected) in enumerate(zip(got, ref)):
                        err = (actual - expected).abs().max().item()
                        self.assertLess(err, 1e-5)
                        worst[i] = max(worst[i], err)
        print(f"6 circuit cases, max abs error (output, input gradient, angle gradient): {worst}")


if __name__ == "__main__":
    unittest.main()
