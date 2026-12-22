"""Exercise the 12 fixed and Euler plugins through the public device API.

Run from the PPO-Q checkout with python test_triton_gates.py -v.
"""
import os
import sys
import unittest
from importlib import import_module
from itertools import permutations
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent / "third_party" / "torchquantum"))
import torchquantum as tq
from torchquantum.functional import memory_opt
from torchquantum.functional.triton_gate_registry import try_registered_bwd_direct
from torchquantum.functional.triton_kernels import is_triton_available
from test_triton_cy import random_input

gw = import_module("torchquantum.functional.gate_wrapper")
gpu = unittest.skipUnless(is_triton_available(), "CUDA/PPU Triton runtime required")
# (wire count, angle count), specified independently of the registration.
GATES = {"ch": (2, 0), "csx": (2, 0), "iswap": (2, 0), "sswap": (2, 0),
         "c3x": (4, 0), "c4x": (5, 0), "u2": (1, 2), "u3": (1, 3), "rot": (1, 3),
         "cu2": (2, 2), "cu3": (2, 3), "crot": (2, 3)}


def placements(arity):
    # Distinct wire orders on three qubits, then vary the target for MCX.
    if arity <= 2:
        for wires in permutations(range(3), arity):
            yield 3, 3, list(wires)
    else:
        for i in range(arity):
            wires = list(range(arity))
            yield arity, 3, wires[i:] + wires[:i]
    yield arity, 1, list(reversed(range(arity)))
    yield 6, 128, [5, 0, 3, 1, 4][:arity]


def evaluate(name, x, g, p, wires, density, inverse, level, state_grad=True, param_grad=True):
    n = (x.ndim - 1) // (2 if density else 1)
    dev = (tq.NoiseDevice if density else tq.QuantumDevice)(
        n, bsz=len(x), device=x.device, triton_level=level, fusion=False, memory_mode="none")
    attr = "densities" if density else "states"
    inputs = []
    x = x.detach().requires_grad_(state_grad)
    if state_grad:
        inputs.append(x)
    if p is not None:
        p = p.detach().requires_grad_(param_grad)
        if param_grad:
            inputs.append(p)
    setattr(dev, attr, x)
    getattr(dev, name)(wires, params=p, inverse=inverse)
    y = getattr(dev, attr)
    grads = torch.autograd.grad(y, inputs, g)
    return tuple(t.detach().cpu() for t in (y, *grads))


def circuit(x, g, angles, density, level, mode):
    dev = (tq.NoiseDevice if density else tq.QuantumDevice)(
        5, bsz=len(x), device=x.device, triton_level=level, fusion=False, memory_mode=mode)
    attr = "densities" if density else "states"
    x = x.detach().requires_grad_()
    a, b, c = [p.detach().requires_grad_() for p in angles]
    setattr(dev, attr, x)
    # Reuse parameters at multiple sites, including non-adjacent controls.
    dev.u2(2, params=a)
    dev.c3x([3, 1, 4, 0])
    dev.ch([2, 4])
    dev.u(3, params=b, inverse=True)
    dev.sswap([1, 0])
    dev.crot([0, 3], params=c)
    dev.cy([3, 1])
    dev.cu2([4, 1], params=a, inverse=True)
    dev.csx([1, 2], inverse=True)
    dev.rot(0, params=c, inverse=True)
    dev.iswap([3, 4])
    dev.c4x([4, 2, 1, 0, 3])
    dev.cu3([0, 2], params=b)
    y = getattr(dev, attr)
    grads = torch.autograd.grad(y, (x, a, b, c), g)
    return tuple(t.detach().cpu() for t in (y, *grads))


@patch.dict(os.environ, TQ_COMPLEX_BACKEND="native")
class TestGatePlugins(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(2718)

    def test_registry_and_cpu_fallback(self):
        for name, (arity, width) in GATES.items():
            with self.subTest(name=name):
                spec = tq.get_triton_gate_spec(name)
                self.assertEqual(spec.arity, arity)
                self.assertEqual(spec.requires_params, bool(width))
                self.assertTrue(spec.supports_inverse)
                self.assertEqual(spec.bwd_direct is not None, bool(width))
                wires = list(range(arity))
                p = torch.randn(3, width) if width else None
                x = random_input(arity, 3, False)
                self.assertIsNone(tq.try_apply_registered_triton_gate(x, False, name, wires, p, False))
                dev = tq.QuantumDevice(arity, bsz=3, triton_level=2, fusion=False)
                dev.states = x
                getattr(dev, name)(wires, params=p)
                getattr(dev, name)(wires, params=p, inverse=True)
                torch.testing.assert_close(dev.states, x, atol=1e-6, rtol=0)

    @gpu
    def test_batch_inverse_and_backward(self):
        count = 0
        worst = [0., 0., 0.]
        for name, (arity, width) in GATES.items():
            for n, batch, wires in placements(arity):
                for density in (False, True):
                    x = random_input(n, batch, density)
                    g = torch.randn_like(x) / batch**0.5
                    for rows in ([1, batch] if width and batch > 1 else [1]):
                        p = torch.randn(rows, width) * 3 if width else None
                        for inv in (False, True):
                            with self.subTest(name=name, batch=batch, wires=wires, density=density,
                                              rows=rows, inverse=inv):
                                a, v = x.cuda(), g.cuda()
                                if inv and a.ndim >= 3:
                                    a = a.transpose(1, 2).contiguous().transpose(1, 2).conj()
                                    v = v.transpose(1, 2).contiguous().transpose(1, 2).conj()
                                ref = evaluate(name, a.cpu(), v.cpu(), p, wires, density, inv, 0)
                                with patch.object(gw, "_build_gate_matrix", side_effect=AssertionError(name)):
                                    got = evaluate(name, a, v, p.cuda() if width else None,
                                                   wires, density, inv, 2)
                                torch.testing.assert_close(got, ref, atol=1e-5, rtol=0)
                                for i, (actual, expected) in enumerate(zip(got, ref)):
                                    worst[i] = max(worst[i], (actual - expected).abs().max().item())
                                count += 1
        print(f"{count} single-gate cases, max abs error (y, dx, dp) {worst}")

    @gpu
    def test_partial_gradients_and_adjoint_adapter(self):
        for name, (arity, width) in GATES.items():
            if not width:
                continue
            wires = [2, 0][:arity]
            for density in (False, True):
                x = random_input(3, 3, density)
                g = torch.randn_like(x)
                # A noncontiguous CPU vector shared by the batch.
                p = torch.randn(width * 2, dtype=torch.float64)[::2]
                with self.subTest(name=name, density=density):
                    y, dx, dp = evaluate(name, x, g, p, wires, density, True, 0)
                    with patch.object(gw, "_build_gate_matrix", side_effect=AssertionError(name)):
                        a = evaluate(name, x.cuda(), g.cuda(), p, wires, density, True, 2, param_grad=False)
                        b = evaluate(name, x.cuda(), g.cuda(), p, wires, density, True, 2, state_grad=False)
                    torch.testing.assert_close(a, (y, dx), atol=1e-5, rtol=0)
                    torch.testing.assert_close(b, (y, dp), atol=1e-5, rtol=0)
                    if not density:
                        for need_state in (False, True):
                            grad, angle = try_registered_bwd_direct(
                                name, x.cuda(), p, g.cuda(), wires, True, need_state)
                            if need_state:
                                torch.testing.assert_close(grad.cpu(), dx, atol=1e-5, rtol=0)
                            else:
                                self.assertIsNone(grad)
                            torch.testing.assert_close(angle, dp, atol=1e-5, rtol=0)

    @gpu
    def test_numpy_wire_indices(self):
        for density in (False, True):
            x = random_input(5, 3, density)
            g = torch.randn_like(x)
            for name, (arity, width) in {"cy": (2, 0), **GATES}.items():
                p = torch.randn(3, width) if width else None
                wires = [4, 0, 2, 1, 3][:arity]
                ref = evaluate(name, x, g, p, wires, density, True, 0)
                for dtype in (np.int32, np.int64):
                    indices = [dtype(w) for w in wires]
                    with self.subTest(name=name, density=density, dtype=dtype), \
                         patch.object(gw, "_build_gate_matrix", side_effect=AssertionError(name)):
                        got = evaluate(name, x.cuda(), g.cuda(), p, indices, density, True, 2)
                        torch.testing.assert_close(got, ref, atol=1e-5, rtol=0)

    def test_operator_shared_vector(self):
        for name, cls in (("u2", tq.U2), ("u3", tq.U3), ("rot", tq.Rot),
                          ("cu2", tq.CU2), ("cu3", tq.CU3), ("crot", tq.CRot)):
            arity, width = GATES[name]
            wires = [2, 0][:arity]
            x = random_input(3, 3, False)
            g = torch.randn_like(x)
            p = torch.randn(width)
            ref = evaluate(name, x, g, p[None], wires, False, False, 0)
            for level in ([0, 1, 2] if is_triton_available() else [0]):
                with self.subTest(name=name, level=level):
                    device = "cuda" if level else "cpu"
                    dev = tq.QuantumDevice(3, bsz=3, device=device, triton_level=level, fusion=False)
                    a = x.to(device).requires_grad_()
                    v = p.to(device).detach().requires_grad_()
                    dev.states = a
                    with patch.object(gw, "_build_gate_matrix", wraps=gw._build_gate_matrix) as build:
                        cls()(dev, wires=np.int64(wires[0]) if arity == 1 else wires, params=v)
                        y = dev.states
                        dx, dp = torch.autograd.grad(y, (a, v), g.to(device))
                    self.assertEqual(build.called, level < 2)
                    got = tuple(t.detach().cpu() for t in (y, dx, dp))
                    torch.testing.assert_close(got, (ref[0], ref[1], ref[2][0]), atol=1e-5, rtol=0)

    def test_unified_benchmark_coverage(self):
        import bench_tier2

        expected = {"cy": (2, 0), **GATES}
        self.assertEqual(bench_tier2.PLUGIN_GATES, expected)
        seen = set()
        for meta, _, inputs in bench_tier2.gate_cases():
            name = meta["case"]
            if name not in expected:
                continue
            arity, width = expected[name]
            wires = meta["wires"]
            self.assertEqual(len(set(wires)), arity)
            self.assertTrue(all(0 <= w < meta["n_wires"] for w in wires))
            rows = 1 if meta["layout"] == "shared" else meta["batch_size"]
            self.assertEqual(inputs["params" if width else "upstream"].shape, (rows, width or 1))
            seen.add((name, meta["kind"], meta["layout"], meta["inverse"]))
        self.assertEqual(seen, {
            (name, kind, layout, inverse)
            for name, (_, width) in expected.items()
            for kind in ("state", "density")
            for layout in (("shared", "batch") if width else ("upstream",))
            for inverse in (False, True)
        })

    @gpu
    def test_ineligible_inputs(self):
        x = random_input(3, 3, False).cuda()
        p = torch.randn(3, 3, device=x.device)
        for state, wires, params in [(x.to(torch.complex128), [0, 1], p),
                                     (x, [0], p), (x, [1, 1], p), (x, [3, 0], p),
                                     (x, [0, 1], p[:2]), (x, [0, 1], p[:, :2]),
                                     (x, [0, 1], p.to(torch.complex64)), (x, [0, 1], None)]:
            self.assertIsNone(tq.try_apply_registered_triton_gate(state, False, "cu3", wires, params, False))
        self.assertIsNone(tq.try_apply_registered_triton_gate(x, False, "iswap", [0, 1], p, False))

    @gpu
    def test_all_thirteen_in_one_circuit(self):
        worst = [0.] * 5
        for density in (False, True):
            x = random_input(5, 3, density)
            g = torch.randn_like(x) / 3
            angles = (torch.randn(1, 2), torch.randn(3, 3), torch.randn(1, 3))
            ref = circuit(x, g, angles, density, 0, "none")
            for mode in ("none", "checkpoint", "adjoint"):
                with self.subTest(density=density, mode=mode), \
                     patch.object(gw, "_build_gate_matrix", side_effect=AssertionError("forward fallback")), \
                     patch.object(memory_opt, "_build_gate_matrix", side_effect=AssertionError("VJP fallback")):
                    got = circuit(x.cuda(), g.cuda(), [p.cuda() for p in angles], density, 2, mode)
                    torch.testing.assert_close(got, ref, atol=1e-5, rtol=0)
                    for i, (actual, expected) in enumerate(zip(got, ref)):
                        worst[i] = max(worst[i], (actual - expected).abs().max().item())
        print(f"6 circuit cases, max abs error (y, dx, da, db, dc) {worst}")


if __name__ == "__main__":
    unittest.main()
