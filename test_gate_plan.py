"""Dynamic inputs, cache invalidation and replay for the local gate dispatcher."""
import gc
from importlib import reload
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
import weakref

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent / "third_party" / "torchquantum"))
import torchquantum as tq
from torchquantum.functional import triton_gate_registry as reg, triton_tier2_gates as tier2
from torchquantum.functional.triton_kernels import is_triton_available


class PlanTests(unittest.TestCase):
    def setUp(self):
        reg._state_plan.cache_clear()
        self.addCleanup(reg._state_plan.cache_clear)

    def test_bounded_static_plans(self):
        limit = reg._state_plan.cache_info().maxsize
        self.assertTrue(0 < limit <= 1024)
        v = reg._registry_version
        for i in range(limit + 1):
            wires = tuple(k for k in range(12) if (i + 1) & (1 << k))
            self.assertTrue(callable(reg._state_plan(v, 'multicnot', 12, wires)))
        self.assertEqual(reg._state_plan.cache_info().currsize, limit)
        for wires in [(), (0, 0), (2, 0), (-1, 0), (1,)]:
            self.assertIsNone(reg._state_plan(v, "cnot", 2, wires))

    def test_overwrite_and_unregister(self):
        v = reg._registry_version
        self.assertIsNotNone(reg._state_plan(v, "cnot", 2, (0, 1)))
        x = torch.ones(1, 2, 2)
        # Restore the exact spec object, including its built-in fast path.
        with patch.dict(reg._gates):
            allowed = [True]
            reg.register_triton_gate("cnot", aliases=("cx",), overwrite=True, arity=2,
                                     apply_state=lambda t, *args: t + 2,
                                     check_eligible=lambda *args: allowed[0])
            self.assertGreater(reg._registry_version, v)
            self.assertEqual(reg._state_plan.cache_info().currsize, 0)
            args = (x, False, "CX", [0, 1], None, False)
            torch.testing.assert_close(reg._apply_available_gate(*args), x + 2)
            with patch.object(tier2, "is_triton_available", side_effect=AssertionError):
                torch.testing.assert_close(reg.try_apply_registered_triton_gate(*args), x + 2)
            allowed[0] = False
            self.assertIsNone(reg._apply_available_gate(*args))
            reg.unregister_triton_gate("cx")
            self.assertIsNone(reg._apply_available_gate(*args))
            self.assertIsNone(reg.get_triton_gate_spec("cnot"))

    def test_registry_reload_preserves_builtin_plugins(self):
        names = reg.list_triton_gates(include_aliases=True)
        with patch.dict(vars(reg)):
            reload(reg)
            reg.register_triton_gate("multicnot", apply_state=lambda *args: None, overwrite=True)
            reload(reg)
            self.assertEqual(reg.list_triton_gates(include_aliases=True), names)
            spec = reg.get_triton_gate_spec("multicnot")
            self.assertIs(spec, reg._preparable["multicnot"][0])
            self.assertIsNotNone(spec.apply_density)
            self.assertEqual(reg._state_plan.cache_info().currsize, 0)

    @unittest.skipUnless(torch.cuda.is_available() and is_triton_available(), "requires GPU Triton")
    def test_hits_are_local_and_keep_no_tensors(self):
        x = torch.randn(3, 2, 2, 2, device="cuda", dtype=torch.complex64)
        angle = torch.tensor(.2, device="cuda", requires_grad=True)
        call = reg.try_apply_registered_triton_gate
        info = reg._state_plan.cache_info
        y = call(x, False, "cnot", [0, 2], None, False)
        torch.testing.assert_close(call(x, False, "CX", (0, 2), None, True), y)
        self.assertEqual((info().hits, info().misses), (1, 1))
        self.assertIsNotNone(call(x, False, "cnot", [2, 0], None, False))
        wide = x.unsqueeze(-1).expand(-1, -1, -1, -1, 2)
        self.assertIsNotNone(call(wide, False, "cnot", [0, 2], None, False))
        self.assertEqual(info().misses, 3)
        self.assertIsNotNone(call(x, False, "ry", [0], angle, False))
        old = info()
        for bad in (x.cpu(), x.to(torch.complex128), x.reshape(3, 2, 4), x[:, :1]):
            self.assertIsNone(call(bad, False, "ry", [0], angle, False))
        for bad in (None, angle.expand(2), angle.expand(3, 2), angle.to(torch.complex64)):
            self.assertIsNone(call(x, False, "ry", [0], bad, False))
        self.assertIsNotNone(call(wide, True, "ry", [0], angle, False))
        self.assertEqual(info(), old)
        refs = weakref.ref(x), weakref.ref(angle)
        del x, y, angle, wide, bad
        gc.collect()
        self.assertTrue(all(ref() is None for ref in refs))

    @unittest.skipUnless(torch.cuda.is_available() and is_triton_available(), "requires GPU Triton")
    def test_live_angles_inputs_and_backward(self):
        torch.manual_seed(879)
        for mode in ("none", "checkpoint", "adjoint"):
            for batch, inverse in [(3, False), (5, True), (2, False)]:
                with self.subTest(mode=mode, batch=batch):
                    state = torch.randn(batch, 8, device="cuda", dtype=torch.complex64, requires_grad=True)
                    cotangent = torch.randn_like(state)
                    shared = torch.tensor(.1 * batch, device="cuda", requires_grad=True)
                    angles = torch.randn(batch, 2, device="cuda", requires_grad=True)
                    params = (shared, angles[:, :1], shared)
                    q = tq.QuantumDevice(3, bsz=batch, device="cuda")
                    q.set_states(state)
                    with tq.triton_config(triton_level=2, fusion=False, memory_mode=mode):
                        for p in params:
                            tq.functional.ry(q, wires=1, params=p, inverse=inverse)
                    # Pending forward and replay must use the original snapshot.
                    with tq.triton_config(triton_level=0, memory_mode="none", fusion=False):
                        y = q.get_states_1d()
                        variables = (state, shared, angles)
                        actual = torch.autograd.grad((y.conj() * cotangent).real.sum(), variables)
                    a = (shared * 2 + angles[:, 0]) * (-.5 if inverse else .5)
                    c, s = a.cos()[:, None, None], a.sin()[:, None, None]
                    u, v = state.reshape(batch, 2, 2, 2).unbind(2)
                    ref = torch.stack((c*u - s*v, s*u + c*v), 2).reshape(batch, 8)
                    expected = torch.autograd.grad((ref.conj() * cotangent).real.sum(), variables)
                    for value, oracle in zip((y, *actual), (ref, *expected)):
                        torch.testing.assert_close(value, oracle, rtol=2e-5, atol=5e-6)
        self.assertGreaterEqual(reg._state_plan.cache_info().hits, 26)

    @unittest.skipUnless(torch.cuda.is_available() and is_triton_available(), "requires GPU Triton")
    def test_backend_switch_and_one_validation(self):
        q = tq.QuantumDevice(3, device="cuda", triton_level=2, fusion=False, memory_mode="none")
        apply = lambda: tq.functional.cnot(q, wires=[0, 1])
        with patch.object(tier2, "_wires", wraps=tier2._wires) as check:
            apply()
            apply()
            self.assertEqual(check.call_count, 1)
        info = reg._state_plan.cache_info()
        for level in (0, 1):
            q.set_triton_config(triton_level=level)
            apply()
            self.assertEqual(reg._state_plan.cache_info(), info)
        q.set_triton_config(triton_level=2)
        apply()
        self.assertEqual(reg._state_plan.cache_info().hits, info.hits + 1)


if __name__ == "__main__":
    unittest.main()
