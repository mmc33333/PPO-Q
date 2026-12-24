"""Coverage and adapter parity for cached pure-state gates."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent / "third_party" / "torchquantum"))
from torchquantum.functional import triton_gate_registry as reg, triton_tier2_gates as tier2
from torchquantum.functional.triton_kernels import is_triton_available


# Keep these expectations independent of the implementation's plan metadata.
FIXED = ("cy chadamard csx iswap sswap c3x c4x shadamard dcx ecr rccx rc3x c3sx "
         "toffoli cswap qft").split()
WIDTHS = {"singleexcitation": 1, "r": 2, "xxplusyy": 2, "xxminyy": 2, "cu": 4,
          "u2": 2, "u3": 3, "rot": 3, "cu2": 2, "cu3": 3, "crot": 3}
GPU = unittest.skipUnless(is_triton_available(), "CUDA/PPU Triton runtime required")


def wires_for(spec):
    return (4, 0, 3, 1, 2)[:4 if spec.arity is None else spec.arity]


class FullPlanTests(unittest.TestCase):
    def setUp(self):
        reg._state_plan.cache_clear()
        self.addCleanup(reg._state_plan.cache_clear)

    def test_all_canonical_names_have_executable_plans(self):
        names = set(reg.list_triton_gates())
        self.assertEqual(len(names), 61)
        self.assertEqual(set(reg._preparable), names)
        for name in sorted(names):
            with self.subTest(name=name):
                spec = reg.get_triton_gate_spec(name)
                key = (reg._registry_version, name, 5, wires_for(spec))
                run = reg._state_plan(*key)
                self.assertTrue(callable(run))
                self.assertIs(reg._state_plan(*key), run)
        info = reg._state_plan.cache_info()
        self.assertEqual((info.misses, info.hits), (61, 61))

    def test_static_wire_guards(self):
        version = reg._registry_version
        for name in ("qft", "toffoli", "cswap"):
            for wires in [(), (1, 0, 1), (3, 0, 1), (-1, 0, 1)]:
                with self.subTest(name=name, wires=wires):
                    self.assertIsNone(reg._state_plan(version, name, 3, wires))
            if name != "qft":
                self.assertIsNone(reg._state_plan(version, name, 2, (0, 1)))
            first = reg._state_plan(version, name, 3, (2, 0, 1))
            second = reg._state_plan(version, name, 3, (1, 0, 2))
            self.assertTrue(callable(first) and callable(second))
            self.assertIsNot(first, second)

    def test_plugin_override_invalidates_prepared_alias(self):
        old = reg._registry_version
        self.assertTrue(callable(reg._state_plan(old, "u3", 3, (2,))))
        with patch.dict(reg._gates):
            # The replacement accepts a scalar. It must not inherit U3's shape check.
            reg.register_triton_gate("u3", aliases=("u",), overwrite=True, arity=1,
                                     apply_state=lambda state, wires, p, inv: state + p,
                                     check_eligible=lambda state, density, wires, p: p.ndim == 0)
            self.assertGreater(reg._registry_version, old)
            self.assertEqual(reg._state_plan.cache_info().currsize, 0)
            x = torch.zeros(1, 2, 2, 2)
            args = (x, False, "U", [2])
            torch.testing.assert_close(reg._apply_available_gate(*args, torch.tensor(2.), False), x + 2)
            self.assertIsNone(reg._apply_available_gate(*args, torch.ones(3), False))
            self.assertEqual(reg._state_plan.cache_info().currsize, 0)

    @GPU
    def test_cold_and_hot_calls_match_uncached_adapters(self):
        torch.manual_seed(379)
        for name in [*FIXED, *WIDTHS]:
            spec = reg.get_triton_gate_spec(name)
            wires = wires_for(spec)
            width = WIDTHS.get(name, 0)
            shapes = [(width,), (5, width), (1, width), (width, 1)] if width else [None, None]
            if width == 1:
                shapes = [(), (5, 1), (1,), (7,)]
            reg._state_plan.cache_clear()
            for i, shape in enumerate(shapes):
                batch, inverse = 4 + i, bool(i % 2)
                alias = spec.aliases[0] if i and spec.aliases else name
                with self.subTest(gate=alias, params=shape, inverse=inverse):
                    x = torch.randn((batch,) + (2,) * 5, device="cuda", dtype=torch.complex64)
                    x = x.transpose(1, 3).requires_grad_()
                    g = torch.randn_like(x)
                    variables = (x,)
                    params = None
                    if width:
                        raw = torch.randn((*shape, 2), device="cuda", dtype=torch.float64,
                                          requires_grad=True)
                        params = raw[..., 0]
                        variables += (raw,)
                    ref = spec.apply_state(x, wires, params, inverse)
                    expected = torch.autograd.grad(ref, variables, g, retain_graph=True)
                    # Prepared calls should never rederive the kernel bit tuple.
                    with patch.object(tier2, "_bits", side_effect=AssertionError):
                        y = reg.try_apply_registered_triton_gate(x, False, alias, list(wires),
                                                                params, inverse)
                    self.assertIsNotNone(y)
                    actual = torch.autograd.grad(y, variables, g)
                    for value, oracle in zip((y, *actual), (ref, *expected)):
                        torch.testing.assert_close(value, oracle, atol=1e-5, rtol=1e-5)
                    info = reg._state_plan.cache_info()
                    self.assertEqual((info.misses, info.hits), (1, i))

    @GPU
    def test_hot_plan_rechecks_live_parameters(self):
        call = reg.try_apply_registered_triton_gate
        state = torch.ones(6, 2, 2, 2, 2, 2, device="cuda", dtype=torch.complex64)
        for name, width in WIDTHS.items():
            wires = wires_for(reg.get_triton_gate_spec(name))
            with self.subTest(name=name):
                params = torch.ones(6, width, device="cuda")
                self.assertIsNotNone(call(state, False, name, wires, params, False))
                for bad in (None, params.to(torch.complex64), params[:5], params.unsqueeze(0),
                            torch.ones(6, width + 1)):
                    self.assertIsNone(call(state, False, name, wires, bad, False))
                self.assertIsNone(call(state[:5], False, name, wires, params, False))
                self.assertIsNotNone(call(state[:5], False, name, wires, params[:5], True))


if __name__ == "__main__":
    unittest.main()
