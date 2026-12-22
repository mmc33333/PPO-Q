"""Regression tests for Triton angle gradients. Run with python test_angle_reduction.py."""
import math
import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent / "third_party" / "torchquantum"))
from torchquantum.functional import triton_tier2_gates as tier2
from torchquantum.functional import triton_tier3_fusion as tier3
from torchquantum.functional import triton_kernels as kernels
from torchquantum.functional.triton_kernels import is_triton_available
from torchquantum.functional.triton_reduction import MAX_ATOMIC_BLOCKS, gradient_buffer


class ReductionPolicyTests(unittest.TestCase):
    def test_threshold_is_per_parameter(self):
        limit = MAX_ATOMIC_BLOCKS
        for batch, blocks, batched, split in (
            (0, limit + 1, False, False), (limit, 1, False, False),
            (limit + 1, 1, False, True), (limit + 1, 1, True, False),
            (2, limit + 1, True, True),
        ):
            param = torch.empty(batch if batched else 1)
            buf, partials = gradient_buffer(param, (blocks, batch), batched)
            self.assertEqual(partials, split)
            self.assertEqual(buf.numel(), batch * blocks if split else param.numel())
            if not split:
                self.assertEqual(buf.count_nonzero().item(), 0)


@unittest.skipUnless(is_triton_available(), "CUDA/PPU Triton runtime required")
class AngleReductionTests(unittest.TestCase):
    def test_many_reuses_of_one_slot(self):
        b, repeats = 16384, 64
        x = torch.zeros(b, 2, dtype=torch.complex64, device="cuda")
        x[:, 0] = 1
        p = torch.zeros(1, device=x.device, requires_grad=True)
        rows = ((tier3.OP_RY, 0, 0, 0, 0),) * repeats
        y = tier3.triton_apply_small_tape(x, rows, rows, p, p.new_empty((0, b)))
        # y[1] = sin(repeats * p / 2).
        dp, = torch.autograd.grad(0.9 * y[:, 1].real.mean() / repeats, p)
        self.assertAlmostEqual(dp.item(), 0.45, delta=1e-5)

    def test_small_tape_shared_slot_used_twice(self):
        # The tail program is masked. Slots 0 and 2 must remain zero.
        b = 32769
        x = torch.zeros(b, 2, dtype=torch.complex64, device="cuda")
        x[:, 0] = 1
        p = torch.tensor([0., 0.7, 0.], device=x.device, requires_grad=True)
        rows = ((tier3.OP_RY, 0, 0, 1, 0),) * 2
        y = tier3.triton_apply_small_tape(x, rows, rows, p, p.new_empty((0, b)))
        dp, = torch.autograd.grad(y[:, 0].real.mean(), p)
        torch.testing.assert_close(dp, -p.sin(), atol=1e-5, rtol=0)

    def test_matrix_gradients(self):
        # Shared and batched complex matrices use a different reduction per
        # component. Assume no unitarity in this independent VJP reference.
        for width, n, b, batched in ((1, 3, 8192, False), (2, 4, 8192, False),
                                      (1, 20, 2, True), (2, 19, 2, True)):
            d = 1 << width
            cols = 1 << (n - width)
            v = torch.arange(1, d+1, device="cuda", dtype=torch.float32)
            u = torch.complex(v, v.flip(0)) / d
            g = torch.complex(v.flip(0), -v) / d
            coeff = torch.linspace(0.3, 0.8, b, device=v.device).view(b, 1, 1)
            x = u.view(1, d, 1).expand(b, d, cols).contiguous().view((b,) + (2,)*n)
            grad = (coeff * g.view(1, d, 1) / (cols * (1 if batched else b)))
            mat = torch.eye(d, device=v.device, dtype=x.dtype).repeat(b if batched else 1, 1, 1)
            dx, dm = kernels.triton_unitary_bwd_direct(
                x, mat, grad.expand(b, d, cols).reshape_as(x), range(width), need_state_grad=False)
            ref = grad.cdouble() * u.cdouble().conj().view(1, 1, d) * cols
            if not batched:
                ref = ref.sum(0, keepdim=True)
            self.assertIsNone(dx)
            torch.testing.assert_close(dm, ref.to(dm), atol=1e-5, rtol=0)

    def test_shared_angle_many_rows(self):
        # One block per row. Repeated FP32 atomic adds of equal contributions
        # lose precision even though the state has only two wires.
        batch = 16384
        x = torch.zeros(batch, 2, 2, dtype=torch.complex64, device="cuda")
        x[:, 1, 1] = 1
        g = x / batch
        p = torch.tensor(2.2, device="cuda", requires_grad=True)
        for name in ("rx", "ry", "rz", "rzz", "crz", "cu1", "phaseshift"):
            with self.subTest(name=name):
                if name in ("rx", "ry"):
                    y = tier2.triton_apply_rot_1q(x, p, 0, name)
                else:
                    wires = [0] if name in ("rz", "phaseshift") else [0, 1]
                    y = tier2.triton_apply_param_diag(x, p, wires, name)
                # Re <11|U|11> is cos(k theta), including the controlled gates.
                k = 1.0 if name in ("cu1", "phaseshift") else 0.5
                dp, = torch.autograd.grad(y, p, g)
                self.assertAlmostEqual(dp.item(), -k * math.sin(k * p.item()), delta=1e-5)

    def test_many_blocks_per_row(self):
        # RY on the highest wire of |0> |+> ... |+>. Each angle owns an
        # independent reduction over 8192 blocks, including at batch size 1.
        n = 22
        for batch in (1, 2):
            with self.subTest(batch=batch):
                x = torch.zeros((batch,) + (2,) * n, dtype=torch.complex64, device="cuda")
                x[:, 0].fill_(2 ** (-(n - 1) / 2))
                p = torch.tensor([[2.2], [-2.4]], device="cuda")[:batch]
                dx, dp = tier2.triton_angle_bwd_direct(
                    x, p, x, [0], "ry", inverse=True, need_state_grad=False)
                self.assertIsNone(dx)
                torch.testing.assert_close(dp, -0.5 * (p / 2).sin(), atol=1e-5, rtol=0)

    def test_fused_mixed_layouts_and_partial_gradients(self):
        # Independent complex128 CPU matrix oracle. Either parameter may be
        # shared even when the other one has one value per sample.
        for batch, shared_y, shared_z, inverse in (
            (3, False, False, True), (16384, True, True, False),
            (16384, True, False, True), (16384, False, True, False),
        ):
            with self.subTest(batch=batch, shared_y=shared_y, shared_z=shared_z, inverse=inverse):
                x = torch.tensor([[0.6j, 0.8]], dtype=torch.complex128).repeat(batch, 1).requires_grad_()
                g = torch.tensor([[1., 0.3j]], dtype=x.dtype).repeat(batch, 1) / batch
                ry = torch.linspace(2.2, 1.1, 1 if shared_y else batch, dtype=torch.float64).requires_grad_()
                rz = torch.linspace(1.4, 0.2, 1 if shared_z else batch, dtype=torch.float64)[:, None].requires_grad_()
                c, s = (ry / 2).cos(), (ry / 2).sin()
                e = torch.exp(-0.5j * rz.flatten())
                u = torch.stack((e * c, -e * s, e.conj() * s, e.conj() * c), -1).reshape(-1, 2, 2)
                y = ((u.mH if inverse else u) @ x.unsqueeze(-1)).squeeze(-1)
                expected = torch.autograd.grad(y, (x, ry, rz), g)

                args = tuple(t.detach().to("cuda", dtype).requires_grad_() for t, dtype in
                             zip((x, ry, rz), (torch.complex64, torch.float32, torch.float32)))
                grad = g.to(args[0])
                out = tier2.triton_apply_ry_rz_pair(*args, 0, inverse)
                actual = torch.autograd.grad(out, args, grad)
                for mask in ((True, True, True), (False, True, False), (False, False, True)):
                    direct = tier2.triton_ry_rz_pair_bwd_direct(*args, grad, 0, inverse, *mask)
                    for need, got, full, ref in zip(mask, direct, actual, expected):
                        # Undo the batch mean for per-sample gradients before checking tolerance.
                        scale = batch if ref.numel() > 1 else 1
                        target = ref.to(full) * scale
                        if need:
                            torch.testing.assert_close(got * scale, target, atol=1e-5, rtol=0)
                        else:
                            self.assertIsNone(got)
                        if all(mask):
                            torch.testing.assert_close(full * scale, target, atol=1e-5, rtol=0)


if __name__ == "__main__":
    unittest.main()
