"""Regression tests for the matrix path, independent of CUDA and Triton."""
import math
import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent / "third_party" / "torchquantum"))
import torchquantum as tq
from torchquantum import functional as tqf


@patch.dict(os.environ, TQ_COMPLEX_BACKEND="native")
class TestGateMatrixFallback(unittest.TestCase):
    def test_ch_and_u2_entries(self):
        dev = tq.QuantumDevice(2, bsz=4, triton_level=0)
        basis = torch.eye(4, dtype=torch.complex64)
        dev.states = basis.reshape(4, 2, 2)
        dev.ch([0, 1])
        h = torch.tensor([[1., 1.], [1., -1.]]) / math.sqrt(2)
        expected = torch.block_diag(torch.eye(2), h).to(basis)
        torch.testing.assert_close(dev.states.flatten(1), expected)
        dev.chadamard([0, 1], inverse=True)
        dev.u2(1, params=torch.tensor([[0., math.pi]]))
        torch.testing.assert_close(dev.states.flatten(1), torch.kron(torch.eye(2), h).to(basis))

    def test_shared_angle_vectors(self):
        for name in ("u2", "cu2", "u3", "cu3", "rot", "crot"):
            with self.subTest(name=name):
                dev = tq.QuantumDevice(2, bsz=3, triton_level=0)
                x = torch.randn(3, 2, 2, dtype=torch.complex64)
                dev.states = x
                wires = [0, 1] if name.startswith("c") else [1]
                p = torch.randn(2 if name.endswith("2") else 3)
                getattr(dev, name)(wires, params=p.tolist())
                getattr(dev, name)(wires, params=p[None, :], inverse=True)
                torch.testing.assert_close(dev.states, x)

    def test_controlled_block_and_batch_gradients(self):
        torch.manual_seed(117)
        for width, build in [(2, tqf.cu2_matrix), (3, tqf.cu3_matrix)]:
            for rows in (1, 3):
                with self.subTest(width=width, rows=rows):
                    p = torch.randn(rows, width, requires_grad=True)
                    phi, lam = p[:, -2:].unbind(-1)
                    theta = p[:, 0] if width == 3 else torch.full_like(phi, math.pi / 2)
                    c, s = (theta / 2).cos(), (theta / 2).sin()
                    entries = (c, -s * (1j * lam).exp(), s * (1j * phi).exp(),
                               c * (1j * (phi + lam)).exp())
                    u = torch.stack(entries, -1).reshape(rows, 2, 2)
                    ref = torch.stack([torch.block_diag(torch.eye(2), v) for v in u])
                    matrix = build(p)
                    torch.testing.assert_close(matrix, ref.squeeze(0))
                    torch.testing.assert_close(matrix.mH @ matrix, torch.eye(4).to(matrix).expand_as(matrix))
                    dev = tq.QuantumDevice(2, bsz=3, triton_level=0)
                    x = torch.randn(3, 4, dtype=torch.complex64, requires_grad=True)
                    dev.states = x.view(3, 2, 2)
                    getattr(dev, f"cu{width}")([0, 1], params=p, inverse=True)
                    y = dev.states.flatten(1)
                    expected = (ref.mH @ x.unsqueeze(-1)).squeeze(-1)
                    g = torch.randn_like(y)
                    torch.testing.assert_close(y, expected)
                    torch.testing.assert_close(torch.autograd.grad(y, (x, p), g),
                                               torch.autograd.grad(expected, (x, p), g))


if __name__ == "__main__":
    unittest.main()
