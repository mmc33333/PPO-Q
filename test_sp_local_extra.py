"""Routing at QFT, exact projected blocks, and the large fusion boundary."""
from importlib import import_module
from unittest.mock import patch

import torch
import torchquantum as tq

from test_state_parallel import data, native
from test_sp_local import _run, gw


def _qft(c):
    b, n = 2, 6
    # The target order is deliberately different from physical axis order.
    for level, mode, method, fusion, remote in (
        (0, "none", "bmm", False, False),
        (1, "checkpoint", "bmm", False, False),
        (2, "adjoint", "bmm", False, False),
        (2, "checkpoint", "bmm", False, False),
        (2, "none", "einsum", False, False),
        (2, "none", "bmm", True, False),
        (2, "adjoint", "bmm", False, True),
    ):
        axes = [4, 0 if remote else 1, 3]
        for inverse in (False, True):
            x = data(b, n).requires_grad_()
            target = data(b, n)
            mat = tq.functional.mat_dict["qft"](len(axes))
            ref = native(x, mat.mH if inverse else mat, axes)
            dx, = torch.autograd.grad((ref * target.conj()).real.sum(), x)
            q = tq.QuantumDevice(n, bsz=b, device=c.device, distributed=True,
                                 triton_level=level, memory_mode=mode, fusion=fusion)
            local = c.slice(x.detach()).to(c.device).clone().requires_grad_()
            q.set_states(local)
            hits = []
            apply = gw.try_apply_registered_triton_gate
            builders = import_module("torchquantum.functional.qft")._qft_mat_dict

            def record(*args):
                result = apply(*args)
                if result is not None:
                    hits.append(args[2])
                return result

            def no_dense(*args):
                raise AssertionError("QFT must never build a dense matrix in SP")

            with patch.object(gw, "try_apply_registered_triton_gate", record), \
                    patch.dict(builders, qft=no_dense):
                q.qft(axes, n_wires=len(axes), inverse=inverse, comp_method=method)
                state = q.get_states_1d()
                grad, = torch.autograd.grad((state * c.slice(target).to(c.device).conj()).real.sum(), local)
            can_use = (level == 2 and method == "bmm" and c.device.type == "cuda"
                       and gw.is_triton_available())
            assert ("qft" in hits) == (can_use and not remote and not fusion), hits
            assert can_use or not hits, hits
            c.check("local_qft_state", state, c.slice(ref))
            c.check("local_qft_dx", grad, c.slice(dx))


def _large_barrier(c):
    # On large shards an unrelated wire can still fuse across a control
    # block. A target wire must be drained even on the inactive rank.
    for target in (1, 2):
        q = tq.QuantumDevice(10, device=c.device, distributed=True, triton_level=2,
                             fusion=True, max_fusion_gates=2, memory_mode="none")
        p = torch.tensor([.23, -.81, .66], device=c.device, requires_grad=True)
        with patch.object(gw.tier2, "triton_apply_ry_rz_pair",
                          wraps=gw.tier2.triton_apply_ry_rz_pair) as pair:
            q.ry(1, p[0])
            q.cry([0, target], p[1])
            q.rz(1, p[2])
            state = q.get_states_1d()
        expected = target != 1 and c.device.type == "cuda" and gw.is_triton_available()
        assert pair.call_count == int(expected), (target, pair.call_count)
        grad, = torch.autograd.grad(state.real.sum(), p)
        c.check("local_fusion_inactive", grad[1], torch.tensor(0.))


def _parameter_edges(c):
    # Negating a rank-adjusted angle must not wrap an unsigned value.
    x = data(2, 3)
    q = tq.QuantumDevice(3, bsz=2, distributed=True, device=c.device, triton_level=0)
    q.set_states(c.slice(x).contiguous().to(c.device))
    q.rzz([0, 1], torch.tensor([1, 2], dtype=torch.uint8))
    ref = native(x, tq.functional.mat_dict["rzz"](torch.tensor([[1.], [2.]])), [0, 1])
    c.check("local_unsigned", q.get_states_1d(), c.slice(ref))

    for inverse in (False, True):
        a = torch.tensor([[.31 + .14j], [-.2 - .1j]], requires_grad=True)
        theta = a.detach().to(c.device).requires_grad_()
        q.set_states(c.slice(x).contiguous().to(c.device))
        ref = x
        for name, axes in (("rz", [0]), ("rzz", [1, 0]), ("crz", [2, 0])):
            mat = tq.functional.mat_dict[name](a)
            ref = native(ref, mat.mH if inverse else mat, axes)
            getattr(q, name)(axes, theta, inverse=inverse)
        state = q.get_states_1d()
        c.check("local_complex", state, c.slice(ref))
        c.check("local_complex_grad", torch.autograd.grad(state.real.sum(), theta)[0],
                torch.autograd.grad(ref.real.sum(), a)[0])

    rho = x.flatten(1).unsqueeze(-1) * x.flatten(1).conj().unsqueeze(-2)
    q = tq.NoiseDevice(3, bsz=2, device=c.device, distributed=True, triton_level=2)
    q.densities = c.slice(rho).contiguous().reshape_as(q.densities).to(c.device)
    mat = tq.functional.mat_dict["qft"](2)
    psi = native(x, mat, [2, 0]).flatten(1)
    expected = psi.unsqueeze(-1) * psi.conj().unsqueeze(-2)
    with patch.object(gw, "apply_unitary_einsum", wraps=gw.apply_unitary_einsum) as contract:
        q.qft([2, 0], n_wires=2, comp_method="einsum")
        c.check("local_density_einsum", q.densities.reshape(2, -1), c.slice(expected))
        assert contract.called


def check_boundaries(c):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(772)
        _run(c, "blocks", [
            ("chadamard", [0, 2], 0), ("csx", [0, 4], 0), ("cu2", [0, 5], 2),
            ("crot", [0, 6], 3), ("cu", [0, 5], 4), ("rccx", [0, 4, 1], 0),
            ("rc3x", [0, 4, 2, 6], 0), ("c3sx", [1, 0, 4, 2], 0),
        ], (["rz", "rot"], ["hadamard", "sx", "u2", "rot"]))
        _qft(c)
        _large_barrier(c)
        _parameter_edges(c)
    c.print("local QFT, projected blocks and fusion boundaries passed")
