"""End-to-end state sharding checks, against a dense CPU oracle.

python test_state_parallel.py --workers 2
python -m torch.distributed.run --standalone --nproc_per_node=2 test_state_parallel.py
"""
import argparse
from collections import Counter
from datetime import timedelta
import json
import math
import os
from pathlib import Path
import sys
import tempfile

import torch
import torch.distributed as dist

sys.path.insert(0, str(Path(__file__).resolve().parent / "third_party" / "torchquantum"))


def native(state, mat, wires):
    shape = [len(state)] + [2] * (state.ndim - 1)
    axes = [i + 1 for i in wires]
    rest = [i for i in range(1, len(shape)) if i not in axes]
    perm = [0, *axes, *rest]
    flat = state.permute(perm).reshape(len(state), 1 << len(wires), -1)
    return (mat @ flat).reshape(shape).permute([perm.index(i) for i in range(len(perm))])


def data(b, n):
    x = torch.randn(b, 1 << n, dtype=torch.complex64)
    return (x / x.norm(dim=1, keepdim=True)).reshape([b] + [2] * n)


def shape(name):
    import torchquantum as tq
    f = tq.functional
    if name in ("multicnot", "multixcnot", "qft"):
        return 4, 0
    if name == "multirz":
        return 4, 1
    if name.startswith("qubitunitary"):
        return 2, -1
    if isinstance(f.mat_dict[name], torch.Tensor):
        return int(math.log2(f.mat_dict[name].shape[0])), 0
    return tq.op_name_dict[name].num_wires, tq.op_name_dict[name].num_params


def params(name, b, count):
    if count == 0:
        return None
    if count > 0:
        return (torch.randn(b, count) * 0.4).requires_grad_()
    raw = torch.randn(b, 4, 4, dtype=torch.complex64)
    if name == "qubitunitarystrict":
        return (raw + 2 * torch.eye(4)).requires_grad_()
    return torch.linalg.qr(raw)[0].requires_grad_()


class Checks:
    def __init__(self, device, args):
        self.device = device
        self.args = args
        self.rank = dist.get_rank()
        self.world = dist.get_world_size()
        self.k = self.world.bit_length() - 1
        self.precision = {}
        self.worst = Counter()
        self.counts = Counter()
        self.cases = []
        self.policy_cases = []
        self.local_cases = []

    def check(self, label, x, ref, tol=1e-5):
        x = x.detach().cpu()
        ref = ref.detach().cpu()
        if x.shape != ref.shape:
            raise AssertionError((label, x.shape, ref.shape))
        err = (x - ref).abs().max().item()
        if not math.isfinite(err) or err > tol:
            raise AssertionError((self.rank, label, err, tol))
        self.worst[label] = max(self.worst[label], err)
        self.counts[label] += 1

    def print(self, *args):
        if self.rank == 0:
            print(*args, flush=True)

    def slice(self, x):
        return x.reshape(len(x), self.world, -1)[:, self.rank]

    def gates(self):
        import torchquantum as tq
        from torchquantum.functional.gate_wrapper import _build_gate_matrix
        registry = tq.functional.func_name_dict
        n = 6
        b = 3
        for alias, func in sorted(registry.items()):
            if alias == "reset":
                self.reset()
                self.cases.append(alias)
                continue
            if self.args.verbose:
                self.print("testing", alias)
            name = func.__name__
            width, count = shape(name)
            trials = [(False, b), (True, 1)]
            for inv, groups in trials:
                wires = [0, 5, 1, 4, 2, 3][:width]
                if inv:
                    wires.reverse()
                x = data(b, n).requires_grad_()
                target = data(b, n)
                p = params(name, groups, count)
                if inv and count > 1:
                    p = p.flatten().detach().requires_grad_()
                ref_mat = _build_gate_matrix(name, tq.functional.mat_dict[name], p, width, inv)
                eye = torch.eye(1 << width)
                self.check("unitarity", ref_mat @ ref_mat.mH, eye.expand_as(ref_mat))
                ref = native(x, ref_mat, wires)
                inps = (x,) if p is None else (x, p)
                grads = torch.autograd.grad((ref * target.conj()).real.sum(), inps)
                for mode in ("none", "checkpoint", "adjoint"):
                    q = tq.QuantumDevice(n, bsz=b, device=self.device, distributed=True,
                                         memory_mode=mode)
                    local = self.slice(x.detach()).to(self.device).clone().requires_grad_()
                    q.set_states(local)
                    param = None if p is None else p.detach().to(self.device).clone().requires_grad_()
                    func(q, wires=wires, params=param, n_wires=width, inverse=inv)
                    state = q.get_states_1d()
                    self.check("amplitudes", state, self.slice(ref))
                    inputs = (local,) if param is None else (local, param)
                    grad = torch.autograd.grad((state * self.slice(target).to(self.device).conj()).real.sum(), inputs)
                    self.check("local_state_grad", grad[0], self.slice(grads[0]))
                    if p is not None:
                        self.check("gate_grad", grad[1], grads[1])
            self.cases.append(alias)
            if self.args.verbose:
                self.print("passed", alias)
        assert set(self.cases) == set(registry)
        self.print("gate names", len(self.cases), "unique", len(set(registry.values())))

    def reset(self):
        import torchquantum as tq
        q = tq.QuantumDevice(5, bsz=3, device=self.device, distributed=True)
        x = data(3, 5)
        x[1].zero_()
        x[1, 1, 1, 1, 1, 1] = 1.
        x.requires_grad_()
        ref = x.clone()
        ref[:, 1] = 0.
        ref[..., 1] = 0.
        ref[1, 0, 0, 0, 0, 0] = 1.
        ref = ref.flatten(1)
        ref = ref / ref.norm(dim=1, keepdim=True)
        target = data(3, 5).flatten(1)
        expected, = torch.autograd.grad((ref * target).real.sum(), x)
        full = x.detach().to(self.device).requires_grad_()
        q.set_states(full)
        q.reset([0, 4])
        actual = q.get_states_1d()
        self.check("reset", actual, self.slice(ref))
        grad, = torch.autograd.grad((actual * self.slice(target).to(self.device)).real.sum(), full)
        self.check("reset_grad", grad[[0, 2]], expected[[0, 2]])
        self.check("reset_empty_grad", grad[1], torch.zeros_like(grad[1]))
        q.reset_states(3)
        q.hadamard(0)
        q.cnot([0, 4])
        self.check("bell", tq.expval_joint_analytical(q, "XIIIX"), torch.ones(3))
        self.check("bell_y", tq.expval_joint_analytical(q, "YIIIY"), -torch.ones(3))
        for hist in tq.measure(q, n_shots=128):
            assert sum(hist.values()) == 128
            assert set(k for k, v in hist.items() if v) == {"00000", "10001"}

    def circuits(self):
        import torchquantum as tq
        for n in [6, 12]:
            b = 3
            x = data(b, n)
            p = torch.randn(b, 4) * .3
            shared = torch.tensor([.21])
            target = torch.randn(b, n)
            def run(sp, mode, level, fusion):
                dev = self.device if sp else torch.device("cpu")
                z = tq.MeasureAll(tq.PauliZ)
                q = tq.QuantumDevice(n, bsz=b, device=dev, distributed=sp,
                                     triton_level=level, fusion=fusion, memory_mode=mode)
                inp, a, s = [v.detach().clone().to(dev).requires_grad_() for v in [x, p, shared]]
                q.set_states(inp)
                assert q.state.numel() == 1 << (n - (self.k if sp else 0))
                for _ in range(2):
                    q.rz(0, a[:, 0])
                    q.ry(0, s)
                    q.hadamard(1)
                    q.cnot([0, n - 1])
                    q.ry(n - 1, a[:, 1])
                    q.rz(n - 1, s)
                    q.cz([1, 0])
                    q.rx(2, a[:, 2])
                    q.toffoli([2, 1, n - 1])
                    q.u3(3, a[:, 1:])
                    q.ry(1, a[:, 3], inverse=True)
                y = z(q)
                loss = (y * target.to(dev)).sum()
                gradients = torch.autograd.grad(loss, (inp, a, s))
                return y, *gradients
            oracle = run(False, "none", 0, False)
            for mode in ["none", "checkpoint", "adjoint"]:
                for level, fusion in [(0, False), (1, False), (2, False), (2, True)]:
                    if self.args.verbose:
                        self.print("circuit", n, mode, level, fusion)
                    got = run(True, mode, level, fusion)
                    for name, a, b0 in zip(("all_z", "input_grad", "batch_grad", "shared_grad"), got, oracle):
                        self.check(name, a, b0, 2e-5)
        self.print("mixed circuits passed")

    def extras(self):
        import torchquantum as tq
        # Exercise the streamed block row, including a matrix spanning all ranks.
        n = self.k + 1
        for method in ["bmm", "einsum"]:
            wires = list(reversed(range(n)))
            q = tq.QuantumDevice(n, bsz=2, device=self.device, distributed=True)
            x = data(2, n).requires_grad_()
            u = torch.linalg.qr(torch.randn(2, 1 << n, 1 << n, dtype=x.dtype))[0].requires_grad_()
            y = native(x, u, wires)
            vals = data(2, n)
            dx, du = torch.autograd.grad((y * vals).real.sum(), (x, u))
            inp = self.slice(x.detach()).clone().to(self.device).requires_grad_()
            p = u.detach().to(self.device).requires_grad_()
            q.set_states(inp)
            q.qubitunitaryfast(wires, params=p, comp_method=method)
            result = q.get_states_1d()
            self.check("streamed", result, self.slice(y))
            a, b = torch.autograd.grad((result * self.slice(vals).to(self.device)).real.sum(), (inp, p))
            self.check("streamed_input", a, self.slice(dx))
            self.check("streamed_matrix", b, du)
        for distributed in [False, True]:
            q = tq.QuantumDevice(5, bsz=2, device=self.device, distributed=distributed)
            q.h(0)
            q.matrix_exp([0], torch.tensor([[0., -.3], [.3, 0.]]))
            q.controlled_unitary([0], [1, 4], tq.functional.mat_dict["paulix"])
            if not distributed:
                ref = q.get_states_1d().cpu()
            else:
                self.check("helpers", q.get_states_1d(), self.slice(ref))
        self.print("helpers and matrix fallback passed")

    def density(self):
        import torchquantum as tq
        for mode in ("none", "checkpoint", "adjoint"):
            n = 4
            b = 2
            ang = torch.tensor([.13, .55])
            def evaluate(sp):
                dev = self.device if sp else torch.device("cpu")
                p = ang.clone().to(dev).requires_grad_()
                q = tq.NoiseDevice(n, bsz=b, device=dev, distributed=sp, memory_mode=mode)
                q.h(0)
                q.ry(0, p)
                q.rz(0, p)
                q.cnot([0, 3])
                q.cz([1, 0])
                q.rx(1, p)
                rho = q.densities.reshape(b, -1)
                if sp:
                    z = tq.MeasureAll(tq.PauliZ)(q)
                else:
                    probs = rho.view(b, 16, 16).diagonal(dim1=-2, dim2=-1).real
                    bits = torch.arange(16)[:, None] >> torch.arange(3, -1, -1)
                    z = probs @ (1 - 2 * (bits & 1)).float()
                return rho, z, torch.autograd.grad(z.sum(), p)[0]
            ref, expected, g = evaluate(False)
            got, z, grad = evaluate(True)
            self.check("density", got, self.slice(ref))
            self.check("density_z", z, expected)
            self.check("density_grad", grad, g)
        self.print("density passed")

    def controlled(self):
        import torchquantum as tq
        n, b = 6, 2
        for controls, sets in (([0], [[2, 5], [4, 1]]), ([5, 1], [[0, 3]]),
                               ([0, 4], [[3]]), ([1], [[0]])):
            x = data(b, n).requires_grad_()
            vals = data(b, n)
            w = 1 << len(sets[0])
            u = torch.linalg.qr(torch.randn(b, w, w, dtype=x.dtype))[0].requires_grad_()
            ref = x
            # Independent CPU reference with an expanded block diagonal matrix.
            eye = torch.eye(((1 << len(controls)) - 1) * w)
            block = torch.stack([torch.block_diag(eye, v) for v in u])
            for targets in sets:
                ref = native(ref, block, controls + targets)
            dx, du = torch.autograd.grad((ref * vals).real.sum(), (x, u))
            q = tq.QuantumDevice(n, bsz=b, device=self.device, distributed=True, memory_mode="adjoint")
            local = self.slice(x.detach()).clone().to(self.device).requires_grad_()
            mat = u.detach().to(self.device).requires_grad_()
            q.set_states(local)
            q.controlled_unitary(controls, sets, mat)
            result = q.get_states_1d()
            self.check("controlled", result, self.slice(ref))
            a, g = torch.autograd.grad((result * self.slice(vals).to(self.device)).real.sum(), (local, mat))
            self.check("controlled_dx", a, self.slice(dx))
            self.check("controlled_du", g, du)
        q = tq.QuantumDevice(n, bsz=b, device=self.device, distributed=True)
        q.cnot([0, n-1])
        q.toffoli([0, 1, n-2])
        q.cry([0, n-1], torch.tensor([.2, .45], device=self.device))
        q.crot([0, n-1], [.1, .2, .3])
        q.cswap([0, n-1, n-2])
        q.rc3x([0, 1, 2, n-2])
        q.c3sx([0, 1, 2, n-1])
        q.get_states_1d()
        assert q._sp.link.transfers == 0
        self.print("controlled matrices and high controls passed")

    def density_gates(self):
        import torchquantum as tq
        from torchquantum.functional.gate_wrapper import _build_gate_matrix
        n, b = 5, 2
        for func in dict.fromkeys(tq.functional.func_name_dict.values()):
            name = func.__name__
            if name == "_reset":
                continue
            width, count = shape(name)
            wires = [0, 4, 1, 3, 2][:width]
            x = data(b, n)
            p = params(name, b, count)
            mat = _build_gate_matrix(name, tq.functional.mat_dict[name], p, width, True)
            phi = native(x, mat, wires).flatten(1)
            ref = phi.unsqueeze(-1) * phi.conj().unsqueeze(-2)
            q = tq.NoiseDevice(n, bsz=b, device=self.device, distributed=True, memory_mode="checkpoint")
            x = x.flatten(1)
            rho = x.unsqueeze(-1) * x.conj().unsqueeze(-2)
            q.densities = self.slice(rho).contiguous().reshape_as(q.densities).to(self.device)
            param = None if p is None else p.detach().to(self.device).requires_grad_()
            func(q, wires=wires, params=param, n_wires=width, inverse=True)
            result = q.densities.reshape(b, -1)
            self.check("density_gate", result, self.slice(ref))
            if p is not None:
                v = torch.randn_like(ref)
                expected, = torch.autograd.grad((ref * v).real.sum(), p)
                actual, = torch.autograd.grad((result * self.slice(v).to(self.device)).real.sum(), param)
                self.check("density_gate_grad", actual, expected, 2e-5)
        for wire in (0, 1):
            # Trace out either end of an entangled pair, including k > n.
            q = tq.NoiseDevice(2, bsz=2, device=self.device, distributed=True)
            p = torch.tensor([.25, .8], device=self.device, requires_grad=True)
            q.ry(0, p)
            q.cnot([0, 1])
            q.reset(wire)
            z = tq.MeasureAll(tq.PauliZ)(q)
            ref = p.detach().cos().unsqueeze(-1).repeat(1, 2)
            ref[:, wire] = 1.
            self.check("density_reset", z, ref)
            self.check("density_reset_grad", torch.autograd.grad(z.sum(), p)[0], -p.sin())
            q.reset(1 - wire)
            self.check("density_zero", tq.MeasureAll(tq.PauliZ)(q), torch.ones_like(z))
            for hist in tq.measure(q, n_shots=16):
                assert hist["00"] == 16
        self.print("density gate registry and reset passed")

    def readouts(self):
        import torchquantum as tq
        from torchquantum.encoding.encodings import StateEncoder
        n = 6
        source = torch.randn(2, 19)
        def evaluate(sp):
            dev = self.device if sp else torch.device("cpu")
            x = source.to(dev).detach().requires_grad_()
            p = torch.tensor([.13, .21], device=dev, requires_grad=True)
            q = tq.QuantumDevice(n, bsz=2, device=dev, distributed=sp,
                                 triton_level=2, fusion=True, memory_mode="adjoint")
            StateEncoder()(q, x)
            q.ry(0, p)
            q.cnot([2, 3])
            z = tq.MeasureAll(tq.PauliZ)(q)
            joint = tq.expval_joint_analytical(q, "ZIZZII")
            q.rx(0, p)
            q.rzz([5, 2], p)
            joint_2 = tq.expval_joint_analytical(q, "XYIZXI")
            y = tq.MeasureAll(tq.PauliX)(q)
            loss = ((z * y).sum(1) + .2 * joint - .3 * joint_2).square().mean()
            return z, joint, joint_2, y, *torch.autograd.grad(loss, (p, x))
        got, ref = evaluate(True), evaluate(False)
        for key, actual, expected in zip(("multi_z", "multi_zz", "multi_xy", "multi_x",
                                           "multi_dp", "encoder_grad"), got, ref):
            self.check(key, actual, expected, 3e-5)
        q = tq.QuantumDevice(5, bsz=1, device=self.device, distributed=True, fusion=True)
        if self.rank == 0:
            q.states.view(-1)[:2].copy_(torch.tensor([0., 1.], device=self.device))
        for w in range(5):
            q.h(w)
        expected = torch.tensor([1., -1.] * 16) / math.sqrt(32)
        self.check("rank_local_edit", q.get_states_1d(), self.slice(expected[None]))
        self.print("encoding, repeated measurements and non-linear objective passed")

    def reuse(self):
        """Use several samples, shared weights and three entangling blocks."""
        import torchquantum as tq
        from model.models import PQCLayer
        for n, b in ((5, 1), (11, 4)):
            x = torch.randn(b, n)
            weights = torch.randn(b, n)

            def evaluate(sp, mode, fusion):
                dev = self.device if sp else torch.device("cpu")
                torch.manual_seed(193)
                layer = PQCLayer(n, 3, distributed=sp, triton_level=2 if sp else 0,
                                 memory_mode=mode, fusion=fusion).to(dev)
                a = x.to(dev).detach().requires_grad_()
                values = layer(a)
                loss = (values * weights.to(dev)).sum().sin()
                grads = torch.autograd.grad(loss, (a, *layer.parameters()))
                return values, torch.cat([g.flatten() for g in grads])

            expected, expected_grad = evaluate(False, "none", False)
            for mode, fusion in (("none", False), ("checkpoint", True),
                                 ("adjoint", True), ("adjoint", False)):
                actual, gradients = evaluate(True, mode, fusion)
                self.check("three_blocks", actual, expected, 2e-5)
                self.check("three_blocks_grad", gradients, expected_grad, 4e-5)
        self.print("three-block circuit gradients passed")

    def boundaries(self):
        import torchquantum as tq
        q = tq.QuantumDevice(5, device=self.device, distributed=True, fusion=True, memory_mode="adjoint")
        q.h(0)
        q.cnot([0, 4])
        q.reset_states(1)
        assert not q.has_pending
        self.check("queue_reset", tq.MeasureAll(tq.PauliZ)(q), torch.ones((1, 5)))
        with torch.inference_mode():
            q.h(0)
            q.cnot([0, 4])
            bell = tq.MeasureAll(tq.PauliZ)(q)
            self.check("inference_z", bell, torch.tensor([[0., 1., 1., 1., 0.]]))
            self.check("inference_joint", tq.expval_joint_analytical(q, "ZIIIZ"), torch.ones(1))
            measured = tq.expval_joint_sampling_grouping(q, ["ZIIIZ", "XIIIX"], 32)
            for key, value in measured.items():
                self.check("samples_" + key, value, torch.ones(1))
        q.reset_states(1)
        q.ry(0, torch.tensor([.31], device=self.device))
        q.set_triton_config(triton_level=1, fusion=False)
        q.cnot([0, 4])
        q.reset_triton_config()
        self.check("reset_config", tq.MeasureAll(tq.PauliZ)(q)[:, [0, 4]],
                   torch.tensor([[math.cos(.31)] * 2]))
        for invalid in ([0, 0], [0, 5]):
            try:
                q.cnot(invalid)
            except ValueError:
                pass
            else:
                raise AssertionError("Expected invalid logical wires to fail")
        self.print("inference, sampling, reset and config boundaries passed")

    def wide(self):
        """Exercise compact readout, a physical permutation and its inverse.

        Only three logical bits can be nonzero. The independent CPU reference
        therefore needs eight amplitudes even when each PPU holds 2**24.
        """
        if self.device.type != "cuda":
            return
        import torchquantum as tq
        def evaluate(sp):
            dev = self.device if sp else torch.device("cpu")
            n = self.k + 24 if sp else 3
            w = [0, self.k, n - 1] if sp else [0, 1, 2]
            q = tq.QuantumDevice(n, device=dev, distributed=sp, memory_mode="adjoint",
                                 triton_level=2, fusion=True)
            p = torch.tensor([.234, -.433, .918, -.51], device=dev, requires_grad=True)
            q.ry(w[1], p[1])
            q.ry(w[0], p[0])
            q.cnot([w[1], w[2]])
            q.rz(w[2], p[2])
            z = tq.MeasureAll(tq.PauliZ)(q)[:, w]
            q.rx(w[0], p[3])
            q.cz([w[0], w[1]])
            q.ry(w[1], p[2])
            again = tq.MeasureAll(tq.PauliZ)(q)[:, w]
            if sp:
                state = q.get_states_1d()
                ids = torch.tensor([0, 1, 1 << 23, (1 << 23) + 1], device=dev)
                selected = state[0].index_select(0, ids)
            else:
                selected = q.get_states_1d().flatten()
            loss = (z.sin() + again.square()).sum()
            dp, = torch.autograd.grad(loss, p)
            return z, again, selected, dp
        got, ref = evaluate(True), evaluate(False)
        for key, a, e in zip(("wide_first", "wide_second", "wide_layout", "wide_grad"), got, ref):
            if key == "wide_layout":
                if self.rank in (0, self.world // 2):
                    e = e.reshape(2, 4)[int(self.rank != 0)]
                else:
                    e = torch.zeros(4)
            self.check(key, a, e, 1e-5)
        # The einsum alphabet must have space for batch, input and output
        # labels even when a shard already contains 24 local axes.
        q = tq.QuantumDevice(self.k + 24, device=self.device, distributed=True)
        q.x(self.k)
        q.cnot([self.k, self.k + 23], comp_method="einsum")
        count = q.get_states_1d().view(-1)
        expected = torch.tensor(float(self.rank == 0), device=self.device)
        self.check("wide_einsum", count[(1 << 23) + 1], expected)
        self.check("wide_einsum_norm", count.norm(), expected)
        self.print("wide repeated measurement and restored layout passed")

    def operator_registry(self):
        """Use each public operator wrapper. Compare with its dense CPU gate."""
        import torchquantum as tq
        from torchquantum.functional.gate_wrapper import _build_gate_matrix
        n, b = 6, 2
        for alias, cls in sorted(tq.op_name_dict.items()):
            name = cls.func.__name__
            if self.args.verbose:
                self.print("operator", alias)
            q = tq.QuantumDevice(n, bsz=b, device=self.device, distributed=True,
                                 triton_level=2, fusion=True, memory_mode="adjoint")
            x = data(b, n)
            q.set_states(self.slice(x).contiguous().to(self.device))
            if alias == "reset":
                cls(n_wires=1)(q, wires=[0])
                x[:, 1].zero_()
                ref = x.flatten(1)
                ref = ref / ref.norm(dim=1, keepdim=True)
            else:
                width, count = shape(name)
                wires = [0, 5, 1, 4, 2, 3][:width]
                p = params(name, b, count)
                matrix = _build_gate_matrix(name, tq.functional.mat_dict[name], p, width, False)
                ref = native(x, matrix, wires)
                opts = {"init_params": torch.eye(4).tolist()} if alias == "qubitunitaryfast" else {}
                op = cls(n_wires=width, **opts)
                op(q, wires=wires, params=None if p is None else p.detach().to(self.device))
            self.check("operator_api", q.get_states_1d(), self.slice(ref))
        self.print("operator names", len(tq.op_name_dict), "unique", len(set(tq.op_name_dict.values())))

    def modules(self):
        import torchquantum as tq
        from torchquantum.functional.qubit_unitary import qubitunitarystrict_matrix
        # The strict polar-unitary derivative also exists at repeated positive
        # singular values. The SVD factors individually are not unique there.
        for matrix in (torch.eye(2, dtype=torch.cdouble), torch.randn(2, 2, dtype=torch.cdouble)):
            assert torch.autograd.gradcheck(qubitunitarystrict_matrix,
                                           (matrix.unsqueeze(0).requires_grad_(),))
        angles = torch.tensor([.21, .45])
        def run(sp):
            dev = self.device if sp else torch.device("cpu")
            q = tq.QuantumDevice(5, bsz=2, device=dev, distributed=sp, memory_mode="adjoint",
                                 record_op=True)
            p = angles.to(dev).detach().requires_grad_()
            h = torch.tensor([[0., -.5], [.5, 0.]], device=dev, dtype=torch.complex64)
            def circuit(v, a):
                tq.RY()(v, wires=0, params=a)
                tq.CNOT()(v, wires=[0, 4])
                tq.op_name_dict["qft"](n_wires=3)(v, wires=[0, 2, 3])
                v.matrix_exp([0], a.view(-1, 1, 1) * h, inverse=True)
            tq.checkpoint_block(circuit, q, p)
            assert not q.has_pending and len(q.op_history) == 4
            z = tq.MeasureAll(tq.PauliZ)(q)
            grad, = torch.autograd.grad(z.cos().sum(), p)
            return z, grad
        (z, grad), (ref, expected) = run(True), run(False)
        self.check("module_z", z, ref)
        self.check("module_grad", grad, expected)
        self.print("module gates, explicit checkpoint, matrix exponential and polar VJP passed")

    def ppo(self):
        import torchquantum as tq
        from model.distributed import Runtime
        from model.trainer import Batch, PPO, standardize
        from model.utils import get_config_path, setup_training

        rt = Runtime(self.device, self.rank, self.world)
        for preset, dim in (("CartPole", 4), ("LunarLander(C)", 8)):
            for mode in ("none", "checkpoint", "adjoint"):
                args = setup_training(get_config_path(preset))
                args.state_dim, args.action_dim = dim, 2
                if args.is_continuous:
                    args.n_wires = 12
                torch.manual_seed(17)
                primary = PPO(args, Runtime(self.device))
                args.state_parallel = True
                torch.manual_seed(17 + self.rank)
                shard = PPO(args, rt)
                torch.manual_seed(765)
                obs = torch.randn(32, dim).to(self.device)
                act = (torch.rand(32, 2) * .8 + .1 if args.is_continuous else torch.arange(32) % 2)
                act = act.to(self.device)
                with torch.no_grad():
                    distribution = primary._distribution(primary.actor(obs))
                    old = distribution.log_prob(act).reshape(len(obs), -1).sum(1, keepdim=True)
                    old += torch.linspace(-.25, .25, len(obs), device=self.device)[:, None]
                batch = Batch(obs, act, old, standardize(torch.randn(len(obs), 1).to(self.device)),
                              torch.randn(len(obs), 1).to(self.device))
                with tq.triton_config(memory_mode=mode, triton_level=2, fusion=True):
                    expected, result = primary.loss(batch), shard.loss(batch)
                    self.check("ppo_loss", result, expected)
                    expected.backward()
                    result.backward()
                    for x, y in zip(primary.model.parameters(), shard.model.parameters()):
                        self.check("ppo_gradient", y.grad, x.grad)
                    primary.update(batch)
                    shard.update(batch)
                    for x, y in zip(primary.model.parameters(), shard.model.parameters()):
                        self.check("ppo_first_step", y, x, 2e-5)
                    rt.check_parameters(shard.model)
        self.print("PPO discrete, continuous, gradients and Adam passed")

    def edge(self):
        import torchquantum as tq
        from torchquantum.distributed.communication import Link
        # All logical bits may be rank bits, including on a two-rank group.
        n = self.k
        q = tq.QuantumDevice(n, bsz=1, device=self.device, distributed=True)
        for i in range(n):
            q.h(i)
        z = tq.MeasureAll(tq.PauliZ)(q)
        self.check("no_local_wires", z, torch.zeros(1, n))
        self.check("local_size", q.get_states_1d(), torch.full((1, 1), 1 / math.sqrt(self.world)))
        # In-place modification must invalidate zero-state preparation.
        q = tq.QuantumDevice(5, bsz=1, device=self.device, distributed=True, fusion=True,
                             sp_product_init=True)
        if self.rank == 0:
            q.states.zero_()
            q.states.view(-1)[1] = 1.
        for i in range(5):
            q.h(i)
        expected = torch.tensor([1., -1.] * 16) / math.sqrt(32)
        self.check("inplace_init", q.get_states_1d(), self.slice(expected[None]))
        assert q._sp.link.product_gates == 0
        q.reset_states(1)
        for i in range(5):
            q.h(i)
        self.check("zero_prefix", q.get_states_1d(), self.slice(expected.abs()[None]))
        assert q._sp.link.product_gates == 5
        q.reset_states(2)
        q.reset_all_eq_states(2)
        self.check("equal", q.get_states_1d().abs(), self.slice(expected.abs()[None].repeat(2, 1)))
        q.reset_identity_states()
        self.check("identity", q.get_states_1d(), self.slice(torch.eye(32)))
        # An empty shard is very common before the first mixing operation.
        q.reset_states(2)
        q.rz(0, torch.tensor([.3, -.4], device=self.device))
        q.cz([0, 1])
        q.multirz(list(range(5)), torch.tensor([.2], device=self.device), n_wires=5)
        traffic = q._sp.link.transfers
        self.check("diagonal_z", tq.MeasureAll(tq.PauliZ)(q), torch.ones((2, 5)))
        assert q._sp.link.transfers == traffic
        # Exercise separate forward/backward contexts and repeated, tiny chunks.
        saved = Link.chunk_bytes
        try:
            Link.chunk_bytes = 32
            n = 6
            seed = data(2, n)
            angles = torch.randn(2, 2)
            def run(sp):
                dev = self.device if sp else torch.device("cpu")
                v = tq.QuantumDevice(n, bsz=2, device=dev, distributed=sp, triton_level=2)
                p = angles.clone().to(dev).requires_grad_()
                v.set_states(seed.to(dev))
                with tq.triton_config(memory_mode="adjoint", fusion=True):
                    v.rx(0, p[:, 0])
                    v.ry(1, p[:, 1])
                    v.ry(2, p[:, 1])
                    v.cnot([2, 0])
                with tq.triton_config(triton_level=1, memory_mode="checkpoint"):
                    assert v.get_triton_config().triton_level == 2
                    v.rz(3, p[:, 1])
                    v.h(5)
                    v.s(0)
                    v.cnot([5, 4])
                    readout = tq.MeasureAll(tq.PauliZ)(v)
                v.rx(1, p[:, 0])
                v.swap([1, 4])
                joint = tq.expval_joint_analytical(v, "YXXZII")
                grad = torch.autograd.grad(joint.sum() + readout.sum(), p)[0]
                return readout, joint, grad
            actual, ref = run(True), run(False)
            for key, x, y in zip(["chunk_z", "joint", "joint_grad"], actual, ref):
                self.check(key, x, y)
        finally:
            Link.chunk_bytes = saved
        self.print("edge cases passed")

    def product(self):
        import torchquantum as tq
        from bench_state_parallel import analytic_one_block
        from model.models import PQCLayer
        for n, b in ((4, 1), (6, 3), (12, 8)):
            with tq.triton_config(triton_level=2, fusion=True, sp_product_init=True):
                for mode in ["none", "checkpoint", "adjoint"]:
                    torch.manual_seed(806)
                    layer = PQCLayer(n, 1, distributed=True, memory_mode=mode).to(self.device)
                    inp = torch.randn(b, n).to(self.device).requires_grad_()
                    target = torch.randn(b, n).to(self.device)
                    ref, grad = analytic_one_block(layer, inp, target)
                    z = layer(inp)
                    (target * z).sum().backward()
                    observed = torch.cat([inp.grad.flatten(), *(p.grad.flatten() for p in layer.parameters())])
                    self.check("product_z", z, ref)
                    self.check("product_grad", observed, grad, 2e-5)
        self.print("product-state prefix passed")

    def policy(self):
        if self.world == 2:
            from test_sp_policy import check_policy
            check_policy(self)
        else:
            self.print("SKIP policy suite requires two ranks")

    def local_gates(self, batch=None):
        if self.world != 2:
            self.print("SKIP local gate routing suite requires two ranks")
            return
        from test_sp_local import check_local
        check_local(self, batch=batch)

    def local_boundaries(self):
        if self.world == 2:
            from test_sp_local_extra import check_boundaries
            check_boundaries(self)

    def precision_check(self):
        import torchquantum as tq
        q = tq.QuantumDevice(5, bsz=2, device=self.device, distributed=True, memory_mode="adjoint")
        p = torch.tensor([.15, -.46], device=self.device, requires_grad=True)
        q.ry(0, p)
        q.cnot([0, 4])
        z = tq.MeasureAll(tq.PauliZ)(q)
        state = q.states
        dp, = torch.autograd.grad(z.sum(), p)
        tensors = {"state": state, "angle": p, "measurement": z, "angle_grad": dp}
        self.precision = {key: str(value.dtype) for key, value in tensors.items()}
        self.precision["bytes_per_amplitude"] = state.element_size()
        assert state.dtype == torch.complex64 and p.dtype == z.dtype == dp.dtype == torch.float32
        self.print("precision", self.precision)

    def finish(self):
        values = torch.tensor([self.worst[key] for key in sorted(self.worst)], device=self.device)
        if self.world > 1:
            dist.all_reduce(values, op=dist.ReduceOp.MAX)
        out = dict(world=self.world, device=str(self.device), precision=self.precision, counts=self.counts, names=self.cases,
                   max_errors=dict(zip(sorted(self.worst), values.tolist())))
        if self.policy_cases:
            out["policy_cases"] = self.policy_cases
        if self.local_cases:
            out["local_cases"] = self.local_cases
        if self.rank == 0:
            print("PASS", json.dumps(out, sort_keys=True), flush=True)
            if self.args.json:
                Path(self.args.json).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")


def run(device, args):
    torch.manual_seed(123)
    checks = Checks(device, args)
    for name in args.suites:
        if name in ("permutations", "phases", "controls"):
            checks.local_gates(name)
        else:
            getattr(checks, name)()
    checks.finish()


def cpu_worker(rank, size, uri, args):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=uri, rank=rank, world_size=size, timeout=timedelta(seconds=120))
    try:
        run(torch.device("cpu"), args)
    finally:
        dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, help="Launch a local CPU/Gloo group, including on Windows")
    parser.add_argument("--suites", nargs="+", default=[
        "gates", "operator_registry", "circuits", "extras", "controlled", "density", "density_gates",
        "readouts", "product", "edge", "modules", "reuse", "boundaries", "wide", "precision_check", "ppo", "policy",
        "local_gates", "local_boundaries",
    ])
    parser.add_argument("--json")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
    if args.workers:
        with tempfile.TemporaryDirectory() as temp:
            uri = (Path(temp) / "store").as_uri()
            torch.multiprocessing.spawn(cpu_worker, (args.workers, uri, args), nprocs=args.workers)
    else:
        from model.distributed import training_runtime
        with training_runtime() as rt:
            if rt.world_size == 1:
                parser.error("Use torchrun with multiple ranks or --workers 2")
            run(rt.device, args)


if __name__ == "__main__":
    main()
