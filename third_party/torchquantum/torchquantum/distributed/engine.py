"""State-vector sharding above the existing local TorchQuantum dispatcher."""
from collections import defaultdict, deque
from dataclasses import dataclass, replace
from numbers import Integral
import math
import weakref

import torch

from ..backend_config import activate_config, resolve_triton_config
from ..device.devices import _PendingStateDevice
from ..functional.gate_wrapper import _build_gate_matrix, gate_wrapper
from ..functional import memory_opt
from .communication import Link, Sum, replicate
from .product import prepare
from .operations import (
    CONTROLLED_TARGETS, DIAGONAL, MULTIX, ControlBlock, ControlledX, Diagonal, IndexSwap,
    controlled, density_reset, streamed_matrix,
)


@dataclass(frozen=True)
class Gate:
    name: str
    mat: object
    method: str
    wires: tuple
    params: object
    inverse: bool

    def matrix(self):
        return _build_gate_matrix(self.name, self.mat, self.params, len(self.wires), self.inverse)


class _Local(_PendingStateDevice):
    """Borrow a shard, including a possible zero-wire shard, without allocating a template."""
    _tq_buffer_name = "states"
    record_op = False
    device_name = "default"

    def __init__(self, state, checkpoint):
        super().__init__()
        self.n_wires = state.ndim - 1
        self.device = state.device
        self.bsz = state.size(0)
        self.register_buffer("states", state)
        self._tq_checkpoint_block = checkpoint

    def _get_raw_states(self):
        return self._buffers["states"]

    def _set_raw_states(self, x):
        self._buffers["states"] = x

    def _drain_fusion(self):
        if self._tq_fusion_buf is not None:
            buf, self._tq_fusion_buf = self._tq_fusion_buf, None
            buf()

    def adjoint_readout(self, readout):
        self._drain_fusion()
        tape = self._tq_pending_flush
        if isinstance(tape, memory_opt._PendingGates) and tape.mode == "adjoint":
            self._tq_pending_flush = None
            return tape(readout)

    def boundary(self, action, cfg, params=None, inverse=False):
        # Drain only fusion. A reversible exchange belongs INSIDE the memory
        # tape, so it does not force a full-sized adjoint anchor at every swap.
        self._drain_fusion()
        mode = memory_opt._device_mode(self, cfg)
        memory_opt.enqueue_or_apply_fused(
            self, mode, "_shard_action", action, (), params, inverse, config=cfg)


def _qft(gate, device):
    # Exact positive-exponent QFT with the original big-endian wire ordering.
    from ..functional import mat_dict
    ops = []
    for i, w in enumerate(gate.wires):
        ops.append(Gate("hadamard", mat_dict["hadamard"], "bmm", (w,), None, False))
        for j in range(i + 1, len(gate.wires)):
            phase = torch.tensor(math.pi / (1 << (j - i)), device=device)
            ops.append(Gate("cu1", mat_dict["cu1"], "bmm", (gate.wires[j], w), phase, False))
    for i in range(len(gate.wires) // 2):
        pair = (gate.wires[i], gate.wires[-1 - i])
        ops.append(Gate("swap", mat_dict["swap"], "bmm", pair, None, False))
    return [replace(op, inverse=True) for op in reversed(ops)] if gate.inverse else ops


def _density_gates(gate, n):
    # Row-major vec(U rho U†): U on ket wires and conjugate U on bra wires.
    bra = tuple(w + n for w in gate.wires)
    if gate.name == "_controlled":
        yield gate
        yield replace(gate, wires=bra, params=gate.params.conj())
    elif gate.name in DIAGONAL or gate.name in MULTIX:
        yield gate
        yield replace(gate, wires=bra, inverse=not gate.inverse)
    else:
        mat = gate.matrix()
        yield Gate("qubitunitaryfast", mat, "bmm", gate.wires, None, False)
        yield Gate("qubitunitaryfast", mat.conj(), "bmm", bra, None, False)


class Shards:
    """A deferred segment with a logical-to-physical layout and a local executor."""

    def __init__(self, device, density=False):
        self.owner = weakref.ref(device)
        self.density = density
        self.n = device.n_wires * (2 if density else 1)
        self.link = Link(self.n)
        self.k = self.link.k
        self.local = self.n - self.k
        self.order = list(range(self.n))
        self.swaps = []
        self.queue = []
        self.cfg = None
        self.grad_mode = None
        self._initial = None

    def mark_zero(self, tensor):
        # In-place changes to a newly allocated state invalidate the fast path.
        self._initial = None if tensor.is_inference() else (weakref.ref(tensor), tensor._version)

    def _pristine(self, tensor):
        return (self._initial is not None and self._initial[0]() is tensor
                and self._initial[1] == tensor._version and not tensor.requires_grad)

    def clear(self):
        self._initial = None
        self.queue.clear()
        self.swaps.clear()
        self.order[:] = range(self.n)
        self.cfg = None

    def enqueue(self, name, mat, method, wires, params, inverse):
        q = self.owner()
        cfg = resolve_triton_config(q)
        mode = (torch.is_grad_enabled(), torch.is_inference_mode_enabled())
        if self.queue and (cfg != self.cfg or self.grad_mode != mode):
            self.execute()
        if name == "globalphase":
            wires = ()
        if (len(set(wires)) != len(wires) or
                any(not isinstance(w, Integral) or not 0 <= w < q.n_wires for w in wires)):
            raise ValueError(f"Expected distinct logical wires in [0, {q.n_wires}), got {wires}")
        if method not in ("bmm", "einsum"):
            raise ValueError(f"Unknown distributed computation method {method}")
        self.cfg = cfg
        self.grad_mode = mode
        self.queue.append(Gate(name, mat, method, tuple(map(int, wires)), params, inverse))
        q._tq_pending_flush = self

    def __call__(self):
        # Public state access always presents a contiguous canonical rank shard.
        self.execute(canonical=True)

    def _expand(self, device):
        args = (p for op in self.queue for p in (op.params, op.mat))
        replacements = replicate(args, device)
        for op in self.queue:
            p = replacements.get(id(op.params), op.params)
            if isinstance(p, torch.Tensor):
                p = p.to(device)
            m = replacements.get(id(op.mat), op.mat)
            op = replace(op, params=p, mat=m)
            for g in (_qft(op, device) if op.name == "qft" else (op,)):
                if self.density:
                    yield from _density_gates(g, self.n // 2)
                else:
                    yield g

    def _agree_segment(self, raw, checkpoint, canonical, readout):
        cfg = self.cfg
        pristine = cfg.sp_product_init and not self.density and self._pristine(raw)
        limit = cfg.max_fusion_gates
        return self.link.agree_segment(
            raw.device, pristine, n=self.n, batch=raw.size(0), density=self.density,
            gates=len(self.queue), canonical=canonical, readout=readout is not None,
            grad=self.grad_mode[0], inference=self.grad_mode[1], checkpoint=checkpoint,
            caller_grad=torch.is_grad_enabled(), caller_inference=torch.is_inference_mode_enabled(),
            triton_level=cfg.triton_level, fusion=cfg.fusion,
            max_fusion_gates=-1 if limit is None else min(limit, (1 << 63) - 1),
            memory_mode=("none", "checkpoint", "adjoint").index(cfg.memory_mode),
            sp_product_init=cfg.sp_product_init, sp_reorder=cfg.sp_reorder,
            sp_layout=("restore", "dynamic", "lookahead").index(cfg.sp_layout))

    def execute(self, canonical=False, readout=None):
        """Return a local tensor, or a compact local readout when requested."""
        q = self.owner()
        raw = q._buffers[q._tq_buffer_name]
        if not self.queue and (not canonical or not self.swaps):
            return raw if readout is None else readout(raw)
        # Measurements can continue in the caller's grad context after execute
        # returns. Check that context before installing the enqueue snapshot.
        checkpoint = q.__dict__.get("_tq_checkpoint_block", False) or (
            self.density and self.cfg.memory_mode == "adjoint")
        product = self._agree_segment(raw, checkpoint, canonical, readout)
        grad, inference = self.grad_mode
        with torch.inference_mode(inference), torch.set_grad_enabled(grad), activate_config(self.cfg):
            local = _Local(raw, checkpoint)
            restore = self.cfg.sp_layout == "restore"
            if restore and self.swaps:
                # A previous dynamic/lookahead segment can leave a live layout.
                self._restore(local)
            ops = list(self._expand(raw.device))
            if product:
                ops = prepare(ops, local, self.link)
            self._initial = None
            if self.cfg.sp_reorder:
                ordered = self._schedule(ops)
                self.link.reordered_gates += sum(a is not b for a, b in zip(ops, ordered))
                ops = ordered
            future = None
            if self.k and self.cfg.sp_layout == "lookahead":
                future = defaultdict(deque)
                for i, op in enumerate(ops):
                    if op.name not in DIAGONAL:
                        for w in op.wires:
                            future[w].append(i)
            for op in ops:
                if future is not None and op.name not in DIAGONAL:
                    for w in op.wires:
                        future[w].popleft()
                self._dispatch(local, op, future)
                if restore and self.swaps:
                    self._restore(local)
            if canonical:
                self._restore(local)
            values = local.adjoint_readout(readout) if readout is not None else None
            state = local.states
            q._buffers[q._tq_buffer_name] = state
            self.queue.clear()
            q._tq_pending_flush = self if self.swaps else None
        if readout is None:
            return state
        return readout(state) if values is None else values

    def _schedule(self, ops):
        """Group independent one-wire gates, preserving each wire's gate order.

        Prefer wires that are local at segment entry. The layout policy
        chooses actual exchanges during dispatch, after this pass.
        """
        result = []
        groups = defaultdict(list)
        rank_wires = set(self.order[:self.k])

        def emit():
            for wire in sorted(groups, key=lambda w: w in rank_wires):
                result.extend(groups[wire])
            groups.clear()

        for op in ops:
            if len(op.wires) == 1:
                groups[op.wires[0]].append(op)
            else:
                if groups:
                    emit()
                result.append(op)
        emit()
        return result

    def _exchange(self, local, g, l):
        local.boundary(IndexSwap(self.link, self.link.mask(g), l - self.k + 1), self.cfg)
        self.order[g], self.order[l] = self.order[l], self.order[g]
        self.link.layout_swaps += 1

    def _restore(self, local):
        for g, l in reversed(self.swaps):
            self._exchange(local, g, l)
        self.swaps.clear()

    def _localize(self, local, wires, future):
        for w in wires:
            g = self.order.index(w)
            if g < self.k:
                # Fixed policies use the first available physical slot. Only
                # lookahead prefers the farthest next non-diagonal use.
                def priority(i):
                    uses = future[self.order[i]]
                    return (uses[0] if uses else math.inf, -i)
                slots = (i for i in range(self.k, self.n) if self.order[i] not in wires)
                l = next(slots) if future is None else max(slots, key=priority)
                self._exchange(local, g, l)
                self.swaps.append((g, l))

    def _dispatch(self, local, op, future):
        pos = tuple(self.order.index(w) for w in op.wires)
        remote = any(w < self.k for w in pos)
        if op.name in DIAGONAL and (remote or op.name in ("globalphase", "multirz")):
            action = Diagonal(op.name, op.mat, pos, self.k, self.link.rank)
            local.boundary(action, self.cfg, op.params, op.inverse)
            return
        if op.name == "_controlled":
            count = op.mat
            local.states = controlled(local.states, op.params.to(local._get_raw_states()),
                                      pos[:-count], pos[-count:], self.link)
            return
        if self.local and (op.name in MULTIX or (
                op.name in ("cnot", "toffoli", "c3x", "c4x") and remote)):
            self._localize(local, op.wires[-1:], future)
            pos = tuple(self.order.index(w) for w in op.wires)
            on = int(op.name != "multixcnot")
            active = all(self.link.bit(w) == on for w in pos[:-1] if w < self.k)
            controls = tuple(w - self.k + 1 for w in pos[:-1] if w >= self.k)
            local.boundary(ControlledX(controls, pos[-1] - self.k + 1, active, on), self.cfg)
            return
        targets = CONTROLLED_TARGETS.get(op.name)
        if remote and targets and self.local >= targets:
            # A control bit can stay in the rank address. Only mixed axes
            # have to be brought into this shard by a pairwise exchange.
            self._localize(local, op.wires[-targets:], future)
            pos = tuple(self.order.index(w) for w in op.wires)
            remote = any(w < self.k for w in pos)
            if remote:
                block = ControlBlock(op.name, op.mat, pos, self.k, self.link.rank)
                wires = [w - self.k for w in pos if w >= self.k]
                gate_wrapper("_control_block", block, op.method, local, wires,
                             op.params, n_wires=len(wires), inverse=op.inverse)
                return
        if len(pos) > self.local:
            local.states = streamed_matrix(local.states, op.matrix(), pos, self.link, op.method)
            return
        if remote:
            self._localize(local, op.wires, future)
        wires = [self.order.index(w) - self.k for w in op.wires]
        gate_wrapper(op.name, op.mat, op.method, local, wires, op.params,
                     n_wires=len(wires), inverse=op.inverse)

    def reset(self, wires):
        """Match TorchQuantum's projection and global zero-norm fallback."""
        q = self.owner()
        wires = [wires] if isinstance(wires, Integral) else wires
        if self.density:
            return density_reset(q, wires)
        x = q.states.clone()
        for w in wires:
            if not 0 <= w < self.n:
                raise ValueError(f"Invalid reset wire {w}")
            if w < self.k:
                if self.link.bit(w):
                    x = x * 0
            else:
                x.select(w - self.k + 1, 1).zero_()
        mass = Sum.apply(x.reshape(len(x), -1).abs().square().sum(1), False)
        shape = (-1,) + (1,) * self.local
        empty = (mass == 0).reshape(shape)
        y = x / torch.where(empty, 1., mass.reshape(shape)).sqrt()
        q.states = torch.where(empty, q.state, y)
