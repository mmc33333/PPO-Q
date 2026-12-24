"""Static routing for a pure-state segment. Parameter tensors live on the caller."""
from typing import NamedTuple
from itertools import groupby

from ..functional.gate_wrapper import _apply_gate_direct_tensor, gate_wrapper
from ..functional.circuit_replay import LocalFusion
from .communication import replicate
from .engine import Gate, Shards
from .operations import (
    CONTROLLED_TARGETS, DIAGONAL, MULTIX, local_controlled_x, local_diagonal,
)
from .product import apply_prefix, prefix_steps


class _Route(NamedTuple):
    prefix: tuple
    actions: tuple
    swaps: tuple
    reordered: int


class _Deferred(Exception):
    """Use normal expansion and dispatch for this whole segment."""


def _group_local(actions):
    # Each non-local action starts with a fusion barrier in _Local. Never
    # combine gates across an exchange or a rank-dependent operation.
    for local, group in groupby(actions, key=lambda op: op[0] == "local"):
        if not local:
            yield from group
            continue
        ops = tuple((name, wires, None if name in ("hadamard", "cnot", "cz") else slot, inv)
                    for _, name, wires, slot, inv in group)
        yield "group", LocalFusion(ops), None, None, False


class _Planner(Shards):
    """Dry-run the ordinary scheduler on a private copy of the wire order.

    The traversal calls _localize and _restore as usual. Its two output
    methods emit instructions without touching the quantum state or link.
    """

    def __init__(self, sp):
        self.cfg, self.n, self.k = sp.cfg, sp.n, sp.k
        self.local, self.link = sp.local, sp.link
        self.order = sp.order.copy()
        self.swaps = []
        self.actions = []

    def build(self, ops, product):
        prefix = prefix_steps(ops, self.n) if product else ()
        try:
            reordered = self._walk(None, ops[len(prefix) * self.n:])
        except _Deferred:
            return None
        actions = self.actions
        if self.cfg.effective_fusion and self.cfg.memory_mode == "none":
            actions = _group_local(actions)
        return _Route(prefix, tuple(actions), tuple(self.swaps), reordered)

    def _exchange(self, local, g, l):
        self.actions.append(("swap", None, (g, l), None, False))
        self.order[g], self.order[l] = self.order[l], self.order[g]

    def _dispatch(self, local, op, future):
        # Slots are original queue indices. Reordering never changes a slot.
        name, slot = op.name, op.params
        pos = tuple(self.order.index(w) for w in op.wires)
        remote = any(w < self.k for w in pos)
        if name in ("qft", "_controlled"):
            raise _Deferred
        if name in DIAGONAL and (remote or name in ("globalphase", "multirz")):
            # The phase or its sign can depend on a live angle and the rank.
            self.actions.append(("diagonal", name, pos, slot, op.inverse))
            return
        if self.local and (name in MULTIX or (
                name in ("cnot", "toffoli", "c3x", "c4x") and remote)):
            self._localize(local, op.wires[-1:], future)
            pos = tuple(self.order.index(w) for w in op.wires)
            name, wires = local_controlled_x(name, pos, self.link)
            self.actions.append(("fixed", name, wires, None, op.inverse))
            return
        if len(pos) > self.local or (remote and name in CONTROLLED_TARGETS):
            raise _Deferred
        if remote:
            self._localize(local, op.wires, future)
        wires = tuple(self.order.index(w) - self.k for w in op.wires)
        self.actions.append(("local", name, wires, slot, op.inverse))


class ShardPlan:
    """One immutable sequence of built-in gates and its last compatible route.

    The constructor receives validated logical gates. No device, matrix,
    activation or parameter tensor is retained. Even on a hit, agreement,
    parameter replication and differentiation belong to this invocation.
    """

    def __init__(self, ops):
        from ..functional import mat_dict
        if any(op.params is not None or op.method != "bmm" or op.mat is not mat_dict[op.name]
               for op in ops):
            raise ValueError("ShardPlan requires unbound built-in bmm gate descriptors")
        self.ops = tuple(Gate(op.name, None, op.method, tuple(op.wires), i, op.inverse)
                         for i, op in enumerate(ops))
        self._last = None
        self.builds = self.hits = self.fallbacks = 0

    def fusion_counts(self):
        if self._last is not None and self._last[1] is not None:
            for kind, group, *_ in self._last[1].actions:
                if kind == "group":
                    yield group.counts()

    def replay(self, sp, local, params, product):
        from ..functional import mat_dict
        cfg = sp.cfg
        key = (sp.n, sp.k, sp.link.rank, cfg, tuple(sp.order), product)
        cached = self._last
        if cached is None or cached[0] != key:
            route = _Planner(sp).build(self.ops, product)
            self._last = key, route
            self.builds += 1
        else:
            route = cached[1]
            if route is not None:
                self.hits += 1

        if route is None:
            # No operation was executed during planning. Restore the original
            # queue for expansion (e.g. QFT) or a streamed wide matrix.
            self.fallbacks += 1
            sp.queue[:] = [Gate(op.name, mat_dict[op.name], op.method, op.wires, p, op.inverse)
                           for op, p in zip(self.ops, params)]
            return False

        device = local.device
        copies = replicate(params, device)
        values = tuple(None if p is None else copies.get(id(p), p).to(device) for p in params)
        if route.prefix:
            apply_prefix(route.prefix, local, sp.link, values)
        sp.link.reordered_gates += route.reordered
        direct = not cfg.effective_fusion and cfg.memory_mode == "none" and not local._tq_checkpoint_block
        for kind, name, wires, slot, inverse in route.actions:
            if kind == "group":
                group = name
                if not group.try_run(local, cfg, values):
                    for op, axes, i, inv in group.ops:
                        gate_wrapper(op, mat_dict[op], "bmm", local, axes,
                                     None if i is None else values[i],
                                     n_wires=len(axes), inverse=inv)
            elif kind == "local":
                p = values[slot]
                if direct:
                    result = _apply_gate_direct_tensor(
                        local._get_raw_states(), False, name, mat_dict[name], "bmm",
                        wires, p, len(wires), inverse, config=cfg)
                    local._set_raw_states(result)
                else:
                    gate_wrapper(name, mat_dict[name], "bmm", local, wires, p,
                                 n_wires=len(wires), inverse=inverse)
            elif kind == "swap":
                sp._exchange(local, *wires)
            elif kind == "fixed":
                local.local_gate(name, wires, None, inverse, "bmm", cfg)
            else:
                mapped, axes, p = local_diagonal(name, wires, values[slot], sp.link)
                if (mapped == "globalphase" and inverse and p.is_complex()
                        and name not in ("globalphase", "multirz")):
                    p = p.conj()
                local.local_gate(mapped, axes, p, inverse, "bmm", cfg)
        # Repeated reads may need to reverse the original sequence of swaps.
        sp.swaps.extend(route.swaps)
        return True
