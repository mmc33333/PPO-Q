"""Bounded plans for fixed pure-state circuits with explicitly bound tensor inputs.

Only emit built-in gates in the capture callback. Classical preprocessing and
readout belong outside it. The caller supplies a different structural key when
the gate sequence changes. No Python bytecode or data-dependent branch tracing.
"""
from collections import OrderedDict
import os

import torch

from .backend_config import resolve_triton_config, resolve_fallback_complex_backend
from .distributed.engine import Gate
from .distributed.plan import ShardPlan
from .functional import mat_dict, triton_gate_registry as registry
from .functional.circuit_replay import LocalFusion
from .functional.gate_wrapper import _apply_gate_direct_tensor, gate_wrapper
from .functional.structured import MatrixFree


class _Unsupported(Exception):
    pass


class _Recorder:
    """Short-lived recorder. Only integer slot indices survive capture."""

    def __init__(self, n, slots):
        self.n = n
        self.indices = {id(v): i for i, v in enumerate(slots)}
        self.ops = []

    def capture_gate(self, name, mat, method, wires, params, inverse, n_wires, static):
        wires = tuple(wires)
        if (static or method != "bmm" or name not in mat_dict or mat_dict[name] is not mat
                or name not in registry._preparable or type(inverse) is not bool
                or (n_wires is not None and n_wires != len(wires))
                or any(type(w) is not int or not 0 <= w < self.n for w in wires)
                or len(set(wires)) != len(wires)):
            raise _Unsupported
        spec = registry.get_triton_gate_spec(name)
        if (spec is not registry._preparable[name].spec
                or (spec.arity is not None and len(wires) != spec.arity)
                or spec.requires_params != (params is not None)
                or (inverse and not spec.supports_inverse)):
            raise _Unsupported
        slot = None if params is None else self.indices.get(id(params))
        if params is not None and slot is None:
            raise _Unsupported
        self.ops.append((name, wires, slot, inverse))


_STRUCTURED = frozenset(("globalphase", "multirz", "multicnot", "multixcnot", "qft"))


class _Plan:
    def __init__(self, ops, sharded):
        self.ops = tuple(ops)
        self.fusion = LocalFusion(self.ops)
        self.shard = None
        if sharded:
            self.shard = ShardPlan(tuple(Gate(name, mat_dict[name], "bmm", wires, None, inv)
                                         for name, wires, _, inv in ops))

    def run(self, device, cfg, slots):
        sp = device._sp
        if self.shard is not None:
            params = tuple(None if i is None else slots[i] for _, _, i, _ in self.ops)
            sp.enqueue_plan(self.shard, params, cfg)
            return
        if self.fusion.try_run(device, cfg, slots):
            return
        if cfg.effective_fusion or cfg.memory_mode != "none":
            # Existing local optimizers own fusion barriers and autograd tapes.
            for name, wires, i, inv in self.ops:
                gate_wrapper(name, mat_dict[name], "bmm", device, wires,
                             None if i is None else slots[i], len(wires), inverse=inv)
            return
        state = device._get_raw_states()
        for name, wires, i, inv in self.ops:
            p = None if i is None else slots[i]
            mat = mat_dict[name]
            if sp is not None:
                if p is not None:
                    p = p.to(state.device)
                if name in _STRUCTURED:
                    mat = MatrixFree()
            state = _apply_gate_direct_tensor(state, False, name, mat, "bmm", wires,
                                              p, len(wires), inv, config=cfg)
        device._set_raw_states(state)


def _static_key(value):
    return type(value) in (int, bool, str, type(None)) or (
        type(value) is tuple and all(_static_key(item) for item in value))


class CircuitCache:
    """One fixed circuit family per module. A cache miss captures into a fresh device.

    run() returns False when the caller should use its original eager circuit.
    Successful calls leave the result on the device for the ordinary measurement
    path. The cache contains no device, input tensor, parameter, callback or graph.
    """
    maxsize = 8

    def __init__(self):
        self.clear()

    def clear(self):
        self.plans = OrderedDict()
        self.hits = self.misses = self.fallbacks = 0

    def info(self):
        shards = [p.shard for p in self.plans.values() if p.shard is not None]
        counts = [p.fusion.counts() for p in self.plans.values()]
        counts.extend(row for shard in shards for row in shard.fusion_counts())
        return dict(size=len(self.plans), maxsize=self.maxsize, hits=self.hits,
                    misses=self.misses, fallbacks=self.fallbacks,
                    fusion_builds=sum(row[0] for row in counts),
                    fusion_hits=sum(row[1] for row in counts),
                    sp_builds=sum(p.builds for p in shards), sp_hits=sum(p.hits for p in shards),
                    sp_fallbacks=sum(p.fallbacks for p in shards))

    def bypass(self):
        self.fallbacks += 1
        return False

    def run(self, device, slots, emit, *, structure=()):
        """Emit a fixed gate-only function once. Slots must be live tensors.

        Use immutable scalar metadata for structure. Pass a fresh QuantumDevice,
        all current tensors in a stable order, and a no-argument emit callback.
        """
        if (not _static_key(structure) or device.record_op or device.has_pending
                or device._tq_buffer_name != "states"
                or device.__dict__.get("_tq_checkpoint_block")):
            return self.bypass()
        if not isinstance(slots, (tuple, list)) or not all(isinstance(p, torch.Tensor) for p in slots):
            return self.bypass()
        cfg = resolve_triton_config(device)
        sp = device._sp
        state = device._get_raw_states()
        # Sharing can change when replacing a parameter or loading new weights.
        # Record the alias pattern, never the Python ids themselves.
        indices = {}
        aliases = tuple(indices.setdefault(id(p), i) for i, p in enumerate(slots))
        key = (structure, device.n_wires, state.device, state.dtype, state.shape[0],
               None if sp is None else (sp.link.size, sp.link.rank),
               cfg, torch.is_grad_enabled(), torch.is_inference_mode_enabled(),
               registry._registry_version, resolve_fallback_complex_backend(),
               os.environ.get("TQ_FUSION_SMALL_MAX_WIRES"), aliases)
        plan = self.plans.get(key)
        if plan is None:
            recorder = _Recorder(device.n_wires, slots)
            previous = device.record_op
            device.record_op = recorder
            try:
                emit()
            except _Unsupported:
                return self.bypass()
            finally:
                device.record_op = previous
            if not recorder.ops:
                return self.bypass()
            plan = _Plan(recorder.ops, sp is not None and not sp.single_direct(cfg))
            self.plans[key] = plan
            if len(self.plans) > self.maxsize:
                self.plans.popitem(last=False)
            self.misses += 1
        else:
            self.plans.move_to_end(key)
            self.hits += 1
        plan.run(device, cfg, slots)
        return True
