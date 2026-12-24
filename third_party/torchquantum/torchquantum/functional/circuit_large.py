"""Reuse large-state fusion decisions while binding live angles on every run."""
import os

import torch

from . import triton_tier2_gates as tier2
from .fusion_opt import _LargeFusionBuffer
from .gate_wrapper import _apply_gate_direct_tensor


class _Sum(tuple):
    """Ordered RZ operands, distinct from the pair of angles for RY/RZ."""


def _bind(index, slots, device):
    if not isinstance(index, _Sum):
        return slots[index]
    value = slots[index[0]].to(device, torch.float32).reshape(-1, 1)
    for i in index[1:]:
        value = value + slots[i].to(device, torch.float32).reshape(-1, 1)
    return value


class _Recorder(_LargeFusionBuffer):
    """Use the ordinary barrier, ordering and length rules with integer slots."""

    def _emit(self, name, mat, wires, params=None, inverse=False):
        self.code.append((name, tuple(wires), params, inverse))

    def record(self, ops):
        self.code = []
        for name, wires, slot, inverse in ops:
            if name == "hadamard":
                self.barrier(wires)
                self._emit(name, None, wires, inverse=inverse)
                continue
            if name == "rz":
                # Merge only the operand descriptors. Keep pending_1q_counts
                # intact so max_fusion_gates still counts original gates.
                pending = self.pending_1q.get(wires[0])
                if pending and pending[-1][0] == "rz":
                    previous = pending.pop()[1]
                    terms = previous if isinstance(previous, _Sum) else (previous,)
                    slot = _Sum((*terms, slot))
            self.append(name, wires, slot, inverse, None)
        self.barrier(tuple(self.pending_1q))
        return tuple(self.code)


class LargeFusionPlan:
    """A bounded, device-independent program for one fixed local gate sequence."""

    def __init__(self, ops):
        self.builds = self.hits = 0
        self._last = None
        self._ops = ()
        checked, angles = [], {}
        for name, wires, slot, inverse in ops:
            if type(name) is not str or type(inverse) is not bool:
                return
            if name not in ("hadamard", "ry", "rz", "cz", "cnot"):
                return
            arity = 2 if name in ("cz", "cnot") else 1
            if (len(wires) != arity or any(type(w) is not int or w < 0 for w in wires)
                    or len(set(wires)) != arity):
                return
            if name in ("ry", "rz"):
                if type(slot) is not int or slot < 0 or inverse:
                    return
                angles[slot] = None
            elif slot is not None:
                return
            checked.append((name, tuple(wires), slot, inverse))
        if checked:
            self._ops = tuple(checked)
            self._angles = tuple(angles)
            self._max_wire = max(w for _, wires, _, _ in checked for w in wires)

    def try_run(self, device, cfg, slots):
        """Return False before doing any quantum work when a live guard fails."""
        if (not self._ops or not cfg.effective_fusion or cfg.memory_mode != "none"
                or device._tq_buffer_name != "states" or device.has_pending
                or device._tq_flushing or device.__dict__.get("_tq_checkpoint_block")
                or device.record_op):
            return False
        n = device.n_wires
        if n <= self._max_wire or n <= min(8, int(os.environ.get("TQ_FUSION_SMALL_MAX_WIRES", "8"))):
            return False
        state = device._get_raw_states()
        if state.ndim != n + 1 or not tier2.can_use_triton_tier2_state(state):
            return False
        if any(i >= len(slots) or not tier2.can_use_triton_tier2_angle(slots[i], state)
               for i in self._angles):
            return False

        from . import mat_dict
        last = self._last
        if last is None or last[0] != cfg.max_fusion_gates:
            code = _Recorder(device, "none", state, cfg).record(self._ops)
            self._last = (cfg.max_fusion_gates, code)
            self.builds += 1
        else:
            code = last[1]
            self.hits += 1
        for name, wires, operand, inverse in code:
            if name == "_fused_ry_rz_pair":
                p = tuple(_bind(i, slots, state.device) for i in operand)
            elif operand is not None:
                p = _bind(operand, slots, state.device)
            else:
                p = None
            state = _apply_gate_direct_tensor(state, False, name, mat_dict.get(name), "bmm",
                                              wires, p, len(wires), inverse, config=cfg)
        device._set_raw_states(state)
        return True
