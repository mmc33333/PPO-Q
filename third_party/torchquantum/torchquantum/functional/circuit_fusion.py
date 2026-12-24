"""Static packing instructions for a complete, local small-tape fusion segment."""
import os

import torch

from ..backend_config import activate_config
from . import fusion_opt
from . import triton_tier2_gates as tier2
from . import triton_tier3_fusion as tier3
from .gate_wrapper import _apply_gate_direct_tensor


class SmallTapePlan:
    """A bounded, tensor-free plan for built-in pure-state bmm gates.

    Call at a fusion boundary with the whole local segment. Memory replay and
    pending operations stay with the original dispatcher. All eligibility checks
    precede execution, so False leaves the device untouched.
    """

    def __init__(self, ops):
        self.ops = tuple(ops)
        self._indices = tuple(dict.fromkeys(i for _, _, i, _ in self.ops if i is not None))
        self._last = None
        self.builds = self.hits = 0

    def _build(self, state, n, limit, slots):
        blocks = []
        for start in range(0, len(self.ops), limit):
            rows, shared, batched = [], [], []
            for name, wires, i, inverse in self.ops[start:start + limit]:
                param = None if i is None else slots[i]
                op = fusion_opt._small_op(name, wires, param, inverse, state, n)
                if op is None:
                    return None
                code, b0, b1, inv, _ = op
                slot, flags = -1, int(inv)
                if param is not None:
                    per_sample = param.numel() != 1
                    indices = batched if per_sample else shared
                    slot = len(indices)
                    indices.append(i)
                    flags |= int(per_sample) << 1
                rows.append((code, b0, b1, slot, flags))
            blocks.append((start, tuple(rows), tuple(shared), tuple(batched)))
        return tuple(blocks)

    def try_run(self, device, cfg, slots):
        from . import mat_dict

        if (not self.ops or cfg.memory_mode != "none" or device._tq_buffer_name != "states"
                or device._tq_flushing or device.has_pending or device.record_op
                or device.__dict__.get("_tq_checkpoint_block")
                or not fusion_opt.is_triton_fusion_enabled(device, cfg)):
            return False
        n = device.n_wires
        if not 1 <= n <= min(8, int(os.environ.get("TQ_FUSION_SMALL_MAX_WIRES", "8"))):
            return False
        state = device._get_raw_states()
        if (not state.is_cuda or state.dtype != torch.complex64 or state.is_nested
                or state.layout != torch.strided or state.shape[1:] != (2,) * n):
            return False
        for name, _, _, _ in self.ops:
            mat = mat_dict.get(name)
            if mat is None or (isinstance(mat, torch.Tensor) and mat.requires_grad):
                return False

        # A ShardPlan may bind a fixed gate to a slot containing None. Classify
        # every used slot again, especially when batch size changes to or from 1.
        kinds = []
        for i in self._indices:
            if not 0 <= i < len(slots):
                return False
            p = slots[i]
            if p is None:
                kinds.append(None)
            elif tier2.can_use_triton_tier2_angle(p, state):
                kinds.append(p.numel() == 1)
            else:
                return False
        limit = cfg.max_fusion_gates or len(self.ops)
        key = (n, limit, tuple(kinds))
        if self._last is None or self._last[0] != key:
            blocks = self._build(state, n, limit, slots)
            if blocks is None:
                return False
            self._last = key, blocks
            self.builds += 1
        else:
            blocks = self._last[1]
            self.hits += 1

        def angle(i):
            return slots[i].reshape(-1).to(device=state.device, dtype=torch.float32)

        with activate_config(cfg):
            for start, rows, shared, batched in blocks:
                need_grad = torch.is_grad_enabled() and (
                    state.requires_grad or any(slots[i].requires_grad for i in shared + batched)
                )
                with torch.set_grad_enabled(need_grad):
                    if len(rows) == 1:
                        name, wires, i, inverse = self.ops[start]
                        state = _apply_gate_direct_tensor(
                            state, False, name, mat_dict[name], "bmm", wires,
                            None if i is None else slots[i], len(wires), inverse, config=cfg)
                    else:
                        # Keep one entry per use, including repeated slots, so
                        # cat/stack accumulate into this invocation's input graph.
                        sp = (torch.cat([angle(i) for i in shared]) if shared
                              else state.new_empty(0, dtype=torch.float32))
                        bp = (torch.stack([angle(i) for i in batched]) if batched
                              else state.new_empty((0, state.shape[0]), dtype=torch.float32))
                        state = tier3.triton_apply_small_tape(state, rows, rows, sp, bp)
        device._set_raw_states(state)
        return True
