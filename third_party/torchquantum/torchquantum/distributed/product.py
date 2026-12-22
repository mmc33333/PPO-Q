"""Exact separable prefix preparation for a new zero state."""
from collections import defaultdict

import torch
import torch.distributed as dist

from ..functional.gate_wrapper import gate_wrapper


def _product(factors):
    # A balanced tree needs only O(sqrt(local length)) saved factors at its
    # largest multiply. No dense Kronecker matrix and no large saved prefix.
    if len(factors) == 1:
        return factors[0]
    half = len(factors) // 2
    left = _product(factors[:half])
    right = _product(factors[half:])
    return (left.unsqueeze(2) * right.unsqueeze(1)).flatten(1)


def prepare(ops, local, link, cfg, pristine):
    """Batch independent wires through the unchanged one-wire execution path.

    Only the initial, uniform sequence of supported one-wire gates is folded.
    Disjoint gates commute, and the first multi-wire gate always ends the prefix.
    This uses neither an assumption about PPO nor a new gate implementation.
    """
    groups = defaultdict(list)
    end = 0
    allowed = ("hadamard", "rx", "ry", "rz")
    for op in ops:
        if op.method != "bmm" or len(op.wires) != 1 or op.name not in allowed:
            break
        groups[op.wires[0]].append(op)
        end += 1
    n = local.n_wires + link.k
    if len(groups) != n:
        return ops
    wires = [groups[i] for i in range(n)]
    signature = [(g.name, g.inverse) for g in wires[0]]
    if any([(g.name, g.inverse) for g in gs] != signature for gs in wires[1:]):
        return ops
    if cfg.max_fusion_gates is not None and len(signature) > cfg.max_fusion_gates:
        return ops

    b = local.bsz
    state = local._get_raw_states()
    # A user may edit only one rank's zero shard in place. Agree on eligibility
    # before choosing an execution path with a different communication schedule.
    if link.size > 1:
        edited = torch.tensor(int(not pristine), device=state.device, dtype=torch.int32)
        dist.all_reduce(edited)
        pristine = not edited.item()
    if not pristine:
        return ops
    init = state.new_zeros((b * n, 2))
    init[:, 0] = 1
    worker = type(local)(init, local._tq_checkpoint_block)
    for step in zip(*wires):
        gate = step[0]
        p = None
        if gate.params is not None:
            p = torch.stack([g.params.reshape(-1).expand(b) for g in step], dim=1).reshape(-1)
        gate_wrapper(gate.name, gate.mat, gate.method, worker, [0], p, inverse=gate.inverse)
    amplitudes = worker.states.reshape(b, n, 2)
    # Scale just one tiny factor before forming the product of local wires.
    coefficient = amplitudes[:, 0, link.bit(0)] if link.k else None
    for i in range(1, link.k):
        coefficient = coefficient * amplitudes[:, i, link.bit(i)]
    factors = list(amplitudes[:, link.k:].unbind(1))
    if factors:
        if coefficient is not None:
            factors[0] = factors[0] * coefficient[:, None]
        seed = _product(factors)
    else:
        seed = coefficient
    local._set_raw_states(seed.reshape_as(state))
    return ops[end:]
