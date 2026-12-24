"""Exact separable prefix preparation for a new zero state."""
from collections import defaultdict

import torch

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


def prefix_steps(ops, n):
    """Group a uniform separable prefix by step, in logical wire order."""
    groups = defaultdict(list)
    allowed = ("hadamard", "rx", "ry", "rz")
    for op in ops:
        if op.method != "bmm" or len(op.wires) != 1 or op.name not in allowed:
            break
        groups[op.wires[0]].append(op)
    if not n or len(groups) != n:
        return ()
    wires = [groups[i] for i in range(n)]
    signature = [(g.name, g.inverse) for g in wires[0]]
    if any([(g.name, g.inverse) for g in gs] != signature for gs in wires[1:]):
        return ()
    return tuple(zip(*wires))


def prepare(ops, local, link):
    """Batch independent wires through the unchanged one-wire execution path."""
    steps = prefix_steps(ops, local.n_wires + link.k)
    if not steps:
        return ops
    end = apply_prefix(steps, local, link)
    return ops[end:]


def apply_prefix(steps, local, link, params=None):
    """Cached steps refer to parameter positions. Only live angles enter the graph."""
    from ..functional import mat_dict
    n = local.n_wires + link.k
    b = local.bsz
    state = local._get_raw_states()
    # The worker inherits the active backend snapshot. Any fusion limit
    # applies to its local kernels, never to the length of the prefix.
    init = state.new_zeros((b * n, 2))
    init[:, 0] = 1
    worker = type(local)(init, local._tq_checkpoint_block)
    for step in steps:
        gate = step[0]
        mat = gate.mat if params is None else mat_dict[gate.name]
        angles = [g.params if params is None else params[g.params] for g in step]
        p = None
        if angles[0] is not None:
            p = torch.stack([angle.reshape(-1).expand(b) for angle in angles], dim=1).reshape(-1)
        gate_wrapper(gate.name, mat, gate.method, worker, [0], p, inverse=gate.inverse)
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
    end = n * len(steps)
    link.product_gates += end
    return end
