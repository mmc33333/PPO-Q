"""Distributed readouts. Only small statistics or shot indices are reduced."""
from collections import Counter, OrderedDict

import torch
import torch.distributed as dist

from ..backend_config import resolve_triton_config
from ..measurement.triton_measure import can_use_triton_expval_all_z, triton_expval_all_z
from .communication import Sum


def _diagonal(q):
    # Rank bits live on the ket side for an ordinary row partition. When
    # n < k, intersect the flat shard with the arithmetic progression of
    # diagonal entries instead (many ranks may contain no diagonal entry).
    n = q.n_wires
    flat = q.densities.reshape(q.bsz, -1)
    stride = (1 << n) + 1
    start = q._sp.link.rank * flat.size(1)
    offset = (-start) % stride
    return flat[:, offset::stride].real, (start + offset) // stride


class _PartialMass(torch.autograd.Function):
    """Squared norms for independent tiles. Avoid saving an amplitude-sized
    magnitude tensor or computing the unstable derivative of sqrt near zero."""
    @staticmethod
    def forward(ctx, state):
        ctx.save_for_backward(state)
        x = torch.view_as_real(state.resolve_conj()).reshape(len(state), -1)
        return torch.linalg.vector_norm(x, dim=1).square()

    @staticmethod
    def backward(ctx, grad):
        state, = ctx.saved_tensors
        return state * (2 * grad).reshape(-1, *([1] * (state.ndim - 1)))


def _tiled_z(state):
    # Avoid millions of FP32 atomics into one scalar for very wide states.
    # All low wires still use the original fused measurement kernel. Reduce
    # the tile results in PyTorch and recover upper wires from the tile masses.
    b = len(state)
    hi = min(max(state.ndim - 1 - 16, 0), (65535 // max(1, b)).bit_length() - 1)
    tiles = state.flatten(0, hi) if hi else state
    z = triton_expval_all_z(tiles)
    mass = _PartialMass.apply(tiles)
    if not hi:
        return z, mass
    rows = mass.view(b, -1)
    upper = []
    for w in range(hi):
        a, c = rows.view(b, 1 << w, 2, -1).unbind(2)
        upper.append((a - c).sum((1, 2)))
    low = z.view(b, 1 << hi, -1).sum(1)
    return torch.cat((torch.stack(upper, 1), low), 1), rows.sum(1)


def _marginals(q):
    sp = q._sp
    if sp.density:
        probs, start = _diagonal(q)
        ids = torch.arange(start, start + probs.size(1), device=probs.device)
        z = [(probs * (1 - 2 * ((ids >> (q.n_wires-1-w)) & 1))).sum(1)
             for w in range(q.n_wires)]
        return torch.stack(z, 1), probs.sum(1)
    raw = q._buffers["states"]
    cfg = resolve_triton_config(q)
    triton = cfg.uses_specialized_gates and can_use_triton_expval_all_z(raw)
    if triton and cfg.memory_mode == "adjoint" and torch.is_grad_enabled() and raw.numel() >= (1 << 21):
        low, mass = sp.execute(readout=_tiled_z)
    elif triton:
        low, mass = _tiled_z(sp.execute())
    else:
        state = sp.execute()
        probs = state.abs().square()
        mass = probs.reshape(len(state), -1).sum(1)
        low = []
        for i in range(sp.local):
            a, b = probs.unbind(i + 1)
            low.append((a - b).reshape(len(state), -1).sum(1))
        low = torch.stack(low, 1) if low else None
    # Reassemble rank and local measurements before restoring logical order.
    z = low
    if sp.k:
        high = torch.stack([mass * (1 - 2 * sp.link.bit(w)) for w in range(sp.k)], 1)
        z = high if low is None else torch.cat((high, low), 1)
    if sp.swaps:
        z = z[:, [sp.order.index(w) for w in range(sp.n)]]
    return z, mass


def expval(q, wires, observables):
    from ..operator import PauliZ
    if len(wires) != len(observables):
        raise ValueError("Need one observable per wire")
    for w, obs in zip(wires, observables):
        for rotation in obs.diagonalizing_gates():
            rotation(q, wires=w)
    z, mass = _marginals(q)
    if all(isinstance(obs, PauliZ) for obs in observables):
        values = z[:, wires]
    else:
        values = []
        for w, obs in zip(wires, observables):
            a, b = obs.eigvals.real.to(z.device)
            values.append(((a + b) * mass + (a - b) * z[:, w]) * 0.5)
        values = torch.stack(values, 1)
    return Sum.apply(values, True)


def copy_device(q):
    # Materialize canonical *local* data only. A clone has its own wire map.
    new = type(q)(q.n_wires, bsz=q.bsz, device=q.device, distributed=True)
    new._tq_triton_overrides = q._tq_triton_overrides
    setattr(new, q._tq_buffer_name, getattr(q, q._tq_buffer_name).clone())
    return new


def joint(q, observable):
    from ..operator import op_name_dict
    obs = observable.upper()
    if len(obs) != q.n_wires or not set(obs) <= set("IXYZ"):
        raise ValueError("Expected one Pauli symbol per wire")
    if "X" in obs or "Y" in obs:
        q = copy_device(q)
        for i, letter in enumerate(obs):
            for rot in op_name_dict[letter.lower()]().diagonalizing_gates():
                rot(q, wires=i)
    sp = q._sp
    if sp.density:
        probs, start = _diagonal(q)
        ids = torch.arange(start, start + probs.size(1), device=probs.device)
        parity = torch.zeros_like(ids)
        for i, letter in enumerate(obs):
            if letter != "I":
                parity ^= (ids >> (q.n_wires - 1 - i)) & 1
        return Sum.apply((probs * (1 - 2 * parity)).sum(1), True)
    # Reduce the current layout, including the signs of rank bits. There is
    # no need to restore the original ordering or allocate an integer per basis state.
    value = (q.states if not sp.k else sp.execute()).abs().square()
    for w in reversed(sp.order[sp.k:]):
        a, b = value.unbind(-1)
        value = a + b if obs[w] == "I" else a - b
    for i, w in enumerate(sp.order[:sp.k]):
        if obs[w] != "I" and sp.link.bit(i):
            value = -value
    return Sum.apply(value, True) if sp.k else value


@torch.no_grad()
def measure(q, shots):
    """Sample rank then conditional index. No state vector or dense histogram gather."""
    link = q._sp.link
    if q._sp.density:
        probs, start = _diagonal(q)
        probs = probs.clamp_min(0)
    else:
        probs = q.get_states_1d().abs().square()
        start = link.rank * probs.size(1)
    mass = probs.sum(1).contiguous()
    if link.size > 1:
        parts = [torch.empty_like(mass) for _ in range(link.size)]
        dist.all_gather(parts, mass)
    else:
        parts = [mass]
    owners = torch.empty((q.bsz, shots), device=mass.device, dtype=torch.long)
    # Each rank consumes one seed, independent of its conditional shot count.
    seed = int(torch.randint(1 << 30, (1,), device="cpu"))
    generator = torch.Generator(device=mass.device).manual_seed(seed + 1 + link.rank)
    if link.rank == 0:
        owners.copy_(torch.multinomial(torch.stack(parts, 1).cpu(), shots, replacement=True,
                                      generator=torch.Generator().manual_seed(seed)))
    if link.size > 1:
        dist.broadcast(owners, src=0)
    draws = torch.zeros_like(owners)
    for i in range(q.bsz):
        mine = owners[i] == link.rank
        count = int(mine.sum())
        if count:
            # searchsorted works beyond the multinomial category limit.
            cdf = probs[i].cumsum(0)
            r = torch.rand(count, device=mass.device, generator=generator) * cdf[-1]
            draws[i, mine] = torch.searchsorted(cdf, r, right=True).clamp_max(len(cdf) - 1) + start
    if link.size > 1:
        dist.all_reduce(draws)
    result = []
    for row in draws.cpu().tolist():
        hist = Counter(row)
        # Keep the legacy zero-count entries for small circuits only.
        keys = range(1 << q.n_wires) if q.n_wires <= 16 else sorted(hist)
        result.append(OrderedDict((format(i, f"0{q.n_wires}b"), hist[i]) for i in keys))
    return result
