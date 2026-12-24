"""Specialized CH, CSX, iSWAP, sqrt(SWAP), C3X and C4X gates."""

import torch
from torch.autograd.function import once_differentiable

from ..macro import INV_SQRT2
from . import triton_tier2_gates as tier2
from .triton_gate_registry import register_triton_gate
from .triton_kernels import _packed, triton

if triton is not None:
    import triton.language as tl

    from .triton_gate_pairs import (
        _density_indices, _load_tile, _select_pair, _store_tile, _transpose_pairs,
    )
    from .triton_kernels import _pair_indices
    from .triton_tier2_gates import _gather, _load_pair, _store_pair

    @triton.jit(do_not_specialize=["count", "stride", "controls", "tgt", "n"])
    def _mcx_kernel(state, out, count, stride, controls, tgt, n,
                    DENSITY: tl.constexpr, BLOCK: tl.constexpr):
        amp = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        src = amp ^ tl.where((amp & controls) == controls, 1 << tgt, 0)
        if DENSITY:
            bra = controls >> n
            src = src ^ tl.where((amp & bra) == bra, 1 << (tgt - n), 0)
        _gather(state, out, src, amp, amp < count, stride)

    @triton.jit
    def _mix(x, active, sign, OP: tl.constexpr, SCALE: tl.constexpr):
        ar, ai, br, bi = x
        if OP == "chadamard":
            y = ((ar + br) * SCALE, (ai + bi) * SCALE,
                 (ar - br) * SCALE, (ai - bi) * SCALE)
        elif OP == "iswap":
            y = (-sign * bi, sign * br, -sign * ai, sign * ar)
        else:
            # Both CSX and sqrt(SWAP) apply (a+b +/- i*(a-b))/2 on their active pair.
            sr, si = ar + br, ai + bi
            dr, di = sign * (ar - br), sign * (ai - bi)
            y = ((sr - di) * 0.5, (si + dr) * 0.5,
                 (sr + di) * 0.5, (si - dr) * 0.5)
        return _select_pair(active, y, x)

    @triton.jit(do_not_specialize=["count", "stride", "ctrl", "tgt", "n"])
    def _fixed_pair_kernel(state, out, count, stride, ctrl, tgt, n, sign,
                           OP: tl.constexpr, DENSITY: tl.constexpr, SCALE: tl.constexpr,
                           BLOCK: tl.constexpr):
        group = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        valid = group < count
        # A swap couples |10> and |01>. Pair the unused |00>, |11> entries too
        # so each output has exactly one writer, even on the identity subspace.
        if DENSITY:
            i, j, k, m = _density_indices(group, stride, tgt, n)
            if OP == "sswap" or OP == "iswap":
                j = j ^ (1 << (ctrl - n))
                k = k ^ (1 << ctrl)
                m = m ^ (1 << ctrl) ^ (1 << (ctrl - n))
            idx = (i, j, k, m)
            ket = ((i >> ctrl) & 1) != 0
            bra = ((i >> (ctrl - n)) & 1) != 0
            a, b = _load_tile(state, idx, valid)
            c, d = _transpose_pairs(_mix(a, ket, sign, OP, SCALE),
                                    _mix(b, ket, sign, OP, SCALE))
            y, z = _transpose_pairs(_mix(c, bra, -sign, OP, SCALE),
                                    _mix(d, bra, -sign, OP, SCALE))
            _store_tile(out, idx, valid, y, z)
        else:
            i, j = _pair_indices(group, stride, tgt)
            if OP == "sswap" or OP == "iswap":
                j = j ^ (1 << ctrl)
            active = ((i >> ctrl) & 1) != 0
            x = _load_pair(state, i, j, valid)
            _store_pair(out, i, j, valid, _mix(x, active, sign, OP, SCALE))


def _fixed_layout(op, bits):
    if op in ("c3x", "c4x"):
        return sum(1 << bit for bit in bits[:-1]), bits[-1]
    # For symmetric swaps insert the higher bit in _pair_indices for adjacent reads.
    if op in ("iswap", "sswap") and bits[0] > bits[1]:
        return bits[::-1]
    return bits


def _fixed(state, layout, op, n, inverse):
    state = _packed(state)
    out = torch.empty_like(state)
    if op in ("c3x", "c4x"):
        tier2._launch(_mcx_kernel, state, out, 1, (), (*layout, n), DENSITY=bool(n))
    else:
        args = (*layout, n, -1.0 if inverse else 1.0)
        tier2._launch(_fixed_pair_kernel, state, out, 4 if n else 2, (), args,
                      OP=op, DENSITY=bool(n), SCALE=INV_SQRT2)
    return out


class _ApplyFixed(torch.autograd.Function):
    @staticmethod
    def forward(ctx, state, layout, op, n, inverse):
        ctx.layout, ctx.op, ctx.n, ctx.inverse = layout, op, n, inverse
        return _fixed(state, layout, op, n, inverse)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        dx = _fixed(grad, ctx.layout, ctx.op, ctx.n, not ctx.inverse)
        return dx, None, None, None, None


def _eligible(tensor, is_density, wires, params):
    check = tier2.can_use_triton_tier2_density if is_density else tier2.can_use_triton_tier2_state
    return check(tensor, wires)


def _prepare_state_gate(name, bits):
    layout = _fixed_layout(name, bits)

    def run(state, params, inverse):
        return _ApplyFixed.apply(state, layout, name, 0, inverse)

    return run


def _register(name, arity, aliases=()):
    def apply(state, wires, params, inverse):
        layout = _fixed_layout(name, tier2._bits(state, wires))
        return _ApplyFixed.apply(state, layout, name, 0, inverse)

    def apply_density(rho, wires, params, inverse):
        n = (rho.ndim - 1) // 2
        layout = _fixed_layout(name, tier2._bits(rho, wires))
        return _ApplyFixed.apply(rho, layout, name, n, inverse)

    register_triton_gate(name, aliases=aliases, arity=arity, requires_params=False,
                         check_eligible=_eligible, apply_state=apply, apply_density=apply_density)


_register("chadamard", 2, ("ch",))
_register("csx", 2)
_register("iswap", 2)
_register("sswap", 2)
_register("c3x", 4)
_register("c4x", 5)
