"""Matrix-free SHadamard, DCX, ECR, RCCX, RC3X and C3SX on local amplitudes."""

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
    from .triton_gates_fixed import _mix
    from .triton_kernels import _pair_indices
    from .triton_tier2_gates import _gather, _load_pair, _rotate, _store_pair

    @triton.jit
    def _dcx_source(idx, first, second):
        # Output |a,b> reads input |a XOR b,a>. Swapping the wires inverts DCX.
        idx = idx ^ (((idx >> second) & 1) << first)
        return idx ^ (((idx >> first) & 1) << second)

    @triton.jit(do_not_specialize=["count", "stride", "first", "second", "n"])
    def _dcx_kernel(state, out, count, stride, first, second, n,
                    DENSITY: tl.constexpr, BLOCK: tl.constexpr):
        amp = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        src = _dcx_source(amp, first, second)
        if DENSITY:
            src = _dcx_source(src, first - n, second - n)
        _gather(state, out, src, amp, amp < count, stride)

    @triton.jit
    def _sparse_pair(x, idx, prefix, ctrl, sign, OP: tl.constexpr,
                     BRA: tl.constexpr, SCALE: tl.constexpr):
        # Prefix comprises the controls preceding the last control bit.
        # The density bra uses the elementwise conjugate of the same gate.
        ar, ai, br, bi = x
        active = (idx & prefix) == prefix
        high = (idx & ctrl) != 0
        if OP == "shadamard":
            # Real rotation by pi/8 in this repository's convention.
            return _rotate(x, 0.9238795325112867, sign * 0.3826834323650898, 1)
        elif OP == "c3sx":
            return _mix(x, active & high, -sign if BRA else sign, "csx", SCALE)
        elif OP == "ecr":
            # Hermitian. The input pair has already had its first bit flipped.
            s = tl.where(high, -1.0, 1.0)
            if BRA:
                s = -s
            return ((ar - s * bi) * SCALE, (ai + s * br) * SCALE,
                    (br - s * ai) * SCALE, (bi + s * ar) * SCALE)
        elif OP == "rccx":
            # 10 -> Z, 11 -> Y. Dropping the Z block loses a relative phase.
            y = (-bi, br, ai, -ar) if BRA else (bi, -br, -ai, ar)
            z = (ar, ai, -br, -bi)
            return _select_pair(active, _select_pair(high, y, z), x)
        else:
            # RC3X: 110 -> iZ, 111 -> iY. Both blocks are anti-Hermitian.
            s = -sign if BRA else sign
            iz = (-s * ai, s * ar, s * bi, -s * br)
            iy = (sign * br, sign * bi, -sign * ar, -sign * ai)
            return _select_pair(active, _select_pair(high, iy, iz), x)

    @triton.jit(do_not_specialize=["count", "stride", "prefix", "ctrl", "tgt", "n"])
    def _sparse_kernel(state, out, count, stride, prefix, ctrl, tgt, n, sign,
                       OP: tl.constexpr, DENSITY: tl.constexpr, SCALE: tl.constexpr,
                       BLOCK: tl.constexpr):
        group = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        valid = group < count
        if DENSITY:
            i, j, k, m = _density_indices(group, stride, tgt, n)
            flip = (ctrl | (ctrl >> n)) if OP == "ecr" else 0
            a, b = _load_tile(state, (i ^ flip, j ^ flip, k ^ flip, m ^ flip), valid)
            c, d = _transpose_pairs(
                _sparse_pair(a, i, prefix, ctrl, sign, OP, False, SCALE),
                _sparse_pair(b, i, prefix, ctrl, sign, OP, False, SCALE))
            y, z = _transpose_pairs(
                _sparse_pair(c, i, prefix >> n, ctrl >> n, sign, OP, True, SCALE),
                _sparse_pair(d, i, prefix >> n, ctrl >> n, sign, OP, True, SCALE))
            _store_tile(out, (i, j, k, m), valid, y, z)
        else:
            i, j = _pair_indices(group, stride, tgt)
            flip = ctrl if OP == "ecr" else 0
            x = _load_pair(state, i ^ flip, j ^ flip, valid)
            y = _sparse_pair(x, i, prefix, ctrl, sign, OP, False, SCALE)
            _store_pair(out, i, j, valid, y)


def _sparse_layout(op, bits):
    if op == "dcx":
        return bits
    prefix = sum(1 << bit for bit in bits[:-2])
    ctrl = 1 << bits[-2] if len(bits) >= 2 else 0
    return prefix, ctrl, bits[-1]


def _apply(state, layout, op, n, inverse):
    state = _packed(state)
    out = torch.empty_like(state)
    if op == "dcx":
        first, second = layout
        if inverse:
            first, second = second, first
        tier2._launch(_dcx_kernel, state, out, 1, (), (first, second, n), DENSITY=bool(n))
    else:
        args = (*layout, n, -1.0 if inverse else 1.0)
        tier2._launch(_sparse_kernel, state, out, 4 if n else 2, (), args,
                      OP=op, DENSITY=bool(n), SCALE=INV_SQRT2)
    return out


class _ApplySparse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, state, layout, op, n, inverse):
        ctx.layout, ctx.op, ctx.n, ctx.inverse = layout, op, n, inverse
        return _apply(state, layout, op, n, inverse)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        dx = _apply(grad, ctx.layout, ctx.op, ctx.n, not ctx.inverse)
        return dx, None, None, None, None


def _eligible(tensor, is_density, wires, params):
    check = tier2.can_use_triton_tier2_density if is_density else tier2.can_use_triton_tier2_state
    return check(tensor, wires)


def _prepare_state_gate(name, bits):
    layout = _sparse_layout(name, bits)

    def run(state, params, inverse):
        return _ApplySparse.apply(state, layout, name, 0, inverse)

    return run


def _register(name, arity, aliases=()):
    def apply_state(state, wires, params, inverse):
        layout = _sparse_layout(name, tier2._bits(state, wires))
        return _ApplySparse.apply(state, layout, name, 0, inverse)

    def apply_density(rho, wires, params, inverse):
        n = (rho.ndim - 1) // 2
        layout = _sparse_layout(name, tier2._bits(rho, wires))
        return _ApplySparse.apply(rho, layout, name, n, inverse)

    register_triton_gate(name, aliases=aliases, arity=arity, requires_params=False,
                         check_eligible=_eligible, apply_state=apply_state, apply_density=apply_density)


_register("shadamard", 1, ("sh",))
_register("dcx", 2)
_register("ecr", 2, ("echoedcrossresonance",))
_register("rccx", 3)
_register("rc3x", 4)
_register("c3sx", 4)
