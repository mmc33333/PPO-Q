"""R, CU and two-wire excitations as rotations of amplitude pairs.

The wire order determines which amplitude is first. A pair is (0,1) for R,
(10,11) for CU, (00,11) for XX-YY and (01,10) for XX+YY/SingleExcitation.
No dense matrices or full-sized index tensors are needed.
"""

import torch
from torch.autograd.function import once_differentiable

from . import triton_tier2_gates as tier2
from .triton_gate_registry import register_triton_gate
from .triton_gates_euler import _angles
from .triton_kernels import _packed, triton
from .triton_reduction import finish_gradient, gradient_buffer

if triton is not None:
    import triton.language as tl

    from .triton_gate_pairs import (
        _density_indices, _load_tile, _store_tile, _transpose_pairs,
    )
    from .triton_gates_euler import (
        _adjoint, _apply_pair, _coefficients, _conjugate, _derivatives, _tile_derivatives,
    )
    from .triton_kernels import _pair_indices
    from .triton_reduction import write_gradient
    from .triton_tier2_gates import _load_pair, _store_pair

    @triton.jit
    def _rotation(p, sign, first, last, OP: tl.constexpr):
        # Represent the active block as P(b) RY(theta) P(a), in addition
        # to the controlled global phase exp(i gamma) for CU.
        if OP == "cu":
            return _coefficients(p, first, last, sign, "u3", 1.)
        else:
            half = 0.5 * sign * tl.load(p)
            if OP == "singleexcitation":
                return 1., 0., tl.cos(half), tl.sin(half), 1., 0.
            else:
                # a = pi/2 +/- beta and b = -a, evaluated without adding pi/2.
                beta = tl.load(p + 1)
                ca = -tl.sin(beta) if OP == "xxplusyy" else tl.sin(beta)
                sa = tl.cos(beta)
                return ca, sa, tl.cos(half), tl.sin(half), ca, -sa

    @triton.jit
    def _phase_pair(x, c, s):
        return (c * x[0] - s * x[1], c * x[1] + s * x[0],
                c * x[2] - s * x[3], c * x[3] + s * x[2])

    @triton.jit
    def _gamma_gradient(x, dx):
        # Re <dx, i x> on the controlled subspace.
        return (dx[1] * x[0] - dx[0] * x[1]) + (dx[3] * x[2] - dx[2] * x[3])

    @triton.jit
    def _reduce(dp, grads, sign, first, last, pstride, OP: tl.constexpr,
                WIDTH: tl.constexpr, PARTIALS: tl.constexpr):
        write_gradient(dp, sign * tl.sum(grads[1], 0), pstride, PARTIALS, WIDTH)
        if OP == "cu":
            write_gradient(dp + first, sign * tl.sum(grads[0], 0), pstride, PARTIALS, WIDTH)
            write_gradient(dp + last, sign * tl.sum(grads[2], 0), pstride, PARTIALS, WIDTH)
        elif WIDTH == 2:
            # Inverting R or XX+/-YY only negates theta. The outer angles
            # remain opposite and contribute with opposite signs to beta.
            db = grads[0] - grads[2] if OP == "xxplusyy" else grads[2] - grads[0]
            write_gradient(dp, tl.sum(db, 0), pstride, PARTIALS, WIDTH, 1)

    @triton.jit(do_not_specialize=["count", "stride", "pstride", "first", "last", "ctrl", "tgt", "n"])
    def _rotation_kernel(src, out, angles, saved, dp, count, stride, pstride, first, last,
                         ctrl, tgt, n, sign, OP: tl.constexpr, WIDTH: tl.constexpr,
                         DENSITY: tl.constexpr, BACKWARD: tl.constexpr,
                         WRITE_STATE: tl.constexpr, BLOCK: tl.constexpr, PARTIALS: tl.constexpr):
        group = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        valid = group < count
        p = angles + tl.program_id(1) * pstride
        t = _rotation(p, sign, first, last, OP)
        action = _adjoint(t) if BACKWARD else t
        if OP == "cu":
            gamma = sign * tl.load(p + 3)
            cg = tl.cos(gamma)
            sg = -tl.sin(gamma) if BACKWARD else tl.sin(gamma)

        # For an excitation, toggle the second wire along with the first.
        # The second bit at the start of each pair selects the parity sector.
        controlled: tl.constexpr = OP != "r"
        parity: tl.constexpr = 0 if OP == "xxminyy" else 1
        if DENSITY:
            idx = _density_indices(group, stride, tgt, n)
            if OP != "r" and OP != "cu":
                kxor = 1 << ctrl
                bxor = 1 << (ctrl - n)
                idx = (idx[0], idx[1] ^ bxor, idx[2] ^ kxor, idx[3] ^ kxor ^ bxor)
            ket = ((idx[0] >> ctrl) & 1) == parity
            bra = ((idx[0] >> (ctrl - n)) & 1) == parity
            a, b = _load_tile(src, idx, valid)
            c, d = _transpose_pairs(_apply_pair(a, action, ket, "u3", controlled),
                                    _apply_pair(b, action, ket, "u3", controlled))
            other = _conjugate(action)
            y, z = _transpose_pairs(_apply_pair(c, other, bra, "u3", controlled),
                                    _apply_pair(d, other, bra, "u3", controlled))
            if OP == "cu":
                # The phases cancel exactly on diagonal control blocks.
                phase_sign = ket.to(tl.float32) - bra.to(tl.float32)
                co = tl.where(ket != bra, cg, 1.)
                y = _phase_pair(y, co, phase_sign * sg)
                z = _phase_pair(z, co, phase_sign * sg)
            if WRITE_STATE:
                _store_tile(out, idx, valid, y, z)
            if BACKWARD:
                x0, x1 = _load_tile(saved, idx, valid)
                grads = _tile_derivatives(x0, x1, y, z, t, ket, bra, "u3", controlled)
                _reduce(dp, grads, sign, first, last, pstride, OP, WIDTH, PARTIALS)
                if OP == "cu":
                    dg = phase_sign * (_gamma_gradient(x0, y) + _gamma_gradient(x1, z))
                    write_gradient(dp, sign * tl.sum(dg, 0), pstride, PARTIALS, WIDTH, 3)
        else:
            i, j = _pair_indices(group, stride, tgt)
            if OP != "r" and OP != "cu":
                j = j ^ (1 << ctrl)
            active = ((i >> ctrl) & 1) == parity
            y = _apply_pair(_load_pair(src, i, j, valid), action, active, "u3", controlled)
            if OP == "cu":
                y = _phase_pair(y, tl.where(active, cg, 1.), tl.where(active, sg, 0.))
            if WRITE_STATE:
                _store_pair(out, i, j, valid, y)
            if BACKWARD:
                x = _load_pair(saved, i, j, valid)
                grads = _derivatives(x, y, t, active, "u3", controlled)
                _reduce(dp, grads, sign, first, last, pstride, OP, WIDTH, PARTIALS)
                if OP == "cu":
                    dg = tl.where(active, _gamma_gradient(x, y), 0.)
                    write_gradient(dp, sign * tl.sum(dg, 0), pstride, PARTIALS, WIDTH, 3)


def _run(src, params, bits, op, n, inverse, *, saved=None, need_state=True):
    src = _packed(src)
    out = torch.empty_like(src) if need_state else None
    width = params.shape[1]
    pstride = 0 if len(params) == 1 else width
    ctrl, tgt = bits if op == "cu" else (bits[-1], bits[0])
    # Inverting CU reverses and negates the outer phases of its U3 block.
    first, last = (1, 2) if inverse else (2, 1)
    args = (pstride, first, last, ctrl, tgt, n, -1.0 if inverse else 1.0)
    divisor = 4 if n else 2
    backward = saved is not None
    dp, partials = None, False
    if backward:
        dp, partials = gradient_buffer(params, tier2._gradient_grid(src, divisor), pstride != 0)
    ptrs = (params, torch.view_as_real(saved) if backward else None, dp)
    tier2._launch(_rotation_kernel, src, out if need_state else src, divisor, ptrs, args,
                  OP=op, WIDTH=width, DENSITY=bool(n), BACKWARD=backward,
                  WRITE_STATE=need_state, PARTIALS=partials)
    return out, finish_gradient(dp, params, partials)


class _ApplyRotation(torch.autograd.Function):
    @staticmethod
    def forward(ctx, state, params, bits, op, n, inverse):
        state = _packed(state)
        if ctx.needs_input_grad[1]:
            ctx.save_for_backward(params, state)
        else:
            ctx.save_for_backward(params)
        ctx.bits, ctx.op, ctx.n, ctx.inverse = bits, op, n, inverse
        return _run(state, params, bits, op, n, inverse)[0]

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        params, *saved = ctx.saved_tensors
        if saved:
            dx, dp = _run(grad, params, ctx.bits, ctx.op, ctx.n, ctx.inverse,
                          saved=saved[0], need_state=ctx.needs_input_grad[0])
        else:
            dx, dp = _run(grad, params, ctx.bits, ctx.op, ctx.n, not ctx.inverse)
        return dx, dp, None, None, None, None


_PARAM_WIDTHS = {"r": 2, "cu": 4, "singleexcitation": 1, "xxplusyy": 2, "xxminyy": 2}


def _prepare_state_gate(name, bits):
    """Preserve local wire order, including CU control and target, across calls."""
    width = _PARAM_WIDTHS[name]

    def run(state, params, inverse):
        return _ApplyRotation.apply(state, _angles(params, state, width), bits, name, 0, inverse)

    return run


def _register(name, arity):
    width = _PARAM_WIDTHS[name]

    def eligible(tensor, density, wires, params):
        check = tier2.can_use_triton_tier2_density if density else tier2.can_use_triton_tier2_state
        return check(tensor, wires) and tier2.can_use_triton_tier2_angles(params, tensor, width)

    def apply(state, wires, params, inverse):
        return _ApplyRotation.apply(state, _angles(params, state, width), tier2._bits(state, wires),
                                    name, 0, inverse)

    def apply_density(rho, wires, params, inverse):
        return _ApplyRotation.apply(rho, _angles(params, rho, width), tier2._bits(rho, wires),
                                    name, (rho.ndim - 1) // 2, inverse)

    def backward(state, params, grad, wires, inverse, need_state_grad):
        if grad.shape != state.shape or grad.device != state.device or grad.dtype != state.dtype:
            raise ValueError("grad_out must match the input state")
        dx, dp = _run(grad, _angles(params, state, width), tier2._bits(state, wires), name,
                      0, inverse, saved=_packed(state), need_state=need_state_grad)
        return dx, dp.reshape_as(params).to(params)

    register_triton_gate(name, arity=arity, requires_params=True, check_eligible=eligible,
                         apply_state=apply, apply_density=apply_density, bwd_direct=backward)


_register("r", 1)
_register("cu", 2)
_register("singleexcitation", 2)
_register("xxplusyy", 2)
_register("xxminyy", 2)
