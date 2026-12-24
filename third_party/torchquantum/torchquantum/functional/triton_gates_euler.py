"""U2, U3, Rot and their controlled versions, without materializing gate matrices."""

import torch
from torch.autograd.function import once_differentiable

from ..macro import INV_SQRT2
from . import triton_tier2_gates as tier2
from .triton_gate_registry import register_triton_gate
from .triton_kernels import _packed, triton
from .triton_reduction import finish_gradient, gradient_buffer

if triton is not None:
    import triton.language as tl

    from .triton_gate_pairs import (
        _density_indices, _load_tile, _select_pair, _store_tile, _transpose_pairs,
    )
    from .triton_kernels import _pair_indices
    from .triton_reduction import write_gradient
    from .triton_tier2_gates import _generator_grad, _load_pair, _rotate, _store_pair

    @triton.jit
    def _coefficients(p, first, last, sign, OP: tl.constexpr, SCALE: tl.constexpr):
        # In application order: P(lambda), RY(theta), P(phi), or RZ(phi),
        # RY(theta), RZ(omega). The caller swaps the outer indices for U^H.
        factor = 0.5 * sign if OP == "rot" else sign
        a = factor * tl.load(p + first)
        b = factor * tl.load(p + last)
        if OP == "u2":
            cy, sy = SCALE, sign * SCALE
        else:
            theta = tl.load(p + 1) if OP == "rot" else tl.load(p)
            half = 0.5 * sign * theta
            cy, sy = tl.cos(half), tl.sin(half)
        return tl.cos(a), tl.sin(a), cy, sy, tl.cos(b), tl.sin(b)

    @triton.jit
    def _conjugate(t):
        # RY is real. Only the two phases change on the bra side.
        return t[0], -t[1], t[2], t[3], t[4], -t[5]

    @triton.jit
    def _adjoint(t):
        return t[4], -t[5], t[2], -t[3], t[0], -t[1]

    @triton.jit
    def _phase(x, c, s, OP: tl.constexpr):
        if OP == "rot":
            return _rotate(x, c, s, 2)
        else:
            return x[0], x[1], c * x[2] - s * x[3], c * x[3] + s * x[2]

    @triton.jit
    def _phase_grad(g, x, OP: tl.constexpr):
        if OP == "rot":
            return _generator_grad(g, x, 2)
        else:
            # P(a) = diag(1, exp(ia)); its global phase matters under control.
            return g[3] * x[2] - g[2] * x[3]

    @triton.jit
    def _apply_pair(x, t, active, OP: tl.constexpr, CONTROLLED: tl.constexpr):
        v = _phase(x, t[0], t[1], OP)
        w = _rotate(v, t[2], t[3], 1)
        y = _phase(w, t[4], t[5], OP)
        if CONTROLLED:
            return _select_pair(active, y, x)
        else:
            return y

    @triton.jit
    def _derivatives(x, dx, t, active, OP: tl.constexpr, CONTROLLED: tl.constexpr):
        # For a unitary V, <g,dV x> = <V^H g, V^H dV x> (real inner product).
        # Move x and dx through the same prefix to evaluate each local generator.
        da = _phase_grad(dx, x, OP)
        v = _phase(x, t[0], t[1], OP)
        dv = _phase(dx, t[0], t[1], OP)
        dy = _generator_grad(dv, v, 1)
        w = _rotate(v, t[2], t[3], 1)
        dw = _rotate(dv, t[2], t[3], 1)
        db = _phase_grad(dw, w, OP)
        if CONTROLLED:
            return tl.where(active, da, 0.), tl.where(active, dy, 0.), tl.where(active, db, 0.)
        else:
            return da, dy, db

    @triton.jit
    def _tile_derivatives(x0, x1, dx0, dx1, t, ket, bra, OP: tl.constexpr,
                          CONTROLLED: tl.constexpr):
        # (U x U^H) has generator contributions on both axes. Once dx is
        # known, each can be evaluated on the original tile independently.
        a = _derivatives(x0, dx0, t, ket, OP, CONTROLLED)
        b = _derivatives(x1, dx1, t, ket, OP, CONTROLLED)
        r0, r1 = _transpose_pairs(x0, x1)
        dr0, dr1 = _transpose_pairs(dx0, dx1)
        c = _derivatives(r0, dr0, _conjugate(t), bra, OP, CONTROLLED)
        d = _derivatives(r1, dr1, _conjugate(t), bra, OP, CONTROLLED)
        return ((a[0] + b[0]) - (c[0] + d[0]),
                (a[1] + b[1]) + (c[1] + d[1]),
                (a[2] + b[2]) - (c[2] + d[2]))

    @triton.jit
    def _accumulate_angles(dp, grads, sign, first, last, pstride, OP: tl.constexpr,
                           PARTIALS: tl.constexpr):
        # One packed row per program on the partials path. Inverse gates swap
        # the outer phase slots. U2 has no middle angle or padding slot.
        width: tl.constexpr = 2 if OP == "u2" else 3
        write_gradient(dp + first, sign * tl.sum(grads[0], 0), pstride, PARTIALS, width)
        if OP == "rot":
            write_gradient(dp + 1, sign * tl.sum(grads[1], 0), pstride, PARTIALS, width)
        elif OP == "u3":
            write_gradient(dp, sign * tl.sum(grads[1], 0), pstride, PARTIALS, width)
        write_gradient(dp + last, sign * tl.sum(grads[2], 0), pstride, PARTIALS, width)

    @triton.jit(do_not_specialize=["count", "stride", "pstride", "first", "last", "ctrl", "tgt", "n"])
    def _euler_kernel(src, out, angles, saved, dp, count, stride, pstride,
                      first, last, ctrl, tgt, n, sign, OP: tl.constexpr,
                      CONTROLLED: tl.constexpr, DENSITY: tl.constexpr,
                      BACKWARD: tl.constexpr, WRITE_STATE: tl.constexpr,
                      SCALE: tl.constexpr, BLOCK: tl.constexpr, PARTIALS: tl.constexpr = False):
        group = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        valid = group < count
        row = tl.program_id(1) * pstride
        t = _coefficients(angles + row, first, last, sign, OP, SCALE)
        action = _adjoint(t) if BACKWARD else t
        if DENSITY:
            idx = _density_indices(group, stride, tgt, n)
            ket = ((idx[0] >> ctrl) & 1) != 0
            bra = ((idx[0] >> (ctrl - n)) & 1) != 0
            a, b = _load_tile(src, idx, valid)
            c, d = _transpose_pairs(_apply_pair(a, action, ket, OP, CONTROLLED),
                                    _apply_pair(b, action, ket, OP, CONTROLLED))
            other = _conjugate(action)
            y, z = _transpose_pairs(_apply_pair(c, other, bra, OP, CONTROLLED),
                                    _apply_pair(d, other, bra, OP, CONTROLLED))
            if WRITE_STATE:
                _store_tile(out, idx, valid, y, z)
            if BACKWARD:
                x0, x1 = _load_tile(saved, idx, valid)
                grads = _tile_derivatives(x0, x1, y, z, t, ket, bra, OP, CONTROLLED)
                _accumulate_angles(dp, grads, sign, first, last, pstride, OP, PARTIALS)
        else:
            i, j = _pair_indices(group, stride, tgt)
            active = ((i >> ctrl) & 1) != 0
            y = _apply_pair(_load_pair(src, i, j, valid), action, active, OP, CONTROLLED)
            if WRITE_STATE:
                _store_pair(out, i, j, valid, y)
            if BACKWARD:
                x = _load_pair(saved, i, j, valid)
                grads = _derivatives(x, y, t, active, OP, CONTROLLED)
                _accumulate_angles(dp, grads, sign, first, last, pstride, OP, PARTIALS)


# (number of angles, index of first phase, index of last phase) in forward order.
_LAYOUT = {"u2": (2, 1, 0), "u3": (3, 2, 1), "rot": (3, 0, 2)}
_OPS = {"u2": "u2", "u3": "u3", "rot": "rot", "cu2": "u2", "cu3": "u3", "crot": "rot"}
_PARAM_WIDTHS = {name: _LAYOUT[op][0] for name, op in _OPS.items()}


def _angles(params, state, width):
    # Convert outside autograd.Function so views and CPU parameter gradients work.
    return _packed(params.reshape(-1, width).to(device=state.device, dtype=torch.float32))


def _run(src, params, bits, op, n, inverse, *, saved=None, need_state=True):
    src = _packed(src)
    out = torch.empty_like(src) if need_state else None
    width, first, last = _LAYOUT[op]
    if inverse:
        first, last = last, first
    stride = 0 if len(params) == 1 else width
    args = (stride, first, last, bits[0], bits[-1], n, -1.0 if inverse else 1.0)
    backward = saved is not None
    divisor = 4 if n else 2
    dp, partials = None, False
    if backward:
        dp, partials = gradient_buffer(params, tier2._gradient_grid(src, divisor), stride != 0)
    ptrs = (params, torch.view_as_real(saved) if backward else None, dp)
    tier2._launch(_euler_kernel, src, out if need_state else src, divisor, ptrs, args,
                  OP=op, CONTROLLED=len(bits) == 2, DENSITY=bool(n), BACKWARD=backward,
                  WRITE_STATE=need_state, SCALE=INV_SQRT2, PARTIALS=partials)
    return out, finish_gradient(dp, params, partials)


class _ApplyEuler(torch.autograd.Function):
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


def _prepare_state_gate(name, bits):
    """Bind the Euler layout and local bits, packing the current angles on every call."""
    op, width = _OPS[name], _PARAM_WIDTHS[name]

    def run(state, params, inverse):
        return _ApplyEuler.apply(state, _angles(params, state, width), bits, op, 0, inverse)

    return run


def _register(name, arity, aliases=()):
    op, width = _OPS[name], _PARAM_WIDTHS[name]

    def eligible(tensor, density, wires, params):
        check = tier2.can_use_triton_tier2_density if density else tier2.can_use_triton_tier2_state
        return check(tensor, wires) and tier2.can_use_triton_tier2_angles(params, tensor, width)

    def apply(state, wires, params, inverse):
        return _ApplyEuler.apply(state, _angles(params, state, width), tier2._bits(state, wires),
                                 op, 0, inverse)

    def apply_density(rho, wires, params, inverse):
        return _ApplyEuler.apply(rho, _angles(params, rho, width), tier2._bits(rho, wires),
                                 op, (rho.ndim - 1) // 2, inverse)

    def backward(state, params, grad, wires, inverse, need_state_grad):
        if grad.shape != state.shape or grad.device != state.device or grad.dtype != state.dtype:
            raise ValueError("grad_out must match the input state")
        dx, dp = _run(grad, _angles(params, state, width), tier2._bits(state, wires),
                      op, 0, inverse, saved=_packed(state), need_state=need_state_grad)
        return dx, dp.reshape_as(params).to(params)

    register_triton_gate(name, aliases=aliases, arity=arity, requires_params=True,
                         check_eligible=eligible, apply_state=apply, apply_density=apply_density,
                         bwd_direct=backward)


_register("u2", 1)
_register("u3", 1, ("u",))
_register("rot", 1)
_register("cu2", 2)
_register("cu3", 2)
_register("crot", 2)
