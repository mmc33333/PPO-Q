"""Matrix-free multi-controlled permutations and parity phases.

A bit mask describes the affected ket axes. On density matrices the same
mask shifted down by n selects the bra axes, so both sides run in one pass.
"""
import torch
from torch.autograd.function import once_differentiable

from . import triton_tier2_gates as tier2
from .triton_gate_registry import register_triton_gate
from .triton_kernels import _packed, triton
from .triton_reduction import finish_gradient, gradient_buffer

if triton is not None:
    import triton.language as tl

    from .triton_reduction import write_gradient
    from .triton_tier2_gates import _load_complex, _store_complex

    @triton.jit(do_not_specialize=["count", "stride", "controls", "target", "n"])
    def _multi_x(state, out, count, stride, controls, target, n,
                 ON: tl.constexpr, DENSITY: tl.constexpr, BLOCK: tl.constexpr):
        amp = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        base = tl.program_id(1).to(tl.int64) * stride
        active = (amp & controls) == (controls if ON else 0)
        src = amp ^ tl.where(active, target, 0)
        if DENSITY:
            bra = controls >> n
            flip = (amp & bra) == (bra if ON else 0)
            src = src ^ tl.where(flip, target >> n, 0)
        re, im = _load_complex(state, base + src, amp < count)
        _store_complex(out, base + amp, amp < count, re, im)

    @triton.jit
    def _parity(x):
        # At most 30 amplitude bits, independent of the target count.
        x = x ^ (x >> 16)
        x = x ^ (x >> 8)
        x = x ^ (x >> 4)
        x = x ^ (x >> 2)
        return (x ^ (x >> 1)) & 1

    @triton.jit(do_not_specialize=["count", "stride", "step", "mask", "n"])
    def _phase_kernel(src, dst, theta, state, grad_theta, count, stride, step,
                      mask, n, sign, GLOBAL: tl.constexpr, DENSITY: tl.constexpr,
                      BACKWARD: tl.constexpr, STORE_STATE: tl.constexpr,
                      PARTIALS: tl.constexpr, BLOCK: tl.constexpr):
        amp = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        idx = tl.program_id(1).to(tl.int64) * stride + amp
        angle = sign * tl.load(theta + tl.program_id(1) * step)
        # y = exp(i * sign * coeff * theta) * x. Compute sin/cos of one
        # scalar per program and fold the parity into the sine.
        if GLOBAL:
            coeff = 1.0
            c, s = tl.cos(angle), tl.sin(angle)
        elif DENSITY:
            # Difference of ket and bra generators is -1, 0 or 1.
            coeff = (_parity(amp & mask) - _parity(amp & (mask >> n))).to(tl.float32)
            c = tl.where(coeff == 0, 1.0, tl.cos(angle))
            s = coeff * tl.sin(angle)
        else:
            coeff = _parity(amp & mask).to(tl.float32) - 0.5
            c = tl.cos(0.5 * angle)
            s = 2.0 * coeff * tl.sin(0.5 * angle)
        if BACKWARD:
            s = -s
        re, im = _load_complex(src, idx, amp < count)
        yr, yi = c * re - s * im, c * im + s * re
        if STORE_STATE:
            _store_complex(dst, idx, amp < count, yr, yi)
        if BACKWARD:
            # yr + i*yi is the adjoint-rotated cotangent at the input.
            xr, xi = _load_complex(state, idx, amp < count)
            total = sign * tl.sum(coeff * (yi * xr - yr * xi), axis=0)
            write_gradient(grad_theta, total, step, PARTIALS)


def _permute(state, controls, target, n, on):
    state = _packed(state)
    out = torch.empty_like(state)
    tier2._launch(_multi_x, state, out, 1, (), (controls, target, n),
                  ON=on, DENSITY=bool(n))
    return out


class _MultiX(torch.autograd.Function):
    @staticmethod
    def forward(ctx, state, controls, target, n, on):
        ctx.args = controls, target, n, on
        return _permute(state, *ctx.args)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out):
        # Both all-one and all-zero controls yield involutions.
        return _permute(grad_out, *ctx.args), None, None, None, None


def _phase(src, theta, mask, n, sign, *, state=None, need_state=True):
    """Apply the phase or evaluate its VJP when the input state is supplied."""
    src = _packed(src)
    out = torch.empty_like(src) if need_state else None
    batched = theta.numel() > 1
    grad, partials, saved = None, False, None
    if state is not None:
        grad, partials = gradient_buffer(theta, tier2._gradient_grid(src, 1), batched)
        saved = torch.view_as_real(_packed(state))
    tier2._launch(_phase_kernel, src, out if need_state else src, 1,
                  (theta, saved, grad), (int(batched), mask, n, sign),
                  GLOBAL=mask == 0, DENSITY=bool(n), BACKWARD=state is not None,
                  STORE_STATE=need_state, PARTIALS=partials)
    return out, finish_gradient(grad, theta, partials)


class _Phase(torch.autograd.Function):
    @staticmethod
    def forward(ctx, state, theta, mask, n, sign):
        ctx.mask, ctx.n, ctx.sign = mask, n, sign
        if n and not mask:
            # Global phases cancel in U rho U^H. Keep a zero parameter VJP.
            ctx.save_for_backward(theta)
            return state.view_as(state)
        state = _packed(state)
        if theta.requires_grad:
            ctx.save_for_backward(theta, state)
        else:
            ctx.save_for_backward(theta)
        return _phase(state, theta, mask, n, sign)[0]

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out):
        theta, *saved = ctx.saved_tensors
        need_state, need_theta = ctx.needs_input_grad[:2]
        if ctx.n and not ctx.mask:
            dx = grad_out if need_state else None
            dt = torch.zeros_like(theta) if need_theta else None
        elif need_theta:
            dx, dt = _phase(grad_out, theta, ctx.mask, ctx.n, ctx.sign,
                            state=saved[0], need_state=need_state)
        else:
            dx, dt = _phase(grad_out, theta, ctx.mask, ctx.n, -ctx.sign)
        return dx, dt, None, None, None


def _phase_vjp(state, param, grad, wires, inverse, need_state_grad):
    if grad.shape != state.shape or grad.dtype != state.dtype or grad.device != state.device:
        raise ValueError("grad_out must match the input state")
    mask = sum(1 << b for b in tier2._bits(state, wires))
    dx, dt = _phase(grad, tier2._angle(param, state), mask, 0, -1.0 if inverse else 1.0,
                    state=state, need_state=need_state_grad)
    return dx, dt.reshape_as(param).to(param)


def _prepare_state_gate(name, bits):
    """Bind masks for validated pure-state wires, leaving angles and direction live."""
    if name in ("multirz", "globalphase"):
        mask = sum(1 << b for b in bits)

        def phase(state, params, inverse):
            return _Phase.apply(state, tier2._pack_angle(params, state), mask, 0,
                                -1.0 if inverse else 1.0)

        return phase

    if name not in ("multicnot", "multixcnot"):
        raise ValueError(f"unsupported multi-wire gate: {name}")
    controls = sum(1 << b for b in bits[:-1])
    target = 1 << bits[-1]
    on = name == "multicnot"

    def flip(state, params, inverse):
        return _MultiX.apply(state, controls, target, 0, on)

    return flip


def _register(name):
    phase = name in ("multirz", "globalphase")

    def eligible(tensor, density, wires, params):
        check = tier2.can_use_triton_tier2_density if density else tier2.can_use_triton_tier2_state
        return ((len(wires) == 0) == (name == "globalphase") and check(tensor, wires)
                and (not phase or tier2.can_use_triton_tier2_angle(params, tensor)))

    def adapter(density):
        def apply(tensor, wires, params, inverse):
            n = (tensor.ndim - 1) // 2 if density else 0
            bits = tier2._bits(tensor, wires)
            if phase:
                mask = sum(1 << b for b in bits)
                return _Phase.apply(tensor, tier2._angle(params, tensor), mask, n,
                                    -1.0 if inverse else 1.0)
            controls = sum(1 << b for b in bits[:-1])
            return _MultiX.apply(tensor, controls, 1 << bits[-1], n, name == "multicnot")
        return apply

    register_triton_gate(name, arity=0 if name == "globalphase" else None,
                         requires_params=phase, check_eligible=eligible,
                         apply_state=adapter(False), apply_density=adapter(True),
                         bwd_direct=_phase_vjp if phase else None)


for _name in ("multicnot", "multixcnot", "multirz", "globalphase"):
    _register(_name)
