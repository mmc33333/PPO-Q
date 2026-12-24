"""Controlled gates on batch-first complex64 states and density matrices."""

import torch
from torch.autograd.function import once_differentiable

from . import triton_tier2_gates as tier2
from .triton_gate_registry import register_triton_gate
from .triton_kernels import _packed, triton

if triton is not None:
    import triton.language as tl

    from .triton_tier2_gates import _load_complex, _store_complex

    @triton.jit
    def _cy_phase(re, im, active, target):
        # Output target 0 takes -i times the other amplitude, target 1 takes +i.
        yr = tl.where(target == 0, im, -im)
        yi = tl.where(target == 0, -re, re)
        return tl.where(active != 0, yr, re), tl.where(active != 0, yi, im)

    @triton.jit(do_not_specialize=["count", "stride", "ctrl", "tgt", "n"])
    def _tq_cy_kernel(state, out, count, stride, ctrl, tgt, n,
                      DENSITY: tl.constexpr, BLOCK: tl.constexpr):
        amp = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        base = tl.program_id(1).to(tl.int64) * stride
        active = (amp >> ctrl) & 1
        src = amp ^ (active << tgt)
        if DENSITY:
            # Flattened rho has ket bits above bra bits. Gather both in one pass.
            bra_active = (amp >> (ctrl - n)) & 1
            src = src ^ (bra_active << (tgt - n))

        re, im = _load_complex(state, base + src, amp < count)
        re, im = _cy_phase(re, im, active, (amp >> tgt) & 1)
        if DENSITY:
            # The bra acts by conjugate(CY), reversing the two phase signs.
            bra_target = (amp >> (tgt - n)) & 1
            re, im = _cy_phase(re, im, bra_active, bra_target ^ 1)
        _store_complex(out, base + amp, amp < count, re, im)


def _cy_forward(state, bits, density_n):
    state = _packed(state)
    out = torch.empty_like(state)
    tier2._launch(_tq_cy_kernel, state, out, 1, (), (*bits, density_n),
                  DENSITY=density_n != 0)
    return out


class _ApplyCY(torch.autograd.Function):
    @staticmethod
    def forward(ctx, state, bits, density_n):
        ctx.bits, ctx.density_n = bits, density_n
        return _cy_forward(state, bits, density_n)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out):
        # CY and rho -> CY rho CY^H are both self-adjoint. No saved state needed.
        return _cy_forward(grad_out, ctx.bits, ctx.density_n), None, None


def _eligible(tensor, is_density, wires, params):
    check = tier2.can_use_triton_tier2_density if is_density else tier2.can_use_triton_tier2_state
    return check(tensor, wires)


def _prepare_state_gate(name, bits):
    def run(state, params, inverse):
        # CY is its own inverse.
        return _ApplyCY.apply(state, bits, 0)

    return run


def triton_apply_cy(state, wires, inverse=False):
    """Apply CY or its identical inverse to a statevector."""
    wires = tier2._wires(wires, tier2._n_qubit(state), 2)
    return _ApplyCY.apply(state, tier2._bits(state, wires), 0)


def triton_apply_cy_density(density, wires, inverse=False):
    """Apply CY rho CY^H, also its own inverse."""
    n = tier2._n_qubit(density, density=True)
    wires = tier2._wires(wires, n, 2)
    return _ApplyCY.apply(density, tier2._bits(density, wires), n)


register_triton_gate(
    "cy", arity=2, requires_params=False, supports_inverse=True, check_eligible=_eligible,
    apply_state=lambda state, wires, params, inverse: triton_apply_cy(state, wires, inverse),
    apply_density=lambda rho, wires, params, inverse: triton_apply_cy_density(rho, wires, inverse),
)
