"""Identity and a normalized, positive-exponent radix-2 QFT on arbitrary wires."""

import torch
from torch.autograd.function import once_differentiable

from . import triton_tier2_gates as tier2
from .triton_gate_registry import register_triton_gate
from .triton_kernels import _packed, triton


if triton is not None:
    import triton.language as tl

    from .triton_kernels import _pair_indices
    from .triton_tier2_gates import _load_pair, _store_pair

    @triton.jit(do_not_specialize=["count", "stride"])
    def _butterfly(state, out, count, stride, sign,
                   BITS: tl.constexpr, STAGE: tl.constexpr, BLOCK: tl.constexpr):
        pair = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        valid = pair < count
        i, j = _pair_indices(pair, stride, BITS[STAGE])
        if STAGE == 0:
            # Bit reverse the selected wires at the first read. Spectators
            # and the high batch bits of the 64-bit address never move.
            src = i
            for k in tl.static_range(len(BITS) // 2):
                a = BITS[k]
                b = BITS[len(BITS) - 1 - k]
                swap = ((i >> a) ^ (i >> b)) & 1
                src = src ^ (swap << a) ^ (swap << b)
            ar, ai, br, bi = _load_pair(state, src, src | (1 << BITS[-1]), valid)
        else:
            ar, ai, xr, xi = _load_pair(state, i, j, valid)
            # k is the index inside the lower half of this butterfly group.
            phase_index = tl.full((BLOCK,), 0, tl.int32)
            for k in tl.static_range(STAGE):
                phase_index = phase_index | (((i >> BITS[k]).to(tl.int32) & 1) << k)
            angle = sign * (3.141592653589793 / (1 << STAGE)) * phase_index
            c, s = tl.cos(angle), tl.sin(angle)
            br, bi = c * xr - s * xi, s * xr + c * xi
        scale = 0.7071067811865476
        _store_pair(out, i, j, valid, ((ar + br) * scale, (ai + bi) * scale,
                                       (ar - br) * scale, (ai - bi) * scale))


def _transform(state, bits, inverse):
    state = _packed(state)
    out = torch.empty_like(state)
    # Stage zero writes a new buffer. Each subsequent stage partitions that
    # buffer into disjoint pairs, so it can safely update its own pair in place.
    for stage in range(len(bits)):
        tier2._launch(_butterfly, state if stage == 0 else out, out, 2, (),
                      (-1.0 if inverse else 1.0,), BITS=bits, STAGE=stage)
    return out


def _apply_qft(x, bits, n, inverse):
    y = _transform(x, bits, inverse)
    if n:
        # Vectorized density matrix: apply U on ket, U* on bra.
        y = _transform(y, tuple(b - n for b in bits), not inverse)
    return y


class _QFT(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, bits, n, inverse):
        ctx.args = bits, n, not inverse
        return _apply_qft(x, bits, n, inverse)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        return _apply_qft(grad, *ctx.args), None, None, None


def _eligible(tensor, density, wires, params):
    check = tier2.can_use_triton_tier2_density if density else tier2.can_use_triton_tier2_state
    return len(wires) > 0 and check(tensor, wires)


def _prepare_state_gate(name, bits):
    stage_bits = bits[::-1]

    def run(state, params, inverse):
        return _QFT.apply(state, stage_bits, 0, inverse)

    return run


def _qft(x, wires, params, inverse, density=False):
    # The public API supplies wires MSB first. FFT stages consume them LSB first.
    bits = tier2._bits(x, wires)[::-1]
    return _QFT.apply(x, bits, (x.ndim - 1) // 2 if density else 0, inverse)


def _identity(x, wires, params, inverse):
    # No GPU work or dense matrix needed. The view preserves autograd.
    return x.view_as(x)


register_triton_gate("qft", requires_params=False, check_eligible=_eligible,
                     apply_state=_qft, apply_density=lambda *args: _qft(*args, density=True))
register_triton_gate("i", arity=1, requires_params=False, check_eligible=_eligible,
                     apply_state=_identity, apply_density=_identity)
