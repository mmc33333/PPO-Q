"""Reversible three-wire gates and fused complex64 BMM for CUDA/PPU."""

from typing import Sequence

import torch
from torch.autograd.function import once_differentiable

from .triton_kernels import _check_wires, _packed, is_triton_available, triton

if triton is not None:
    import triton.language as tl

    from .triton_kernels import _load_amplitudes

    @triton.jit(do_not_specialize=["bp0", "bp1", "bp2", "lo_bp", "mid_bp", "hi_bp"])
    def _tq_reversible_3q_kernel(
        state_parts, out_parts, group_count, state_batch_stride,
        bp0, bp1, bp2, lo_bp, mid_bp, hi_bp, IS_CCX: tl.constexpr, BLOCK: tl.constexpr,
    ):
        group = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        lo_mask = (1 << lo_bp) - 1
        mid_mask = (1 << mid_bp) - 1
        hi_mask = (1 << hi_bp) - 1
        base = (group & lo_mask) | ((group & ~lo_mask) << 1)
        base = (base & mid_mask) | ((base & ~mid_mask) << 1)
        base = (base & hi_mask) | ((base & ~hi_mask) << 1)

        batch_base = tl.program_id(1).to(tl.int64) * state_batch_stride
        s0, s1, s2 = 1 << bp0, 1 << bp1, 1 << bp2
        idx0 = batch_base + base
        idx1, idx2, idx3 = idx0 + s2, idx0 + s1, idx0 + s1 + s2
        idx4 = idx0 + s0
        idx5, idx6, idx7 = idx4 + s2, idx4 + s1, idx4 + s1 + s2
        valid = group < group_count
        re, im = _load_amplitudes(
            state_parts, (idx0, idx1, idx2, idx3, idx4, idx5, idx6, idx7), valid, 8
        )
        if IS_CCX:
            dest = (idx0, idx1, idx2, idx3, idx4, idx5, idx7, idx6)
        else:
            dest = (idx0, idx1, idx2, idx3, idx4, idx6, idx5, idx7)
        for i in tl.static_range(8):
            ptr = out_parts + 2 * dest[i]
            tl.store(ptr, re[i], mask=valid)
            tl.store(ptr + 1, im[i], mask=valid)

    @triton.jit(do_not_specialize=[
        "M", "N", "K", "a_sb", "a_sm", "a_sk", "b_sb", "b_sk", "b_sn", "col_start",
    ])
    def _tq_complex_bmm_kernel(
        a_parts, b_parts, out_parts, M, N, K, a_sb, a_sm, a_sk, b_sb, b_sk, b_sn,
        col_start, CONJ_A: tl.constexpr, CONJ_B: tl.constexpr,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    ):
        batch = tl.program_id(2).to(tl.int64)
        rows = tl.program_id(0).to(tl.int64) * BLOCK_M + tl.arange(0, BLOCK_M)
        cols = tl.program_id(1).to(tl.int64) * BLOCK_N + col_start + tl.arange(0, BLOCK_N)
        a_rows = batch * a_sb + rows * a_sm
        b_cols = batch * b_sb + cols * b_sn
        real = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        imag = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for tile in range(tl.cdiv(K, BLOCK_K)):
            ks = (tile * BLOCK_K + tl.arange(0, BLOCK_K)).to(tl.int64)
            ap = a_parts + 2 * (a_rows[:, None] + ks[None, :] * a_sk)
            bp = b_parts + 2 * (ks[:, None] * b_sk + b_cols[None, :])
            a_valid = (rows[:, None] < M) & (ks[None, :] < K)
            b_valid = (ks[:, None] < K) & (cols[None, :] < N)
            ar = tl.load(ap, mask=a_valid, other=0.0)
            ai = tl.load(ap + 1, mask=a_valid, other=0.0)
            br = tl.load(bp, mask=b_valid, other=0.0)
            bi = tl.load(bp + 1, mask=b_valid, other=0.0)
            if CONJ_A:
                ai = -ai
            if CONJ_B:
                bi = -bi
            real += tl.dot(ar, br, allow_tf32=False) - tl.dot(ai, bi, allow_tf32=False)
            imag += tl.dot(ar, bi, allow_tf32=False) + tl.dot(ai, br, allow_tf32=False)

        cp = out_parts + 2 * ((batch * M + rows[:, None]) * N + cols[None, :])
        valid = (rows[:, None] < M) & (cols[None, :] < N)
        tl.store(cp, real, mask=valid)
        tl.store(cp + 1, imag, mask=valid)


def _is_cuda_complex64(tensor):
    return (
        isinstance(tensor, torch.Tensor) and tensor.is_cuda
        and tensor.dtype == torch.complex64 and tensor.layout == torch.strided
        and not tensor.is_nested
    )


def _check_3q_wires(wires, n_qubit):
    if len(wires) != 3:
        raise ValueError("a reversible three-qubit gate requires three wires")
    _check_wires(wires, n_qubit)


def _supports_state(state):
    # Bit insertion is local to one state and uses signed int32.
    return (
        _is_cuda_complex64(state) and 3 <= state.ndim - 1 <= 30
        and state.shape[0] <= 65535 and all(s == 2 for s in state.shape[1:])
    )


def can_use_triton_reversible_3q(tensor: torch.Tensor, wires) -> bool:
    """Return whether a state and ordered wire triple can use the permutation kernel."""
    if not is_triton_available() or not _supports_state(tensor):
        return False
    try:
        _check_3q_wires(tuple(wires), tensor.ndim - 1)
    except (TypeError, ValueError):
        return False
    return True


def can_use_triton_reversible_3q_density(density: torch.Tensor, wires) -> bool:
    """Check that the density has paired ket/bra axes and three valid ket wires."""
    if not is_triton_available() or not _supports_state(density):
        return False
    wire_dims = density.ndim - 1
    if wire_dims % 2:
        return False
    try:
        _check_3q_wires(tuple(wires), wire_dims // 2)
    except (TypeError, ValueError):
        return False
    return True


def _launch_reversible_3q(state, bits, is_ccx):
    out = torch.empty_like(state)
    batch = state.shape[0]
    if batch:
        stride = 1 << (state.ndim - 1)
        groups = stride // 8
        block = 16 if groups <= 16 else 64 if groups <= 64 else 256
        grid = (triton.cdiv(groups, block), batch)
        with torch.cuda.device(state.device):
            _tq_reversible_3q_kernel[grid](
                torch.view_as_real(state), torch.view_as_real(out), groups, stride,
                *bits, IS_CCX=is_ccx, BLOCK=block, num_warps=1 if block == 16 else 4,
            )
    return out


class _ApplyReversible3Q(torch.autograd.Function):
    @staticmethod
    def forward(ctx, state, bits, is_ccx):
        ctx.bits = bits
        ctx.is_ccx = is_ccx
        return _launch_reversible_3q(_packed(state), bits, is_ccx)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out):
        grad_state = None
        if ctx.needs_input_grad[0]:
            grad_state = _launch_reversible_3q(_packed(grad_out), ctx.bits, ctx.is_ccx)
        return grad_state, None, None


def _prepare_state_gate(name, bits):
    # The permutation kernel consumes both the gate order and insertion order.
    layout = (*bits, *sorted(bits))
    is_ccx = name == "toffoli"

    def run(state, params, inverse):
        return _ApplyReversible3Q.apply(state, layout, is_ccx)

    return run


def triton_apply_reversible_3q(
    state: torch.Tensor, wires: Sequence[int], op: str
) -> torch.Tensor:
    """Apply Toffoli (CCX) or Fredkin (CSWAP) in the supplied MSB-first wire order."""
    wires = tuple(wires)
    _check_3q_wires(wires, state.ndim - 1)
    op = op.lower() if isinstance(op, str) else None
    if op not in ("ccx", "toffoli", "cswap", "fredkin"):
        raise ValueError("op must be 'ccx', 'toffoli', 'cswap', or 'fredkin'")
    if not _supports_state(state):
        raise ValueError("expected a strided complex64 CUDA/PPU state with shape "
                         "(B, 2, ..., 2), at most 30 wires and B <= 65535")
    if triton is None:
        raise RuntimeError("Triton is required for reversible three-qubit gates")
    bits = tuple(state.ndim - 2 - int(w) for w in wires)
    return _ApplyReversible3Q.apply(state, (*bits, *sorted(bits)), op in ("ccx", "toffoli"))


def triton_apply_reversible_3q_density(
    density: torch.Tensor, wires: Sequence[int], op: str
) -> torch.Tensor:
    """Apply U rho U^H to density axes [batch, ket wires..., bra wires...]."""
    if (density.ndim - 1) % 2:
        raise ValueError("density requires paired ket and bra dimensions")
    wires = tuple(wires)
    n_qubit = (density.ndim - 1) // 2
    _check_3q_wires(wires, n_qubit)
    left = triton_apply_reversible_3q(density, wires, op)
    return triton_apply_reversible_3q(left, tuple(n_qubit + int(w) for w in wires), op)


def can_use_triton_complex_bmm(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Check for strided complex64 operands [B, M, K] and [B, K, N] on one GPU."""
    return (
        is_triton_available() and _is_cuda_complex64(a) and _is_cuda_complex64(b)
        and a.device == b.device and a.ndim == b.ndim == 3
        and a.shape[0] == b.shape[0] <= 65535 and a.shape[2] == b.shape[1]
    )


def _physical_operand(tensor):
    if tensor.is_conj() or tensor.is_neg():
        # Resolve each broadcast value once, even for an expanded conjugate gate.
        shape = tensor.shape
        for axis, stride in enumerate(tensor.stride()):
            if stride == 0 and shape[axis] > 1:
                tensor = tensor.narrow(axis, 0, 1)
        tensor = tensor.resolve_conj().resolve_neg().expand(shape)
    return tensor


def _launch_complex_bmm(a, b, *, conj_a=False, conj_b=False):
    batch, m, k = a.shape
    n = b.shape[2]
    if not k:
        return a.new_zeros((batch, m, n))
    out = a.new_empty((batch, m, n))
    if not out.numel():
        return out

    # view_as_real has strides (*[2*s for s in t.stride()], 1). Its data
    # pointer already includes the storage offset, including for sliced views.
    a_parts, b_parts, out_parts = map(torch.view_as_real, (a, b, out))
    bm = 16 if m <= 16 else 32
    bn = 16 if n <= 16 else 32 if n <= 64 else 64
    bk = 16 if k <= 16 else 32
    # CUDA grid.y is limited to 65535 tiles. Write very wide states in strips.
    strip = 65535 * bn
    with torch.cuda.device(a.device):
        for start in range(0, n, strip):
            grid = (triton.cdiv(m, bm), triton.cdiv(min(n - start, strip), bn), batch)
            _tq_complex_bmm_kernel[grid](
                a_parts, b_parts, out_parts, m, n, k, *a.stride(), *b.stride(), start,
                CONJ_A=conj_a, CONJ_B=conj_b, BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk,
            )
    return out


class _TritonComplexBMM(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a, b):
        a, b = _physical_operand(a), _physical_operand(b)
        ctx.save_for_backward(a, b)
        return _launch_complex_bmm(a, b)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out):
        a, b = ctx.saved_tensors
        grad_a = grad_b = None
        grad_out = _physical_operand(grad_out)
        if ctx.needs_input_grad[0]:
            grad_a = _launch_complex_bmm(grad_out, b.transpose(-2, -1), conj_b=True)
        if ctx.needs_input_grad[1]:
            grad_b = _launch_complex_bmm(a.transpose(-2, -1), grad_out, conj_a=True)
        return grad_a, grad_b


def triton_complex_bmm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Return the batched complex64 product of [B, M, K] and [B, K, N]."""
    if triton is None:
        raise RuntimeError("Triton is required for fused complex BMM")
    if not can_use_triton_complex_bmm(a, b):
        raise ValueError("expected strided complex64 [B, M, K] and [B, K, N] "
                         "on the same CUDA/PPU device with B <= 65535")
    return _TritonComplexBMM.apply(a, b)


__all__ = [
    "can_use_triton_reversible_3q",
    "can_use_triton_reversible_3q_density",
    "triton_apply_reversible_3q",
    "triton_apply_reversible_3q_density",
    "can_use_triton_complex_bmm",
    "triton_complex_bmm",
]
