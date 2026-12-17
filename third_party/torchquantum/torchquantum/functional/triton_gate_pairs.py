"""Register-local pairs of complex amplitudes for state and density kernels."""

from .triton_kernels import triton

if triton is not None:
    import triton.language as tl

    from .triton_kernels import _group_indices
    from .triton_tier2_gates import _load_pair, _store_pair

    @triton.jit
    def _select_pair(active, y, x):
        return (tl.where(active, y[0], x[0]), tl.where(active, y[1], x[1]),
                tl.where(active, y[2], x[2]), tl.where(active, y[3], x[3]))

    @triton.jit
    def _density_indices(group, stride, tgt, n):
        # rho is flattened in ket-major order. Both targets vary within this tile.
        return _group_indices(group, stride, tgt, tgt - n, tgt - n, tgt)

    @triton.jit
    def _load_tile(ptr, idx, valid):
        # Two ket pairs, one for each value of the bra target bit.
        return (_load_pair(ptr, idx[0], idx[2], valid),
                _load_pair(ptr, idx[1], idx[3], valid))

    @triton.jit
    def _transpose_pairs(a, b):
        # Turn ket pairs into bra pairs or vice versa, without conjugating.
        return (a[0], a[1], b[0], b[1]), (a[2], a[3], b[2], b[3])

    @triton.jit
    def _store_tile(ptr, idx, valid, a, b):
        _store_pair(ptr, idx[0], idx[2], valid, a)
        _store_pair(ptr, idx[1], idx[3], valid, b)
