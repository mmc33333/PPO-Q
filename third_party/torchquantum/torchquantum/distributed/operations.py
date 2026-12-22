"""Local actions for gates whose targets include rank bits."""
from dataclasses import dataclass

import torch

from ..functional.gate_wrapper import _build_gate_matrix, apply_unitary_bmm, apply_unitary_einsum

DIAGONAL = frozenset((
    "i", "pauliz", "s", "sdg", "t", "tdg", "cz", "cs", "csdg", "ccz",
    "rz", "u1", "phaseshift", "cu1", "crz", "rzz", "multirz", "globalphase",
))
MULTIX = frozenset(("multicnot", "multixcnot"))


def _indices(positions, rank, k):
    return tuple((rank >> (k - w - 1)) & 1 if w < k else slice(None)
                 for w in positions)


def _batch_scalar(x, scalar):
    return x * scalar.reshape(-1, *([1] * (x.ndim - 1)))


# The leading control bits are preserved by these gates, including the
# relative-phase Toffolis. The values count the trailing target bits.
CONTROLLED_TARGETS = {
    "cy": 1, "chadamard": 1, "csx": 1, "c3sx": 1, "rccx": 1, "rc3x": 1,
    "crx": 1, "cry": 1, "crot": 1, "cu": 1, "cu2": 1, "cu3": 1, "cswap": 2,
}


@dataclass(frozen=True)
class ControlBlock:
    """Restrict a block-diagonal gate to this rank's fixed control bits.

    Keep the slice differentiable even for an identity block. The ordinary
    matrix gate executor can use its local Triton kernel and adjoint VJP.
    """
    name: str
    mat: object
    positions: tuple
    k: int
    rank: int

    def __call__(self, params):
        n = len(self.positions)
        matrix = _build_gate_matrix(self.name, self.mat, params, n, False)
        indices = _indices(self.positions, self.rank, self.k)
        size = 1 << sum(w >= self.k for w in self.positions)
        block = matrix.reshape(-1, *([2] * (2 * n)))[(slice(None), *indices, *indices)]
        return block.reshape(-1, size, size).squeeze(0)


@dataclass(frozen=True)
class IndexSwap:
    link: object
    mask: int
    axis: int

    def __call__(self, state, params, inverse):
        return self.link.swap(state, self.mask, self.axis)


@dataclass(frozen=True)
class ControlledX:
    """Apply multi-controlled X without building a 4**arity matrix."""
    controls: tuple
    target: int
    enabled: bool
    on: int

    def __call__(self, state, params, inverse):
        if not self.enabled:
            return state.view_as(state)
        idx = tuple(self.on if i in self.controls else slice(None)
                    for i in range(state.ndim))
        target = self.target - sum(c < self.target for c in self.controls)
        out = state.clone()
        out[idx] = state[idx].flip((target,))
        return out


@dataclass(frozen=True)
class Diagonal:
    name: str
    mat: object
    positions: tuple
    k: int
    rank: int

    def __call__(self, state, params, inverse):
        loc = [w - self.k + 1 for w in self.positions if w >= self.k]
        if self.name == "globalphase":
            phase = params.reshape(-1).to(state)
            return _batch_scalar(state, torch.exp((-1j if inverse else 1j) * phase))
        if self.name == "multirz":
            # A parity tensor only spans the local operands, never a dense matrix.
            sign = 1
            for w in self.positions:
                if w < self.k and self.rank & (1 << (self.k - 1 - w)):
                    sign = -sign
            z = torch.tensor([1., -1.], device=state.device)
            for axis in loc:
                shape = [1] * state.ndim
                shape[axis] = 2
                sign = sign * z.view(shape)
            theta = params.reshape(-1, *([1] * (state.ndim - 1))).to(state)
            return state * torch.exp((0.5j if inverse else -0.5j) * theta * sign)
        if self.name in ("cz", "ccz"):
            if any(w < self.k and not (self.rank & (1 << (self.k-1-w)))
                   for w in self.positions):
                return state.view_as(state)
            if not loc:
                return -state
            out = state.clone()
            idx = tuple(1 if i in loc else slice(None) for i in range(state.ndim))
            out[idx].neg_()
            return out
        mat = _build_gate_matrix(self.name, self.mat, params, len(self.positions), inverse)
        diag = mat.to(state).diagonal(dim1=-2, dim2=-1)
        data = diag.reshape(-1, *([2] * len(self.positions)))
        data = data[(slice(None), *_indices(self.positions, self.rank, self.k))]
        shape = [1] * state.ndim
        shape[0] = -1
        for axis in loc:
            shape[axis] = 2
        dims = [0] + [1 + loc.index(axis) for axis in sorted(loc)]
        return state * data.permute(dims).reshape(shape)


def streamed_matrix(state, mat, positions, link, method):
    """Accumulate a block row of U, visiting each XOR partner once.

    This handles arbitrary wire order and even zero local operands. Every rank
    follows the same order. No concatenation of remote states is performed.
    """
    high = [w for w in positions if w < link.k]
    low = [w - link.k for w in positions if w >= link.k]
    rows = _indices(positions, link.rank, link.k)
    matrix = mat.to(state).reshape(-1, *([2] * (2 * len(positions))))
    width = 1 << len(low)
    apply = apply_unitary_bmm if method == "bmm" else apply_unitary_einsum
    result = None
    for offset in range(1 << len(high)):
        mask = sum(link.mask(w) for i, w in enumerate(high) if offset & (1 << i))
        cols = _indices(positions, link.rank ^ mask, link.k)
        block = matrix[(slice(None), *rows, *cols)].reshape(-1, width, width)
        x = link.swap(state, mask) if mask else state
        y = (apply(x, block.squeeze(0), low) if low else _batch_scalar(x, block))
        result = y if result is None else result + y
    return result


def controlled(state, matrix, controls, targets, link):
    """An identity outside the selected controls, even if the targets span ranks.

    The unexpanded matrix is all that travels through the gate backend. Controls
    are spectator axes, so matching peers always agree on their control values.
    """
    pos = (slice(None),) + tuple(1 if i + link.k in controls else slice(None)
                                 for i in range(state.ndim - 1))
    part = state[pos]
    if any(w < link.k and not link.bit(w) for w in controls):
        # Keep the same trainable matrix edge on every rank (zero contribution).
        ident = torch.eye(matrix.size(-1), dtype=state.dtype, device=state.device)
        matrix = ident + matrix * 0
    keep = [w for w in range(link.k, link.k + state.ndim - 1) if w not in controls]
    low = [w if w < link.k else link.k + keep.index(w) for w in targets]
    if any(w < link.k for w in low):
        result = streamed_matrix(part, matrix, low, link, "bmm")
    else:
        result = apply_unitary_bmm(part, matrix.squeeze(0), [w - link.k for w in low])
    if part.ndim == state.ndim:
        return result
    out = state.clone()
    out[pos] = result
    return out


def density_reset(q, wires):
    """Trace out the selected axes, then put their probability mass at zero."""
    link = q._sp.link
    state = q.densities
    for w in wires:
        if not 0 <= w < q.n_wires:
            raise ValueError(f"Invalid reset wire {w}")
        axes = (w, w + q.n_wires)
        high = [i for i in axes if i < link.k]
        low = [1 + i - link.k for i in axes if i >= link.k]
        mask = sum(link.mask(i) for i in high)
        other = link.swap(state, mask) if mask else state
        idx = tuple(0 if i in low else slice(None) for i in range(state.ndim))
        flipped = tuple(1 if i in low else slice(None) for i in range(state.ndim))
        # Both peers must participate in backward, including zero-output ranks.
        value = state[idx] + other[flipped]
        if any(link.bit(i) for i in high):
            value = value * 0
        state = torch.zeros_like(state)
        state[idx] = value
    q.densities = state
