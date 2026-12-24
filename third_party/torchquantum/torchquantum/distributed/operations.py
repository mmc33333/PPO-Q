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

# Exactly one control and no relative phase outside the active block.
# CU (extra gamma), RCCX, RC3X and C3SX keep the exact block projection.
_LOCAL_TARGETS = {
    "cy": "pauliy", "chadamard": "hadamard", "csx": "sx", "cswap": "swap",
    "crx": "rx", "cry": "ry", "crot": "rot", "cu2": "u2", "cu3": "u3",
}


def local_control_block(name, positions, params, link):
    """Reduce a fixed single control, preserving one tape entry on each rank."""
    target = _LOCAL_TARGETS.get(name)
    if target is None:
        return None
    wires = tuple(w - link.k for w in positions[1:])
    if link.bit(positions[0]):
        return target, wires, params
    if params is None:
        return "i", wires[:1], None
    # Keep an autograd edge for the shared parameter on inactive ranks.
    # U2(0, 0) is not identity. Use a zero rotation for that block.
    if name == "cu2":
        return "rz", wires, params.reshape(-1, 2)[:, :1] * 0
    return target, wires, params * 0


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


def local_controlled_x(name, positions, link):
    """Resolve rank controls after the target has been made local."""
    on = int(name != "multixcnot")
    if any(link.bit(w) != on for w in positions[:-1] if w < link.k):
        # Keep checkpoint and adjoint segment lengths aligned across ranks.
        return "i", (positions[-1] - link.k,)
    wires = tuple(w - link.k for w in positions if w >= link.k)
    if len(wires) == 1:
        return "paulix", wires
    if name not in MULTIX:
        name = ("cnot", "toffoli", "c3x", "c4x")[len(wires) - 2]
    return name, wires


# When every operand is fixed, preserve the exact phase (in particular -1
# and +/-i) instead of approximating it with a floating-point rotation.
_FIXED_PHASE = {
    "pauliz": -1+0j, "cz": -1+0j, "ccz": -1+0j,
    "s": 1j, "cs": 1j, "sdg": -1j, "csdg": -1j,
    "t": (1+1j) * (2 ** -0.5), "tdg": (1-1j) * (2 ** -0.5),
}


def local_diagonal(name, positions, params, link):
    """Restrict a diagonal gate to fixed rank bits, leaving inversion to the backend."""
    if name == "globalphase":
        return name, (), params
    wires = tuple(w - link.k for w in positions if w >= link.k)
    bits = tuple(link.bit(w) for w in positions if w < link.k)
    if name in ("rz", "rzz", "multirz"):
        # Each rank bit set to one contributes a factor -1 to the Z product.
        theta = params
        if sum(bits) % 2:
            # RZ/RZZ use conjugate diagonal entries. MultiRZ instead
            # multiplies its (possibly complex) angle by an integer parity.
            theta = -1.0 * (params if name == "multirz" else params.conj())
        if not wires:
            return "globalphase", (), -0.5 * theta
        return ("multirz" if name == "multirz" else "rz"), wires, theta
    if name == "crz":
        control, target = positions
        # Multiplication by zero retains the gradient edge on inactive ranks.
        theta = params * 0 if control < link.k and not link.bit(control) else params
        if target >= link.k:
            return "rz", wires, theta
        theta = 0.5 * theta.conj() if link.bit(target) else -0.5 * theta
        return ("phaseshift" if wires else "globalphase"), wires, theta
    if name in ("phaseshift", "u1", "cu1"):
        theta = params if all(bits) else params * 0
        return ("phaseshift" if wires else "globalphase"), wires, theta
    # The remaining fixed gates change only the all-ones basis amplitude.
    if name == "i" or not all(bits):
        return "i", (), None
    if not wires:
        return "_fixed_phase", (), _FIXED_PHASE[name]
    if name in ("cs", "csdg"):
        return name[1:], wires, None
    return ("cz" if len(wires) == 2 else "pauliz"), wires, None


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
