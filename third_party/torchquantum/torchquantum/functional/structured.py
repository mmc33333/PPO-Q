"""Matrix-free fallbacks for local state-vector operations."""
from dataclasses import dataclass
import math

import torch


def has_local_qft(state, wires, inverse, method, config):
    """Only pack QFT as one tape entry when the backend can execute it."""
    from .triton_gate_registry import _eligible, get_triton_gate_spec
    spec = get_triton_gate_spec("qft")
    return (method == "bmm" and config.uses_specialized_gates
            and spec is not None and spec.apply_state is not None
            and _eligible(spec, state, False, wires, None, inverse))


def qft_steps(wires, device, inverse):
    """Exact positive-exponent QFT, also used for rank-spanning transforms."""
    steps = []
    for i, wire in enumerate(wires):
        steps.append(("hadamard", (wire,), None))
        for j in range(i + 1, len(wires)):
            angle = torch.tensor(math.pi / (1 << (j - i)), device=device)
            steps.append(("cu1", (wires[j], wire), angle))
    for i in range(len(wires) // 2):
        steps.append(("swap", (wires[i], wires[-1 - i]), None))
    return reversed(steps) if inverse else steps


@dataclass(frozen=True)
class MatrixFree:
    """A fallback stored in place of a matrix builder on the replay tape.

    The original name and parameters remain visible to the gate registry.
    Only fixed phases are part of the descriptor, never trainable angles.
    """

    phase: complex = 1

    def apply(self, state, name, wires, params, inverse, method):
        if name == "qft":
            from . import mat_dict
            from .gate_wrapper import _apply_gate_direct_tensor
            for op, axes, angle in qft_steps(wires, state.device, inverse):
                state = _apply_gate_direct_tensor(
                    state, False, op, mat_dict[op], method, axes, angle, len(axes), inverse)
            return state
        if name == "i":
            return state.view_as(state)
        if name == "_fixed_phase":
            return state * (self.phase.conjugate() if inverse else self.phase)
        if name in ("multicnot", "multixcnot"):
            # Keep singleton control axes so the target axis stays unchanged.
            on = int(name == "multicnot")
            idx = [slice(None)] * state.ndim
            for wire in wires[:-1]:
                idx[wire + 1] = slice(on, on + 1)
            idx = tuple(idx)
            out = state.clone()
            out[idx] = state[idx].flip((wires[-1] + 1,))
            return out

        theta = params.reshape(-1, *([1] * (state.ndim - 1))).to(state)
        if name == "globalphase":
            return state * torch.exp((-1j if inverse else 1j) * theta)
        if name == "multirz":
            # Parity spans only the operands, never a 4**len(wires) matrix.
            parity = 1
            z = state.real.new_tensor([1., -1.])
            for wire in wires:
                shape = [1] * state.ndim
                shape[wire + 1] = 2
                parity = parity * z.view(shape)
            return state * torch.exp((0.5j if inverse else -0.5j) * theta * parity)
        raise ValueError(f"Unsupported matrix-free gate: {name}")
