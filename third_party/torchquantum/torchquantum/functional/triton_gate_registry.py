"""Specialized gate adapters. Returning None delegates to the matrix backend."""
from dataclasses import dataclass
from functools import lru_cache
from importlib import import_module
from types import ModuleType
from typing import Callable, List, NamedTuple, Optional, Tuple

import torch

from . import triton_3q_bmm as three_qubit
from . import triton_tier2_gates as tier2

__all__ = ["TritonGateSpec", "register_triton_gate", "unregister_triton_gate",
           "get_triton_gate_spec", "list_triton_gates", "try_apply_registered_triton_gate",
           "try_registered_bwd_direct"]


@dataclass(frozen=True)
class TritonGateSpec:
    name: str
    aliases: Tuple[str, ...] = ()
    arity: Optional[int] = None
    apply_state: Optional[Callable] = None
    apply_density: Optional[Callable] = None
    bwd_direct: Optional[Callable] = None
    check_eligible: Optional[Callable] = None
    supports_inverse: bool = True
    requires_params: Optional[bool] = None


class _Preparation(NamedTuple):
    """Static contract for a bundled state adapter and its optional public entry."""
    spec: TritonGateSpec
    prepare: Callable
    width: int
    module: ModuleType
    kernel: Optional[str]
    original: Optional[Callable]


_gates = {}
_registry_version = 0
# Only the original built-ins have a known eligibility contract. A user
# replacement with the same name must still run its own checks on every call.
_preparable = {}


def _bind_state_adapter(spec, module, kernel=None):
    # Only one angle is needed by the base rotations and multi-wire phases.
    widths = getattr(module, "_PARAM_WIDTHS", None)
    width = widths[spec.name] if widths is not None else int(spec.requires_params)
    original = getattr(module, kernel) if kernel else None
    _preparable[spec.name] = _Preparation(
        spec, module._prepare_state_gate, width, module, kernel, original)


@lru_cache(maxsize=512)
def _state_plan(version, name, n, wires):
    """Bind only static local wire information, never tensors or device options."""
    entry = _preparable[name]
    try:
        tier2._wires(wires, n, entry.spec.arity)
    except (TypeError, ValueError):
        return None
    if not wires and name != "globalphase":
        return None
    if name == "i":
        return lambda state, params, inverse: entry.spec.apply_state(state, wires, params, inverse)
    return entry.prepare(name, tuple(n - 1 - w for w in wires))


def _registry_changed():
    global _registry_version
    _registry_version += 1
    _state_plan.cache_clear()


def _remove(spec):
    for key in (spec.name, *spec.aliases):
        del _gates[key]


def register_triton_gate(name, *, aliases=(), arity=None, apply_state=None, apply_density=None,
                         bwd_direct=None, check_eligible=None, supports_inverse=True,
                         requires_params=None, overwrite=False) -> TritonGateSpec:
    name = name.lower()
    aliases = tuple(alias.lower() for alias in aliases)
    keys = (name, *aliases)
    if len(set(keys)) != len(keys) or not all(keys):
        raise ValueError("gate names and aliases must be distinct and nonempty")
    for key in keys:
        existing = _gates.get(key)
        if existing and (not overwrite or existing.name != name):
            raise ValueError(f"gate name {key!r} already registered by {existing.name!r}")
    spec = TritonGateSpec(name, aliases, arity, apply_state, apply_density, bwd_direct,
                          check_eligible, supports_inverse, requires_params)
    if name in _gates:
        _remove(_gates[name])
    _gates.update(dict.fromkeys(keys, spec))
    _registry_changed()
    return spec


def unregister_triton_gate(name: str) -> None:
    spec = get_triton_gate_spec(name)
    if spec is not None:
        _remove(spec)
        _registry_changed()


def get_triton_gate_spec(name: str) -> Optional[TritonGateSpec]:
    return _gates.get(name.lower())


def list_triton_gates(*, include_aliases: bool = False) -> List[str]:
    return sorted(_gates if include_aliases else {spec.name for spec in _gates.values()})


def _eligible(spec, tensor, is_density, wires, params, inverse):
    return ((spec.arity is None or len(wires) == spec.arity)
            and (not inverse or spec.supports_inverse)
            and (spec.requires_params is None or spec.requires_params == (params is not None))
            and (spec.check_eligible is None or spec.check_eligible(tensor, is_density, wires, params)))


def _apply_adapter(spec, tensor, is_density, wires, params, inverse):
    if spec and _eligible(spec, tensor, is_density, wires, params, inverse):
        fn = spec.apply_density if is_density else spec.apply_state
        if fn is not None:
            return fn(tensor, wires, params, inverse)
    return None


def _apply_available_gate(tensor, is_density, name, wires, params, inverse):
    """The caller has already selected tier 2 and checked Triton availability."""
    spec = get_triton_gate_spec(name)
    entry = _preparable.get(spec.name) if spec and not is_density else None
    if entry and entry.spec is spec and type(wires) in (list, tuple):
        # Honor runtime overrides of public kernel adapters. Restrict cache keys
        # to plain ints: e.g. (False,) and (0.0,) would otherwise hit (0,).
        if ((entry.kernel is None or getattr(entry.module, entry.kernel) is entry.original)
                and len(wires) <= 30 and all(type(w) is int for w in wires)):
            if spec.requires_params != (params is not None) or not tier2._supports_state(tensor):
                return None
            if entry.width and not tier2.can_use_triton_tier2_angles(params, tensor, entry.width):
                return None
            run = _state_plan(_registry_version, spec.name, tensor.ndim - 1, tuple(wires))
            return None if run is None else run(tensor, params, inverse)
    return _apply_adapter(spec, tensor, is_density, wires, params, inverse)


def try_apply_registered_triton_gate(tensor, is_density, name, wires, params, inverse) -> Optional[torch.Tensor]:
    if isinstance(tensor, torch.Tensor) and tensor.is_cuda and tier2.is_triton_available():
        return _apply_available_gate(tensor, is_density, name, wires, params, inverse)
    # Plugins can support CPU-only execution without a Triton runtime.
    return _apply_adapter(get_triton_gate_spec(name), tensor, is_density, wires, params, inverse)


def try_registered_bwd_direct(name, state_in, param, grad_out, wires, inverse, need_state_grad) -> Optional[Tuple]:
    spec = get_triton_gate_spec(name)
    if spec and spec.bwd_direct and _eligible(spec, state_in, False, wires, param, inverse):
        return spec.bwd_direct(state_in, param, grad_out, wires, inverse, need_state_grad)
    return None


def _register_builtin(name, arity, family, aliases=()):
    angle = family in ("rot_1q", "rot_2q", "param_diag")
    reversible = family == "reversible_3q"
    module = three_qubit if reversible else tier2

    def eligible(tensor, density, wires, params):
        if reversible:
            check = (three_qubit.can_use_triton_reversible_3q_density if density
                     else three_qubit.can_use_triton_reversible_3q)
        else:
            check = tier2.can_use_triton_tier2_density if density else tier2.can_use_triton_tier2_state
        return check(tensor, wires) and (not angle or tier2.can_use_triton_tier2_angle(params, tensor))

    def adapter(suffix):
        kernel = f"triton_apply_{family}{suffix}"

        def apply(tensor, wires, params, inverse):
            fn = getattr(module, kernel)
            if reversible:
                return fn(tensor, wires, name)
            if angle:
                return fn(tensor, params, wires[0] if family == "rot_1q" else wires, name, inverse)
            if family in ("fixed_diag", "fixed_1q"):
                return fn(tensor, wires, name, inverse)
            return fn(tensor, wires, inverse)

        return apply

    def backward(state, param, grad, wires, inverse, need_state_grad):
        return tier2.triton_angle_bwd_direct(state, param, grad, wires, name, inverse, need_state_grad)

    spec = register_triton_gate(name, aliases=aliases, arity=arity, apply_state=adapter(""),
                                apply_density=adapter("_density"), check_eligible=eligible,
                                bwd_direct=backward if angle else None, requires_params=angle)
    _bind_state_adapter(spec, module, f"triton_apply_{family}")


def _register_builtin_gates():
    aliases = {"phaseshift": ("p",), "rzz": ("zz",), "cu1": ("cp", "cphase", "cr"),
               "hadamard": ("h",), "paulix": ("x",), "pauliy": ("y",),
               "rxx": ("xx",), "ryy": ("yy",), "rzx": ("zx",)}
    for name, arity in tier2.FIXED_1Q_ARITY.items():
        _register_builtin(name, arity, "fixed_1q", aliases.get(name, ()))
    for name, arity in tier2.ROT_2Q_ARITY.items():
        _register_builtin(name, arity, "rot_2q", aliases.get(name, ()))
    for name in ("rx", "ry"):
        _register_builtin(name, 1, "rot_1q")
    for name, arity in tier2.PARAM_DIAG_ARITY.items():
        if name != "cphase":
            _register_builtin(name, arity, "param_diag", aliases.get(name, ()))
    for name, arity in tier2.FIXED_DIAG_ARITY.items():
        _register_builtin(name, arity, "fixed_diag", ("z",) if name == "pauliz" else ())
    _register_builtin("cnot", 2, "cnot", ("cx",))
    _register_builtin("swap", 2, "swap")
    _register_builtin("toffoli", 3, "reversible_3q", ("ccx", "ccnot"))
    _register_builtin("cswap", 3, "reversible_3q")


_register_builtin_gates()
# Add a relative module name here. Its module body can call register_triton_gate.
_EXTRA_PLUGIN_MODULES: Tuple[str, ...] = (
    ".triton_gates_controlled",
    ".triton_gates_fixed",
    ".triton_gates_euler",
    ".triton_gates_sparse",
    ".triton_gates_multi",
    ".triton_gates_excitation",
    ".triton_gates_qft",
)
# Reloading this registry leaves the plugin modules in sys.modules. Replay
# their initial declarations, never runtime overrides or previously bound plans.
_core_names = frozenset(_gates)
for _spec in globals().get("_plugin_defaults", ()):
    register_triton_gate(**vars(_spec))
_plugins = {__package__ + name: import_module(name, __package__) for name in _EXTRA_PLUGIN_MODULES}
_plugin_defaults = tuple(spec for key, spec in _gates.items()
                         if key == spec.name and key not in _core_names)
for _spec in _plugin_defaults:
    _plugin = _plugins.get(getattr(_spec.apply_state, "__module__", None))
    if hasattr(_plugin, "_prepare_state_gate"):
        _bind_state_adapter(_spec, _plugin, "triton_apply_cy" if _spec.name == "cy" else None)
