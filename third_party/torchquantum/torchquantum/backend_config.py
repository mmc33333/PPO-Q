"""Layered configuration for eager gates, deferred execution and replay."""
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from functools import lru_cache
import os
from typing import Optional
import warnings

_UNSET = object()
_FALLBACKS = {"native", "naive", "autograd_3gemm", "autograd_4gemm"}
_SP_FIELDS = ("sp_product_init", "sp_reorder", "sp_layout")


@dataclass(frozen=True)
class TritonConfig:
    triton_level: int = 2
    fusion: bool = False
    max_fusion_gates: Optional[int] = None
    memory_mode: str = "none"
    sp_product_init: bool = False
    sp_reorder: bool = False
    sp_layout: str = "lookahead"

    def __post_init__(self):
        level = self.triton_level
        if isinstance(level, bool) or not isinstance(level, int) or level not in (0, 1, 2):
            raise ValueError("triton_level must be 0, 1 or 2")
        if not isinstance(self.fusion, bool):
            raise TypeError("fusion must be a bool")
        limit = self.max_fusion_gates
        if limit is not None and (isinstance(limit, bool) or not isinstance(limit, int) or limit < 0):
            raise ValueError("max_fusion_gates must be None or a non-negative integer")
        mode = self.memory_mode
        if not isinstance(mode, str) or mode.strip().lower() not in ("none", "checkpoint", "adjoint"):
            raise ValueError("memory_mode must be none, checkpoint or adjoint")
        object.__setattr__(self, "memory_mode", mode.strip().lower())
        if not isinstance(self.sp_product_init, bool):
            raise TypeError("sp_product_init must be a bool")
        if not isinstance(self.sp_reorder, bool):
            raise TypeError("sp_reorder must be a bool")
        layout = self.sp_layout
        if not isinstance(layout, str) or layout.strip().lower() not in ("restore", "dynamic", "lookahead"):
            raise ValueError("sp_layout must be restore, dynamic or lookahead")
        object.__setattr__(self, "sp_layout", layout.strip().lower())
        if level < 2 and self.fusion:
            warnings.warn("fusion=True requires triton_level=2; disabling fusion.", UserWarning, stacklevel=3)
            object.__setattr__(self, "fusion", False)

    @property
    def effective_fusion(self):
        return self.uses_specialized_gates and self.fusion and (
            self.max_fusion_gates is None or self.max_fusion_gates >= 2
        )

    @property
    def uses_triton(self):
        return self.triton_level >= 1

    @property
    def uses_specialized_gates(self):
        return self.triton_level >= 2


_GLOBAL_OVERRIDES = {}
_CONTEXT_OVERRIDES = ContextVar("tq_triton_overrides", default=None)
_ACTIVE_SNAPSHOT = ContextVar("tq_active_snapshot", default=None)


def _backend():
    return os.environ.get("TQ_COMPLEX_BACKEND", "auto").strip().lower()


def resolve_fallback_complex_backend() -> str:
    backend = _backend()
    return backend if backend in _FALLBACKS else "autograd_4gemm"


@lru_cache(maxsize=128, typed=True)
def _cached_config(level, fusion, limit, mode, product, reorder, layout):
    """Share frozen snapshots by value, never retaining a device or context."""
    return TritonConfig(level, fusion, limit, mode, product, reorder, layout)


def _resolve(global_fields, context_fields, device_fields, *, local=False):
    fields = global_fields
    if context_fields or device_fields:
        fields = {**global_fields, **(context_fields or {}), **(device_fields or {})}

    # Direct os.environ edits are live. Read only the unmasked inputs before
    # looking up the snapshot, including the distinction between None and unset.
    level = fields.get("triton_level")
    fusion = fields.get("fusion")
    if level is None or fusion is None:
        legacy = _backend() in _FALLBACKS
        if level is None:
            tier2 = "" if legacy else os.environ.get("TQ_TRITON_TIER2", "").strip().lower()
            level = 0 if legacy else 1 if tier2 in ("0", "false", "no", "off") else 2
        if fusion is None:
            flag = "" if legacy else os.environ.get("TQ_TRITON_FUSION", "").strip().lower()
            fusion = flag in ("1", "true", "yes", "on")
    limit = fields.get("max_fusion_gates", _UNSET)
    if limit is _UNSET:
        raw = os.environ.get("TQ_MAX_FUSION_GATES", "").strip().lower()
        limit = None if raw in ("", "none") else int(raw)
    mode = fields.get("memory_mode")
    if mode is None:
        mode = os.environ.get("TQ_MEMORY_MODE", "none")

    # SP-only context changes must not split ordinary fusion or replay queues.
    sp = {} if local else fields
    product = sp.get("sp_product_init", TritonConfig.sp_product_init)
    reorder = sp.get("sp_reorder", TritonConfig.sp_reorder)
    layout = sp.get("sp_layout", TritonConfig.sp_layout)

    # Keep warnings on every resolution. Scalar subclasses accepted by the
    # setters can carry arbitrary state, so never retain those in the cache.
    cacheable = (type(level) is int and (limit is None or type(limit) is int)
                 and type(mode) is str and type(layout) is str)
    build = _cached_config if cacheable and not (level < 2 and fusion) else TritonConfig
    return build(level, fusion, limit, mode, product, reorder, layout)


def resolve_triton_config(q_device=None, *, for_execution=True) -> TritonConfig:
    snapshot = _ACTIVE_SNAPSHOT.get()
    if snapshot is not None:
        return snapshot
    overrides = q_device.__dict__.get("_tq_triton_overrides") if q_device is not None else None
    local = for_execution and q_device is not None and q_device.__dict__.get("distributed") is False
    return _resolve(_GLOBAL_OVERRIDES, _CONTEXT_OVERRIDES.get(), overrides, local=local)


def get_triton_config(q_device=None) -> TritonConfig:
    """Include all configured fields, even when the device is not sharded."""
    return resolve_triton_config(q_device, for_execution=False)


def _merge(previous, triton_level, fusion, max_fusion_gates, memory_mode,
           sp_product_init, sp_reorder, sp_layout):
    fields = dict(previous or {})
    # Store explicit fields independently. A device can raise the effective
    # level even when a lower scope's fusion request cannot run at that level.
    for key, value, omitted in (("triton_level", triton_level, None), ("fusion", fusion, None),
                                ("max_fusion_gates", max_fusion_gates, _UNSET),
                                ("memory_mode", memory_mode, None),
                                ("sp_product_init", sp_product_init, None),
                                ("sp_reorder", sp_reorder, None),
                                ("sp_layout", sp_layout, None)):
        if value is not omitted:
            fields[key] = getattr(TritonConfig(**{key: value}), key)
    return fields


def _init_instance_config(instance, triton_level, fusion, max_fusion_gates, memory_mode,
                          sp_product_init, sp_reorder, sp_layout):
    # Leave plain modules and devices lazy: all settings are inherited at call time.
    if (triton_level is not None or fusion is not None or max_fusion_gates is not _UNSET
            or memory_mode is not None or sp_product_init is not None
            or sp_reorder is not None or sp_layout is not None):
        _set_instance_config(instance, triton_level, fusion, max_fusion_gates, memory_mode,
                             sp_product_init, sp_reorder, sp_layout)


def _set_instance_config(instance, triton_level, fusion, max_fusion_gates, memory_mode,
                         sp_product_init, sp_reorder, sp_layout):
    fields = _merge(instance.__dict__.get("_tq_triton_overrides"), triton_level, fusion,
                    max_fusion_gates, memory_mode, sp_product_init, sp_reorder, sp_layout)
    cfg = _resolve(_GLOBAL_OVERRIDES, _CONTEXT_OVERRIDES.get(), fields)
    instance.__dict__["_tq_triton_overrides"] = fields or None
    return _ACTIVE_SNAPSHOT.get() or cfg


def set_triton_config(*, triton_level=None, fusion=None, max_fusion_gates=_UNSET,
                      memory_mode=None, sp_product_init=None, sp_reorder=None, sp_layout=None) -> TritonConfig:
    global _GLOBAL_OVERRIDES
    fields = _merge(_GLOBAL_OVERRIDES, triton_level, fusion, max_fusion_gates, memory_mode,
                    sp_product_init, sp_reorder, sp_layout)
    cfg = _resolve(fields, _CONTEXT_OVERRIDES.get(), None)
    _GLOBAL_OVERRIDES = fields
    return _ACTIVE_SNAPSHOT.get() or cfg


def reset_triton_config() -> None:
    _GLOBAL_OVERRIDES.clear()


@contextmanager
def triton_config(*, triton_level=None, fusion=None, max_fusion_gates=_UNSET, memory_mode=None,
                  sp_product_init=None, sp_reorder=None, sp_layout=None):
    fields = _merge(_CONTEXT_OVERRIDES.get(), triton_level, fusion, max_fusion_gates, memory_mode,
                    sp_product_init, sp_reorder, sp_layout)
    token = _CONTEXT_OVERRIDES.set(fields)
    try:
        yield resolve_triton_config()
    finally:
        _CONTEXT_OVERRIDES.reset(token)


@contextmanager
def activate_config(cfg: TritonConfig):
    token = _ACTIVE_SNAPSHOT.set(cfg)
    try:
        yield cfg
    finally:
        _ACTIVE_SNAPSHOT.reset(token)
