"""Benchmarks for single-state sharding. Run once per world size with torchrun."""
import argparse
from contextlib import contextmanager, ExitStack
import gc
import json
from pathlib import Path
import statistics
import sys
import time

from main import add_sp_options

sys.path.insert(0, str(Path(__file__).resolve().parent / "third_party" / "torchquantum"))


@contextmanager
def trace_link():
    from torchquantum.distributed.communication import Link
    current = []
    original = Link.__init__

    def track(link, *args, **kwargs):
        original(link, *args, **kwargs)
        current.append(link)
    Link.__init__ = track
    try:
        yield current
    finally:
        Link.__init__ = original


@contextmanager
def trace_fusion():
    """Count the first warmup's actual kernel calls, including any backward replay."""
    from unittest.mock import patch
    from torchquantum.functional import triton_tier2_gates as tier2, triton_tier3_fusion as tier3

    counts = {}

    def counter(fn, name):
        def call(*args, **kwargs):
            counts[name] = counts.get(name, 0) + 1
            return fn(*args, **kwargs)
        return call

    with ExitStack() as stack:
        for module, name in ((tier3, "triton_apply_small_tape"), (tier3, "triton_apply_cz_sequence"),
                             (tier2, "triton_apply_cx_sequence"), (tier2, "triton_apply_ry_rz_pair")):
            stack.enter_context(patch.object(module, name, counter(getattr(module, name), name)))
        yield counts


def analytic_one_block(layer, inputs, target):
    """Independent double-precision Z and derivatives for one CZ ring.

    Conjugating X_i or Y_i by CZs adds Z on each neighbour. Prior to that
    ring the state is a product, so Pauli string expectations factorise.
    Never called by the simulator or inside its timed region.
    """
    import torch
    assert layer.n_blocks == 1 and layer.n_wires >= 3
    x = inputs.detach().cpu().double().requires_grad_()
    params = {k: p.detach().cpu().double().requires_grad_() for k, p in layer.named_parameters()}

    def angles(block, axis):
        return torch.stack([params[f"vqc_blocks.{block}.{axis}_layer.ops_all.{w}.params"].reshape(())
                            for w in range(layer.n_wires)])

    a, b = angles(0, "rz"), angles(0, "ry")
    c, d = angles(1, "rz"), angles(1, "ry")
    xx, yy, zz = a.cos() * b.cos(), a.sin(), -a.cos() * b.sin()
    neighbours = zz.roll(1) * zz.roll(-1)
    xx, yy = xx * neighbours, yy * neighbours
    first = torch.tanh(params["dqc_blocks.0.encoder1.n_lamda"] * x)
    second = torch.tanh(params["dqc_blocks.0.encoder2.n_lamda"] * x) + c
    xx, zz = first.cos() * xx + first.sin() * zz, -first.sin() * xx + first.cos() * zz
    xx = second.cos() * xx - second.sin() * yy
    final = -d.sin() * xx + d.cos() * zz
    grads = torch.autograd.grad((final * target.cpu().double()).sum(), (x, *params.values()))
    return final.detach(), torch.cat([g.flatten() for g in grads])


def benchmark(rt, args, n, batch, mode, grad, links):
    import torch
    import torchquantum as tq
    from model.models import PQCLayer

    device, world = rt.device, rt.world_size
    cuda = device.type == "cuda"
    torch.manual_seed(42)
    gc.collect()
    if cuda:
        torch.cuda.empty_cache()
    width = n - (world.bit_length() - 1)
    raw_mib = 8 * batch * (1 << width) / 2**20
    limit = getattr(args, "max_fusion_gates", None)
    layer = PQCLayer(n, args.blocks, triton_level=args.level, fusion=args.fusion,
                     max_fusion_gates=tq.backend_config._UNSET if limit is None else limit,
                     memory_mode=mode, distributed=world > 1 or args.one_shard,
                     circuit_cache=getattr(args, "circuit_cache", False),
                     sp_product_init=getattr(args, "sp_product_init", None),
                     sp_reorder=getattr(args, "sp_reorder", None),
                     sp_layout=getattr(args, "sp_layout", None))
    config = layer.execution_config(device, grad=grad)
    requested = config["requested_config"]
    settings = dict(n=n, b=batch, mode=mode, grad=grad, world=world, shard_mib=raw_mib,
                    blocks=args.blocks, level=args.level, fusion=args.fusion, one_shard=args.one_shard,
                    sp_product_init=requested["sp_product_init"], sp_reorder=requested["sp_reorder"],
                    sp_layout=requested["sp_layout"], max_fusion_gates=requested["max_fusion_gates"],
                    local_wires=width, warmup=args.warmup, repeats=args.repeats, seed=42, **config)
    if layer.circuit_cache:
        settings["circuit_cache"] = True
    if cuda:
        free, _ = torch.cuda.mem_get_info(device)
        minimum = min(item.item() for item in rt.gather(torch.tensor([free // (2**20)], device=device)))
        if minimum < args.reserve + args.buffers * raw_mib:
            return dict(skipped=True, free_mib=minimum, **settings)
    layer.to(device)
    x = torch.randn(batch, n).to(device).requires_grad_(grad)
    weight = torch.randn(batch, n).to(device)

    def call():
        layer.zero_grad(set_to_none=True)
        x.grad = None
        with torch.set_grad_enabled(grad):
            y = layer(x)
            loss = (y * weight).sum()
            if grad:
                loss.backward()
        return y.detach()

    fusion_calls = None
    if args.warmup:
        with trace_fusion() as fusion_calls:
            call()
        for _ in range(args.warmup - 1):
            call()
    if layer.circuit_cache:
        settings["warmup_circuit_cache_info"] = dict(layer.circuit_cache_info())
    rt.synchronize()
    rt.barrier()
    links.clear()
    if cuda:
        torch.cuda.reset_peak_memory_stats(device)
    times = []
    for _ in range(args.repeats):
        rt.barrier()
        rt.synchronize()
        t0 = time.perf_counter()
        y = call()
        rt.synchronize()
        times.append((time.perf_counter() - t0) * 1000)
    peak = torch.cuda.max_memory_allocated(device) / 2**20 if cuda else 0.
    reserve = torch.cuda.max_memory_reserved(device) / 2**20 if cuda else 0.
    sent = sum(it.sent_bytes for it in links) / (2**20 * args.repeats)
    exchanges = sum(it.transfers for it in links) / args.repeats
    # Sum all links created by the timed calls. A single layer may use more
    # than one link. Forward scheduling counts exclude autograd exchanges.
    counts = {name: sum(getattr(it, name) for it in links) / args.repeats
              for name in ("product_gates", "reordered_gates", "layout_swaps")}
    if grad:
        if not all(p.grad is not None and torch.isfinite(p.grad).all() for p in layer.parameters()):
            raise RuntimeError("Missing or non-finite PQC gradient")
        if not torch.isfinite(x.grad).all():
            raise RuntimeError("Non-finite input gradient")
        gradients = torch.cat([x.grad.flatten(), *(p.grad.flatten() for p in layer.parameters())])
    if not torch.isfinite(y).all():
        raise RuntimeError("Invalid measurement")
    vals = rt.gather(torch.tensor([*times, peak, reserve, sent, exchanges], device=device))
    worst = torch.stack(vals).max(0).values.tolist()
    t = worst[:-4]
    result = dict(**settings, **counts, warmup_fusion_calls=fusion_calls,
                  measured_ms=t, median_ms=statistics.median(t), peak_mib=worst[-4],
                  reserved_mib=worst[-3], sent_mib=worst[-2], exchanges=worst[-1],
                  state_dtype=str(tq.macro.C_DTYPE), measurement_dtype=str(y.dtype),
                  gradient_dtype=str(gradients.dtype) if grad else None)
    if layer.circuit_cache:
        result["circuit_cache_info"] = layer.circuit_cache_info()
    if rt.primary:
        result.update(z=y.cpu().tolist(), gradients=gradients.cpu().tolist() if grad else None)
    if rt.primary and args.blocks == 1 and n >= 3:
        z_ref, grad_ref = analytic_one_block(layer, x, weight)
        result["z_abs_error"] = (y.cpu().double() - z_ref).abs().max().item()
        if grad:
            delta = gradients.cpu().double() - grad_ref
            result["grad_abs_error"] = delta.abs().max().item()
            result["grad_relative_l2"] = (delta.norm() / grad_ref.norm().clamp_min(1e-12)).item()
        # Catch bad wire permutations before presenting any timing as a
        # comparable result. Report rounding errors separately for all paths.
        if not torch.allclose(y.cpu().double(), z_ref, rtol=1e-3, atol=1e-3):
            raise AssertionError(f"Large analytical readout error: {result['z_abs_error']}")
        if grad and result["grad_relative_l2"] > 1e-2:
            raise AssertionError(f"Large analytical gradient error: {result['grad_relative_l2']}")
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", nargs="+", default=["4x64", "18x64", "20x16"])
    parser.add_argument("--modes", nargs="+", default=["none"], choices=("none", "checkpoint", "adjoint"))
    parser.add_argument("--forward-only", action="store_true")
    parser.add_argument("--one-shard", action="store_true",
                        help="Run the sharding scheduler on one card to isolate algorithmic speedup")
    add_sp_options(parser)
    parser.add_argument("--blocks", type=int, default=1)
    parser.add_argument("--level", type=int, choices=(0, 1, 2), default=2)
    parser.add_argument("--fusion", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--max-fusion-gates", type=int, help="Override TQ_MAX_FUSION_GATES")
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--reserve", type=int, default=4096, help="Leave this much free HBM in MiB")
    parser.add_argument("--buffers", type=float, default=0,
                        help="Conservative estimate of live shard-sized allocations per rank")
    parser.add_argument("--jsonl", required=True)
    args = parser.parse_args()
    if args.warmup < 0 or args.repeats < 1:
        parser.error("Require --warmup >= 0 and --repeats >= 1")
    from model.distributed import training_runtime
    import torch.distributed as dist
    with training_runtime() as rt, trace_link() as links, ExitStack() as stack:
        if args.one_shard:
            if rt.world_size != 1:
                parser.error("--one-shard requires one process")
            import tempfile
            uri = (Path(stack.enter_context(tempfile.TemporaryDirectory())) / "store").as_uri()
            dist.init_process_group("gloo", rank=0, world_size=1, init_method=uri)
            stack.callback(dist.destroy_process_group)
        if rt.device.type == "cuda" and args.reserve > 0:
            # One process per card. Bound the caching allocator itself. The
            # measurement-only estimates above do not constrain reserved blocks.
            import torch
            free, total = torch.cuda.mem_get_info(rt.device)
            allowed = free - args.reserve * 2**20
            if allowed <= 0:
                raise MemoryError("Insufficient free memory for this run")
            torch.cuda.set_per_process_memory_fraction(allowed / total, device=rt.device)
        for case in args.cases:
            n, batch = map(int, case.split("x"))
            for mode in args.modes:
                if rt.primary:
                    print("START", rt.world_size, n, batch, mode, flush=True)
                result = benchmark(rt, args, n, batch, mode, not args.forward_only, links)
                if rt.primary:
                    with open(args.jsonl, "a", encoding="utf-8") as log:
                        log.write(json.dumps(result, allow_nan=False) + "\n")
                    print({k: v for k, v in result.items()
                           if k not in ("z", "gradients", "measured_ms")}, flush=True)


if __name__ == "__main__":
    main()
