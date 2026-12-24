"""Exercise complete PQC plan reuse, live input binding and gradient isolation.

CPU/Gloo: python test_circuit_cache.py --workers 1  (or --workers 2)
Accelerator: run directly or use torchrun --standalone --nproc-per-node=2.
"""
import argparse
from datetime import timedelta
import gc
from pathlib import Path
import sys
import tempfile
import weakref

import torch
import torch.distributed as dist

from test_state_parallel import Checks


def observed_call(layer, x, route=None):
    """Observe actual gate calls without hooks that could disable caching."""
    from torchquantum.distributed.engine import Shards
    from torchquantum.operator.op_types import Operator

    gate, enqueue = Operator.forward.__code__, Shards.enqueue.__code__
    walk, execute = Shards._walk.__code__, Shards.execute.__code__
    counts = {"gate_calls": 0, "enqueues": 0, "walks": 0}

    def count(frame, event, arg):
        if event == "call":
            if frame.f_code is gate:
                counts["gate_calls"] += 1
            elif frame.f_code is enqueue:
                counts["enqueues"] += 1
            elif frame.f_code is walk:
                counts["walks"] += 1
        elif route is not None and event == "return" and frame.f_code is execute:
            # Copy only scalars, before any backward replay or state read.
            sp = frame.f_locals["self"]
            route.update(order=list(sp.order))
            for key in ("layout_swaps", "transfers", "sent_bytes",
                        "product_gates", "reordered_gates"):
                route[key] = getattr(sp.link, key)

    previous = sys.getprofile()
    sys.setprofile(count)
    try:
        y = layer(x)
    finally:
        sys.setprofile(previous)
    return y, counts


def hit(layer, x, route=None):
    before = layer.circuit_cache_info()["hits"]
    y, counts = observed_call(layer, x, route)
    info = layer.circuit_cache_info()
    assert info["hits"] == before + 1 and info["size"] > 0, info
    assert not any(counts.values()), counts
    return y


def layers(c, *, wires=4, blocks=1, tied=False, **config):
    from model.models import PQCLayer

    ordinary = PQCLayer(wires, blocks, **config).to(c.device)
    cached = PQCLayer(wires, blocks, circuit_cache=True, **config).to(c.device)
    cached.load_state_dict(ordinary.state_dict(), strict=True)
    if tied:
        for layer in (ordinary, cached):
            # One trainable scalar appears in two gates across the encoder.
            layer.vqc_blocks[-1].ry_layer.ops_all[2].params = (
                layer.vqc_blocks[0].rz_layer.ops_all[0].params)
    return ordinary, cached


def train_case(c, **options):
    eager, cached = layers(c, **options)
    queued = eager.distributed and (c.world > 1 or options.get("sp_product_init", False))
    route, expected_route = {}, {}
    optimizers = [torch.optim.SGD(layer.parameters(), lr=.025) for layer in (eager, cached)]
    inputs = [torch.randn(3, eager.n_wires).to(c.device) for _ in range(3)]
    weights = [torch.randn_like(x, device="cpu").to(c.device) for x in inputs]
    # Accumulate two independent graphs before one backward, then execute
    # the same plan with changed input, trainable angles and encoder scales.
    for indices in ((0, 1), (2,)):
        for opt in optimizers:
            opt.zero_grad(set_to_none=True)
        pairs, losses = [], [0, 0]
        for i in indices:
            x = inputs[i].clone().requires_grad_()
            other = inputs[i].clone().requires_grad_()
            pairs.append((x, other))
            if i == 0:
                expected = eager(x)
                actual = cached(other)
                info = cached.circuit_cache_info()
                assert info["misses"] == 1 and info["size"] == 1, info
            elif i == 1:
                expected, calls = observed_call(eager, x, expected_route)
                actual = hit(cached, other, route)
                assert calls["gate_calls"] > 0, calls
                assert bool(calls["enqueues"]) == bool(calls["walks"]) == queued, calls
                assert route == expected_route and bool(route) == queued, (route, expected_route)
            else:
                expected = eager(x)
                actual = hit(cached, other)
            c.check(("first", "hit", "updated")[i], actual, expected, 2e-5)
            for j, output in enumerate((expected, actual)):
                losses[j] = losses[j] + (output.sin() * weights[i]).sum()
        for loss in losses:
            loss.backward()
        for x, other in pairs:
            c.check("input_grad", other.grad, x.grad, 3e-5)
        expected = dict(eager.named_parameters())
        actual = dict(cached.named_parameters())
        assert expected.keys() == actual.keys()
        for key, p in actual.items():
            assert p.grad is not None and expected[key].grad is not None, key
            kind = "scale_grad" if key.endswith("n_lamda") else "angle_grad"
            c.check(kind, p.grad, expected[key].grad, 3e-5)
        for opt in optimizers:
            opt.step()
        for key, p in actual.items():
            c.check("sgd", p, expected[key], 2e-5)
    info = cached.circuit_cache_info()
    assert info["hits"] == 2 and info["fallbacks"] == 0, info
    assert info["sp_builds"] == int(queued) and info["sp_hits"] == 2 * int(queued), info
    assert info["sp_fallbacks"] == 0, info
    if (c.device.type == "cuda" and options.get("fusion")
            and options.get("memory_mode", "none") == "none"):
        assert info["fusion_builds"] > 0 and info["fusion_hits"] == 2 * info["fusion_builds"], info
    assert cached.state_dict().keys() == eager.state_dict().keys()
    c.local_cases.append(dict(**options, cache=info, route=route, uncached_calls=calls))


def transitions(c, distributed):
    eager, cached = layers(c, distributed=distributed)

    # Include a singleton rollout and a fresh batch. The first call in each
    # context can select a distinct plan or reuse a compatible one.
    for b, grad, level in ((1, False, 2), (5, False, 2), (5, True, 2), (5, True, 0)):
        for layer in (eager, cached):
            layer.set_triton_config(triton_level=level)
        with torch.set_grad_enabled(grad):
            for j in range(2):
                x = torch.randn(b, 4).to(c.device).requires_grad_(grad)
                other = x.detach().clone().requires_grad_(grad)
                ref = eager(x)
                y = hit(cached, other) if j else cached(other)
                assert y.requires_grad == grad
                c.check("switch", y, ref, 2e-5)
                if grad:
                    dx, = torch.autograd.grad(ref.sum(), x)
                    dy, = torch.autograd.grad(y.sum(), other)
                    c.check("switch_input_grad", dy, dx, 3e-5)

    # Switching off must restore real gate calls, also serving as a positive
    # control for the profiler used to detect per-gate calls on cache hits.
    cached.circuit_cache = False
    x = torch.randn(3, 4).to(c.device)
    with torch.no_grad():
        result, calls = observed_call(cached, x)
        assert calls["gate_calls"] > 0, calls
        assert bool(calls["enqueues"]) == (distributed and c.world > 1), calls
        c.check("disabled", result, eager(x), 2e-5)
    cached.circuit_cache = True
    cached.clear_circuit_cache()
    assert cached.circuit_cache_info()["size"] == 0
    # Reuse after a strict weight reload. No input or graph should be owned
    # by the persistent plan after a complete training call.
    with torch.no_grad():
        for p in eager.parameters():
            p.add_(.11)
    prior = cached.circuit_cache_info()["misses"]
    first = x.clone().requires_grad_()
    old = weakref.ref(first)
    cached(first).sum().backward()
    assert cached.circuit_cache_info()["misses"] == prior + 1
    del first
    gc.collect()
    assert old() is None, "cached plan retained the previous input"
    cached.load_state_dict(eager.state_dict(), strict=True)
    new = x.clone().requires_grad_()
    c.check("reload", cached(new), eager(x), 2e-5)
    c.check("reload_hit", hit(cached, new), eager(x), 2e-5)
    for layer in (eager, cached):
        layer.vqc_blocks[0].rz_layer.ops_all[0].inverse = True
    prior = cached.circuit_cache_info()["misses"]
    c.check("mutation", cached(new), eager(x), 2e-5)
    assert cached.circuit_cache_info()["misses"] == prior + 1
    calls_hook = []
    with cached.H_layer.register_forward_hook(lambda *args: calls_hook.append(1)):
        c.check("hook", cached(new), eager(x), 2e-5)
    assert calls_hook == [1] and cached.circuit_cache_info()["fallbacks"] == 1
    c.cases.append(dict(distributed=distributed, uncached_calls=calls,
                        cache=cached.circuit_cache_info()))


def direct_api(c):
    import torchquantum as tq
    from torchquantum.circuit_cache import CircuitCache

    cache = CircuitCache()
    # Same structure, live non-leaf arguments. Changing their alias relation
    # must never turn the two independent angles into a tied pair on replay.
    for level, tied, capture in ((2, True, True), (2, True, False), (2, False, True),
                                 (0, False, True), (2, False, False)):
        data = torch.randn(3).to(c.device)

        def circuit(use_cache):
            q = tq.QuantumDevice(2, bsz=3, device=c.device, triton_level=level)
            x = data.clone().requires_grad_()
            a = x.sin()
            b = a if tied else x * .4
            calls = []

            def emit():
                calls.append(1)
                q.ry(0, a)
                q.cnot([0, 1])
                q.rx(1, b, inverse=True)

            if use_cache:
                assert cache.run(q, (a, b), emit, structure="three")
                assert len(calls) == int(capture)
            else:
                emit()
            y = q.get_states_1d()
            dx, = torch.autograd.grad((y.real + .4 * y.imag).sum(), x)
            return y, dx

        ref, dx = circuit(False)
        got, dy = circuit(True)
        c.check("api_state", got, ref)
        c.check("api_grad", dy, dx)
    assert cache.info()["hits"] == 2
    cache.clear()

    # Touch the oldest key before filling the cache past capacity.
    def visit(key, capture):
        q = tq.QuantumDevice(2, device=c.device)
        calls = []

        def emit():
            calls.append(1)
            q.h(0)

        assert cache.run(q, (), emit, structure=key)
        assert len(calls) == int(capture)

    limit = cache.info()["maxsize"]
    for i in range(limit):
        visit(i, True)
    visit(0, False)
    visit(limit, True)
    visit(0, False)
    visit(1, True)
    assert cache.info()["size"] == limit
    cache.clear()

    # The first gate must not run twice if the unbound angle forces fallback.
    q = tq.QuantumDevice(2, device=c.device)
    theta = torch.tensor([.7], device=c.device)
    start = q.get_states_1d().clone()

    def unbound():
        q.h(0)
        q.ry(1, theta * .5)

    assert not cache.run(q, (theta,), unbound)
    assert not q.record_op and not q.has_pending
    assert cache.info()["size"] == 0 and cache.info()["fallbacks"] == 1
    c.check("api_fallback", q.get_states_1d(), start, 0)
    unbound()
    ref = tq.QuantumDevice(2, device=c.device)
    ref.h(0)
    ref.ry(1, theta * .5)
    c.check("api_eager", q.get_states_1d(), ref.get_states_1d())


def run(device, args):
    import torchquantum as tq

    torch.manual_seed(2317)
    c = Checks(device, args)
    assert c.world in (1, 2)
    with tq.triton_config(triton_level=2, fusion=False, max_fusion_gates=None,
                          sp_layout="lookahead", sp_product_init=False,
                          sp_reorder=False, memory_mode="none"):
        if c.world == 1:
            direct_api(c)
        for distributed in ((False, True) if c.world == 1 else (True,)):
            train_case(c, distributed=distributed)
            train_case(c, distributed=distributed, fusion=True, max_fusion_gates=3,
                       sp_product_init=distributed, sp_reorder=distributed)
            train_case(c, distributed=distributed, blocks=2, tied=True,
                       triton_level=1, sp_layout="dynamic")
            for mode in ("none", "checkpoint", "adjoint"):
                train_case(c, distributed=distributed, fusion=True, memory_mode=mode,
                           sp_product_init=distributed, sp_reorder=distributed,
                           sp_layout="lookahead", wires=10 if mode == "none" else 4)
            if distributed:
                train_case(c, distributed=True, sp_layout="restore", triton_level=0)
            transitions(c, distributed)
    c.finish()


def worker(rank, size, uri, args, device=torch.device("cpu")):
    dist.init_process_group("gloo", init_method=uri, rank=rank, world_size=size,
                            timeout=timedelta(seconds=180))
    try:
        run(device, args)
    finally:
        dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, choices=(1, 2), help="local CPU/Gloo workers")
    parser.add_argument("--json")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as temp:
        uri = (Path(temp) / "store").as_uri()
        if args.workers:
            torch.multiprocessing.spawn(worker, (args.workers, uri, args), nprocs=args.workers)
        else:
            from model.distributed import training_runtime
            with training_runtime() as rt:
                if rt.world_size == 1:
                    worker(0, 1, uri, args, rt.device)
                else:
                    run(rt.device, args)


if __name__ == "__main__":
    main()
