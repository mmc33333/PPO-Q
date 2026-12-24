"""Check single-shard direct execution and multi-shard queued execution.

CPU: python test_sp_direct.py --workers 2 --json direct.json
Accelerators: run directly for one shard or via torchrun for two shards.
"""
import argparse
from contextlib import ExitStack
from datetime import timedelta
from pathlib import Path
import tempfile
from unittest.mock import patch

import torch
import torch.distributed as dist

from test_state_parallel import Checks, data


def compare_execution(c, layout, level, matrix):
    import torchquantum as tq
    from torchquantum.distributed import readout

    # Supplying a *local* input avoids counting a separate full-state gradient
    # reduction as a gate parameter reduction. Use identical data on every rank.
    x = data(3, 4).flatten(1)
    weights = torch.randn(3, 4)
    params = [torch.tensor([.17]), torch.tensor([.21, -.33, .52]),
              torch.tensor([-.38]), torch.tensor([[.27, .56, .14]])]
    if matrix:
        params.append(torch.tensor([[.6, .8j], [.8j, .6]]))

    def circuit(sharded):
        device = c.device if sharded else torch.device("cpu")
        q = tq.QuantumDevice(4, bsz=3, device=device, distributed=sharded,
                             triton_level=level if sharded else 0, sp_layout=layout)
        state = (c.slice(x) if sharded else x).to(device).clone().requires_grad_()
        q.set_states(state)
        p = [t.to(device).clone().requires_grad_() for t in params]
        # The same scalar and per-example tensor occur on multiple gates, plus
        # a non-leaf angle, an inverse, a rank control and a rank target.
        ops = [("cry", [0, 2], p[0], True), ("ry", 3, p[1], False),
               ("rz", 0, p[2], False), ("ry", 0, p[0], False),
               ("cnot", [3, 0], None, False), ("u3", 2, p[3], True),
               ("rx", 1, p[1], True), ("ry", 3, p[2] * .7, False)]
        if matrix:
            ops.append(("qubitunitaryfast", 2, p[4], False))
        with ExitStack() as checks:
            if sharded:
                queued = c.world > 1
                gather = checks.enter_context(patch.object(dist, "all_gather", wraps=dist.all_gather))
                dispatch = checks.enter_context(patch.object(q._sp, "_dispatch", wraps=q._sp._dispatch))
                if not queued:
                    checks.enter_context(patch.object(readout, "_marginals",
                                                      side_effect=AssertionError("SP readout")))
            for i, (name, wires, param, inverse) in enumerate(ops, 1):
                getattr(q, name)(wires, params=param, inverse=inverse)
                if sharded:
                    assert len(q._sp.queue) == (i if queued else 0), (layout, name, i)
                    dispatch.assert_not_called()
                    gather.assert_not_called()
                    assert q._sp.link.transfers == 0
            z = tq.MeasureAll(tq.PauliZ)(q)
            if sharded:
                assert not q._sp.queue
                assert dispatch.call_count == (len(ops) if queued else 0)
                assert gather.call_count == int(queued), "check configuration once per segment"
                assert (q._sp.link.transfers > 0) == queued
                if layout == "restore":
                    assert not q._sp.swaps
        # A subsequent state read may separately restore a noncanonical layout.
        return z, q.get_states_1d(), (z * weights.to(device)).sum(), [state, *p]

    ref_z, ref_x, ref_loss, ref_inputs = circuit(False)
    ref_grads = torch.autograd.grad(ref_loss, ref_inputs)
    z, state, loss, inputs = circuit(True)
    c.check("z", z, ref_z)
    c.check("state", state, c.slice(ref_x))

    # Count only parameter SUMs. The forward readout, state exchanges and
    # process-group checks have different semantics and are not part of this.
    sizes = []
    original = dist.all_reduce

    def count(tensor, *args, **kwargs):
        sizes.append(tensor.numel())
        return original(tensor, *args, **kwargs)

    # 1 + 3 + 1 + 3 + 1 real angles. A trainable complex matrix adds one
    # separate bucket of 4 complex values transported as 8 real scalars.
    expected = ([] if c.world == 1 else [8, 9] if matrix else [9])
    for method in ("grad", "backward"):
        sizes.clear()
        with patch.object(dist, "all_reduce", count):
            if method == "grad":
                grads = torch.autograd.grad(loss, inputs, retain_graph=True)
            else:
                loss.backward()
                grads = [t.grad for t in inputs]
        assert sorted(sizes) == expected, (layout, method, sizes, expected)
        c.check("input_grad", grads[0], c.slice(ref_grads[0]))
        for grad, ref in zip(grads[1:], ref_grads[1:]):
            c.check("matrix_grad" if ref.is_complex() else "angle_grad", grad, ref, 2e-5)
    c.local_cases.append(dict(layout=layout, level=level, matrix=matrix,
                              parameter_all_reduce_sizes=sorted(sizes)))


def transitions(c):
    import torchquantum as tq

    # Context changes do not flush the device proactively. Both directions
    # must preserve the order and the gradient of the already submitted gates.
    def circuit(sharded, options):
        device = c.device if sharded else torch.device("cpu")
        q = tq.QuantumDevice(4, device=device, distributed=sharded)
        p = torch.tensor([.24], device=device, requires_grad=True)
        q.ry(0, p)
        if sharded:
            assert len(q._sp.queue) == int(c.world > 1)
        with tq.triton_config(**options):
            q.cnot([0, 2])
            q.rx(2, p, inverse=True)
            if sharded:
                assert len(q._sp.queue) == 2, options
        q.ry(0, p)
        if sharded:
            assert len(q._sp.queue) == int(c.world > 1)
        z = tq.MeasureAll(tq.PauliZ)(q)
        if sharded:
            assert not q._sp.queue
        return z, torch.autograd.grad(z.sum(), p)[0]

    ref = circuit(False, {})
    configs = [dict(sp_product_init=True), dict(sp_reorder=True), dict(fusion=True),
               dict(memory_mode="checkpoint"), dict(memory_mode="adjoint")]
    if c.world == 2:
        configs.append(dict(sp_layout="lookahead"))
    for opts in configs:
        z, grad = circuit(True, opts)
        c.check("switch_z", z, ref[0])
        c.check("switch_grad", grad, ref[1])
        c.cases.append(opts)

    # Replacing a state must discard both pending parameter edges and layouts.
    q = tq.QuantumDevice(4, device=c.device, distributed=True)
    old = torch.tensor([.7], device=c.device, requires_grad=True)
    q.ry(0, old)
    assert len(q._sp.queue) == int(c.world > 1)
    q.reset_states(1)
    assert not q._sp.queue and not q._sp.swaps
    with torch.no_grad():
        q.x(0)
        assert len(q._sp.queue) == int(c.world > 1)
        z = tq.MeasureAll(tq.PauliZ)(q)
        assert not q._sp.queue
        c.check("reset", z, torch.tensor([[-1., 1., 1., 1.]]))
        assert not z.requires_grad
    q.reset_states(1)
    new = torch.tensor([-.42], device=c.device, requires_grad=True)
    q.ry(0, new)
    assert len(q._sp.queue) == int(c.world > 1)
    transfers = q._sp.link.transfers
    q.get_states_1d()
    assert not q._sp.queue and not q._sp.swaps
    assert (q._sp.link.transfers > transfers) == (c.world > 1)
    tq.MeasureAll(tq.PauliZ)(q).sum().backward()
    assert old.grad is None
    c.check("new_grad", new.grad, -new.sin())


def run(device, args):
    import torchquantum as tq

    torch.manual_seed(713)
    c = Checks(device, args)
    assert c.world in (1, 2)
    with tq.triton_config(triton_level=2, fusion=False, max_fusion_gates=None,
                          sp_layout="dynamic", sp_product_init=False, sp_reorder=False,
                          memory_mode="none"):
        for layout in ("restore", "dynamic", "lookahead"):
            for level in (0, 1, 2):
                compare_execution(c, layout, level, matrix=False)
            compare_execution(c, layout, 2, matrix=True)
        transitions(c)
    c.finish()


def worker(rank, size, uri, args, device=torch.device("cpu")):
    dist.init_process_group("gloo",
                            init_method=uri, rank=rank, world_size=size, timeout=timedelta(seconds=120))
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
