"""Two-rank local gate routing. Run via test_state_parallel.py."""
from collections import Counter
from importlib import import_module
from unittest.mock import patch

import torch
import torch.distributed as dist

from test_state_parallel import data, native
import torchquantum as tq

gw = import_module("torchquantum.functional.gate_wrapper")

# level, memory mode, contraction, fusion, shared angles, reverse circuit
CONFIGS = (
    (0, "none",       "bmm",    False, False, False),
    (1, "checkpoint", "bmm",    False, True,  True),
    (2, "none",       "einsum", False, True,  False),
    (2, "none",       "bmm",    True,  False, True),
    (2, "checkpoint", "bmm",    False, False, False),
    (2, "adjoint",    "bmm",    False, True,  True),
)


def _run(c, batch, circuit, required):
    # Rank bit q0 is fixed. Disable prefix and reordering to isolate dispatch.
    b, n = 3, 8
    for level, mode, method, fusion, shared, inverse in CONFIGS:
        q = tq.QuantumDevice(n, bsz=b, device=c.device, distributed=True,
                             triton_level=level, fusion=fusion, memory_mode=mode,
                             sp_product_init=False, sp_reorder=False)
        x = data(b, n).requires_grad_()
        target = data(b, n)
        local = c.slice(x.detach()).to(c.device).clone().requires_grad_()
        q.set_states(local)
        ref, cpu, shard = x, [x], [local]
        gates = circuit[::-1] if inverse else circuit
        ops = []
        for name, wires, size in gates:
            p = angle = None
            if size:
                p = torch.randn(1 if shared else b, size).requires_grad_()
                angle = p.detach().to(c.device).clone().requires_grad_()
                cpu.append(p)
                shard.append(angle)
            # Full original gate, before any control substitution or sign change.
            mat = gw._build_gate_matrix(name, tq.functional.mat_dict[name], p, len(wires), inverse)
            ref = native(ref, mat, wires)
            ops.append((name, wires, angle))

        hits = Counter()
        apply = gw.try_apply_registered_triton_gate

        def record(tensor, is_density, name, wires, params, inverse):
            out = apply(tensor, is_density, name, wires, params, inverse)
            if out is not None:
                hits[name] += 1
            return out

        # Count successful dispatches only, excluding backward replay. Each
        # ordinary local gate below is isolated by a sharded operation.
        with patch.object(gw, "try_apply_registered_triton_gate", record), \
             patch.object(gw.tier3, "triton_apply_small_tape",
                          wraps=gw.tier3.triton_apply_small_tape) as fused:
            for name, wires, angle in ops:
                getattr(tq.functional, name)(q, wires=wires, params=angle, n_wires=len(wires),
                                             inverse=inverse, comp_method=method)
            state = q.get_states_1d()
        specialized = (level == 2 and method == "bmm" and c.device.type == "cuda"
                       and gw.is_triton_available())
        if (Counter(required[c.rank]) - hits if specialized else hits) or fused.call_count:
            raise AssertionError((batch, c.rank, level, mode, method, hits, fused.call_count))

        prefix = f"local_{batch}"
        c.check(prefix + "_state", state, c.slice(ref))
        want = torch.autograd.grad((ref * target.conj()).real.sum(), cpu)
        dy = c.slice(target).to(c.device)
        got = torch.autograd.grad((state * dy.conj()).real.sum(), shard)
        c.check(prefix + "_dx", got[0], c.slice(want[0]))
        for actual, expected in zip(got[1:], want[1:]):
            c.check(prefix + "_dtheta", actual, expected)

        # Only rank zero writes the report. Preserve hits from both ranks,
        # including gates enabled only by the high control bit being one.
        keys = sorted(set(required[0] + required[1] + ["i"]))
        counts = torch.zeros(2, len(keys), device=c.device, dtype=torch.int32)
        counts[c.rank] = torch.tensor([hits[k] for k in keys], device=c.device)
        dist.all_reduce(counts)
        c.local_cases.append(dict(
            batch=batch, level=level, memory_mode=mode, method=method, fusion=fusion,
            inverse=inverse, shared=shared, specialized=specialized,
            gates=[name for name, _, _ in ops], gradient_checks=len(got),
            small_tape_calls=fused.call_count,
            hits_by_rank=[{k: v for k, v in zip(keys, row) if v} for row in counts.tolist()]))
    c.print("local", batch, len(CONFIGS), "configurations passed")


def check_permutations(c):
    # Five local controls remain on each active branch.
    _run(c, "permutations", [
        ("ry", [1], 1), ("multicnot", [0, 3, 6, 5, 2, 4, 1], 0),
        ("rz", [1], 1), ("multixcnot", [3, 0, 1, 5, 4, 6, 7], 0),
        ("cnot", [0, 3], 0),
    ], (["ry", "rz", "multixcnot"], ["ry", "rz", "multicnot", "paulix"]))


def check_phases(c):
    # q0 flips the parity angle. RZ on q0 is a different scalar on each rank.
    common = ["ry", "rz", "globalphase", "globalphase", "multirz", "multirz"]
    _run(c, "phases", [
        ("ry", [3], 1), ("cz", [0, 3], 0), ("rz", [3], 1),
        ("multirz", [4, 0, 5, 1], 1), ("multirz", [1, 2, 6], 1),
        ("rz", [0], 1), ("globalphase", [], 1),
    ], (common, common + ["pauliz"]))


def check_controls(c):
    # Every trainable gate is inactive on rank zero. Its gradients must
    # nevertheless include the other rank's contribution, even during replay.
    _run(c, "controls", [
        ("cry", [0, 1], 1), ("cy", [0, 1], 0), ("crx", [0, 3], 1),
        ("cu3", [0, 5], 3), ("cswap", [0, 5, 1], 0),
    ], (["ry", "rx", "u3"], ["ry", "pauliy", "rx", "u3", "swap"]))


def check_local(c, batch=None):
    checks = {"permutations": check_permutations, "phases": check_phases,
              "controls": check_controls}
    with torch.random.fork_rng(devices=[]):
        for name in checks if batch is None else [batch]:
            torch.random.default_generator.manual_seed(771)
            checks[name](c)
