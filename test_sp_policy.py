"""Two-rank SP policy checks. Run test_state_parallel.py --workers 2 --suites policy."""
from itertools import product
from unittest.mock import patch

import torch
import torch.distributed as dist


# Entries are (gate, wires, angle index or None, inverse). Reuse the same
# scalar on several wires and combine it with a per-example parameter.
def rotation(name, w, idx=0, inverse=False):
    return name, (w,), idx, inverse


def fixed(name, *wires):
    return name, wires, None, False


PREFIX = ([fixed("hadamard", w) for w in range(3)]
          + [rotation("rz", w, 0, True) for w in range(3)]
          + [rotation("ry", w, 1) for w in range(3)])
LAYOUT = [rotation("ry", 0), rotation("rx", 0, 1, True), fixed("hadamard", 1),
          rotation("ry", 0)]
BARRIER = fixed("cnot", 0, 2)
MIXED = [rotation("ry", 1), rotation("rx", 2, 1), rotation("rz", 1, 0, True),
         BARRIER, rotation("ry", 0), rotation("rx", 2, 1), rotation("rz", 0)]


def oracle(ops, x, p):
    """Three-wire CPU complex128 reference, independent of TorchQuantum."""
    from test_state_parallel import native
    state = x.reshape(-1, 2, 2, 2)
    eye = torch.eye(2, dtype=torch.complex128)
    pauli = dict(rx=eye.flip(0), ry=torch.tensor([[0, -1j], [1j, 0]]),
                 rz=torch.diag(torch.tensor([1., -1.])))
    fixed_matrices = dict(hadamard=eye.new_tensor([[1, 1], [1, -1]]) / 2**.5,
                          cnot=torch.eye(4, dtype=eye.dtype)[[0, 1, 3, 2]])
    for name, wires, index, inverse in ops:
        if index is None:
            mat = fixed_matrices[name]
        else:
            half = p[index].reshape(-1, 1, 1) * (-.5 if inverse else .5)
            mat = half.cos() * eye - 1j * half.sin() * pauli[name]
        state = native(state, mat, wires)
    flat = state.flatten(1)
    z = 1 - 2 * ((torch.arange(8)[:, None] >> torch.arange(2, -1, -1)) & 1)
    return flat, flat.abs().square() @ z.double()


def enqueue(q, ops, p):
    for name, wires, index, inverse in ops:
        kw = {} if index is None else dict(params=p[index], inverse=inverse)
        getattr(q, name)(list(wires), **kw)


def compare(c, label, ops, *, external=False, density=False, **cfg):
    import torchquantum as tq

    b = 2
    if external:
        gen = torch.Generator().manual_seed(762)
        x = torch.randn(b, 8, generator=gen, dtype=torch.complex64)
        x = x / x.norm(dim=1, keepdim=True)
    else:
        x = torch.zeros(b, 8, dtype=torch.complex64)
        x[:, 0] = 1
    angles = (torch.tensor([.37]), torch.tensor([-.15, .64]))
    weights = torch.tensor([[.3, -.9, .2], [-.8, .5, .7]])
    xr = x.cdouble().requires_grad_(external)
    pr = [a.double().requires_grad_() for a in angles]
    ref, zref = oracle(ops, xr, pr)
    ref_grads = torch.autograd.grad((zref * weights).sum(), pr + ([xr] if external else []))

    cls = tq.NoiseDevice if density else tq.QuantumDevice
    q = cls(3, bsz=b, distributed=True, device=c.device, **cfg)
    p = [a.to(c.device).requires_grad_() for a in angles]
    if external:
        x = x.to(c.device).requires_grad_()
        q.set_states(x)
    order = []
    dispatch = q._sp._dispatch

    def record(local, op, future):
        order.append((op.name, op.wires, op.inverse))
        return dispatch(local, op, future)

    with patch.object(q._sp, "_dispatch", record):
        enqueue(q, ops, p)
        assert not order and len(q._sp.queue) == len(ops), (label, cfg)
        z = tq.MeasureAll(tq.PauliZ)(q)
    link = q._sp.link
    # Count the forward pass only. Canonical state access and the backward
    # pass may bring back shards and must not inflate the measured traffic.
    row = dict(case=label, **cfg, product_gates=link.product_gates,
               reordered_gates=link.reordered_gates, layout_swaps=link.layout_swaps,
               transfers=link.transfers, sent_bytes=link.sent_bytes, order=list(q._sp.order))
    c.policy_cases.append(row)
    c.check("policy_z", z, zref, 2e-5)
    if density:
        rho = ref.unsqueeze(2) * ref.conj().unsqueeze(1)
        c.check("policy_density", q.densities.flatten(1), c.slice(rho), 2e-5)
    else:
        state = q.get_states_1d()
        c.check("policy_state", state, c.slice(ref), 2e-5)
        shards = [torch.empty_like(torch.view_as_real(state)) for _ in range(c.world)]
        dist.all_gather(shards, torch.view_as_real(state.detach().contiguous()))
        full = torch.view_as_complex(torch.cat(shards, 1).cpu()).cdouble()
        fid = (full.conj() * ref).sum(1).abs().square() / (
            full.norm(dim=1).square() * ref.norm(dim=1).square())
        c.check("policy_infidelity", fid, torch.ones_like(fid), 1e-9)
        assert q._sp.order == [0, 1, 2] and not q._sp.swaps
    grads = torch.autograd.grad((z * weights.to(c.device)).sum(), p + ([x] if external else []))
    for key, got, expected in zip(("scalar", "batch", "input"), grads, ref_grads):
        c.check("policy_grad_" + key, got, expected, 2e-5)
    return row, order


def signature(ops):
    return [(name, wires, inv) for name, wires, _, inv in ops]


def check_policy(c):
    import torchquantum as tq

    for layout, swaps, end in (("restore", 6, [0, 1, 2]), ("dynamic", 3, [1, 0, 2]),
                               ("lookahead", 1, [2, 1, 0])):
        for mode in ("none", "checkpoint", "adjoint"):
            row, order = compare(c, "layout", LAYOUT, external=True, fusion=False,
                                 sp_layout=layout, memory_mode=mode)
            assert signature(LAYOUT) == order and row["order"] == end, row
            assert row["layout_swaps"] == row["transfers"] == swaps, row
            assert row["sent_bytes"] == 32 * swaps, row  # 2 samples * 2 complex64 values
        row, _ = compare(c, "density", PREFIX + [BARRIER], density=True, sp_product_init=True,
                         sp_reorder=True, sp_layout=layout, memory_mode="checkpoint")
        assert not row["product_gates"]

    for init, fusion in product((False, True), repeat=2):
        row, _ = compare(c, "prefix", PREFIX + [BARRIER], sp_product_init=init, fusion=fusion,
                         triton_level=2, max_fusion_gates=2)
        assert row["product_gates"] == (9 if init else 0), row
    for level in (0, 1, 2):
        row, _ = compare(c, "level", PREFIX + [BARRIER], sp_product_init=True,
                         triton_level=level, fusion=False, max_fusion_gates=1)
        assert row["product_gates"] == 9, row
    for ops, ext in ((PREFIX, True), (PREFIX[:-1], False)):
        row, order = compare(c, "ineligible", ops, external=ext, sp_product_init=True, fusion=False)
        assert not row["product_gates"] and order == signature(ops), row

    for reorder, fusion in product((False, True), repeat=2):
        row, order = compare(c, "schedule", MIXED, sp_reorder=reorder, fusion=fusion,
                             triton_level=2, external=True)
        indices = [0, 2, 1, 3, 5, 4, 6] if reorder else range(len(MIXED))
        assert order == signature([MIXED[i] for i in indices]), (row, order)
        assert row["reordered_gates"] == (4 if reorder else 0), row

    # A context change must drain the pending segment under its own snapshot.
    q = tq.QuantumDevice(3, bsz=2, distributed=True, device=c.device, fusion=False)
    p = [torch.tensor([.37], device=c.device), torch.tensor([-.15, .64], device=c.device)]
    with tq.triton_config(sp_product_init=True, sp_layout="dynamic"):
        enqueue(q, PREFIX + [BARRIER, LAYOUT[0]], p)
    with tq.triton_config(sp_layout="restore"):
        q.h(2)
        tq.MeasureAll(tq.PauliZ)(q)
    assert q._sp.link.product_gates == 9 and q._sp.link.layout_swaps == 2
    assert q._sp.order == [0, 1, 2] and not q._sp.swaps
    for cfg in (dict(sp_layout="dynamic" if c.rank else "restore"),
                dict(sp_layout="dynamic" if c.rank else "lookahead"),
                dict(sp_reorder=bool(c.rank)), dict(sp_product_init=bool(c.rank)), {}):
        q = tq.QuantumDevice(3, bsz=2, distributed=True, device=c.device, **cfg)
        enqueue(q, PREFIX + [BARRIER], p)
        try:
            # The final case has equal queues but different grad modes at readout.
            with torch.set_grad_enabled(bool(cfg) or c.rank == 0):
                tq.MeasureAll(tq.PauliZ)(q)
        except (ValueError, RuntimeError) as exc:
            assert "rank" in str(exc).lower(), exc
        else:
            raise AssertionError(f"rank mismatch was accepted: {cfg}")
    c.print("two-rank policy cases, context changes and mismatch guards passed")
