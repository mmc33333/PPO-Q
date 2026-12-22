"""Print the local slices of one three-qubit state and verify an exact gradient.

python demo_state_parallel.py --cpu-pair
CUDA_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc-per-node=2 demo_state_parallel.py
"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent / "third_party" / "torchquantum"))


def run(rt):
    import torch
    import torchquantum as tq

    if rt.world_size not in (2, 4, 8):
        raise SystemExit("Run the three-wire demo with torchrun and 2, 4 or 8 workers.")
    q = tq.QuantumDevice(n_wires=3, bsz=1, device=rt.device, distributed=True)
    initial = q.get_states_1d()[0].detach().clone()
    theta = torch.tensor([0.6], device=rt.device, requires_grad=True)
    q.ry(0, theta)
    q.cnot([0, 2])
    z = tq.MeasureAll(tq.PauliZ)(q)
    # All ranks read their own canonical slice, even when only rank 0
    # prints the final expectation value.
    local = q.get_states_1d()[0].detach()
    z[0, 2].backward()

    # The only nonzero amplitudes are cos(theta/2) on 000 and
    # sin(theta/2) on 101. Each rank checks its own part.
    start = rt.rank * len(local)
    ids = torch.arange(start, start + len(local), device=rt.device)
    expected = (ids == 0) * (theta / 2).cos() + (ids == 5) * (theta / 2).sin()
    torch.testing.assert_close(initial, (ids == 0).to(initial))
    torch.testing.assert_close(local, expected.to(local))
    torch.testing.assert_close(z[:, 2], theta.cos())
    torch.testing.assert_close(theta.grad, -theta.sin())
    for rank in range(rt.world_size):
        rt.barrier()
        if rt.rank == rank:
            print(f"rank={rank} basis={start:03b}..{start+len(local)-1:03b} "
                  f"initial={initial.tolist()} final={local.tolist()}", flush=True)
    rt.barrier()
    if rt.primary:
        print(f"Z={z.tolist()}  d<Z2>/dtheta={theta.grad.item():.7f}  PASS", flush=True)


def cpu_worker(rank, uri):
    import torch
    import torch.distributed as dist
    from model.distributed import Runtime

    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=uri, rank=rank, world_size=2)
    try:
        run(Runtime(torch.device("cpu"), rank, 2))
    finally:
        dist.destroy_process_group()


def main():
    import argparse
    import tempfile
    import torch
    from model.distributed import training_runtime

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu-pair", action="store_true", help="Simulate two ranks on a laptop")
    if parser.parse_args().cpu_pair:
        # File rendezvous also works on Windows builds without libuv.
        with tempfile.TemporaryDirectory() as folder:
            uri = (Path(folder) / "store").as_uri()
            torch.multiprocessing.spawn(cpu_worker, (uri,), nprocs=2)
    else:
        with training_runtime() as rt:
            run(rt)


if __name__ == "__main__":
    main()
