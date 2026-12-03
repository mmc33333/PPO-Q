import argparse
import copy
import json
import os
import sys
import torch
import torchquantum as tq
from model.models import PQCLayer

gw = sys.modules["torchquantum.functional.gate_wrapper"]


def run_layer(layer, x, use_native_complex=False):
    orig_bmm = gw._complex_bmm
    orig_einsum = gw._complex_einsum
    if use_native_complex:
        gw._complex_bmm = lambda a, b: a.bmm(b)
        gw._complex_einsum = lambda eq, a, b: torch.einsum(eq, a, b)
    try:
        layer.zero_grad(set_to_none=True)
        out = layer(x)
        loss = (out ** 2).mean()
        loss.backward()
        grads = {k: v.grad.detach().cpu().clone() for k, v in layer.named_parameters() if v.grad is not None}
        return out.detach().cpu().clone(), grads
    finally:
        gw._complex_bmm = orig_bmm
        gw._complex_einsum = orig_einsum


def main():
    parser = argparse.ArgumentParser(description="Verify numerical accuracy of real-decomposed complex BMM on PPU/GPU vs CPU.")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out", type=str, default="")
    args = parser.parse_args()

    device = torch.device(args.device)
    dev_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    results = []

    for n_wires in [4, 8, 12]:
        torch.manual_seed(42)
        bsz = 32
        base_layer = PQCLayer(n_wires=n_wires, n_blocks=2)
        x_cpu = torch.randn(bsz, n_wires, dtype=torch.float32)

        # Reference: CPU native complex64
        ref_layer = copy.deepcopy(base_layer).cpu()
        out_ref, grads_ref = run_layer(ref_layer, x_cpu, use_native_complex=True)

        # Target device: real-decomposed complex BMM (PPU-compatible path)
        tgt_layer = copy.deepcopy(base_layer).to(device)
        out_tgt, grads_tgt = run_layer(tgt_layer, x_cpu.to(device), use_native_complex=False)

        fwd_max_err = float((out_tgt - out_ref).abs().max().item())
        fwd_mean_err = float((out_tgt - out_ref).abs().mean().item())
        grad_max_err = max(float((grads_tgt[k] - grads_ref[k]).abs().max().item()) for k in grads_ref)
        grad_mean_err = sum(float((grads_tgt[k] - grads_ref[k]).abs().mean().item()) for k in grads_ref) / len(grads_ref)

        row = {
            "device": dev_name,
            "n_wires": n_wires,
            "n_blocks": 2,
            "batch_size": bsz,
            "fwd_max_abs_err": fwd_max_err,
            "fwd_mean_abs_err": fwd_mean_err,
            "grad_max_abs_err": grad_max_err,
            "grad_mean_abs_err": grad_mean_err,
        }
        results.append(row)
        print(
            f"[ACCURACY] dev={dev_name} | n_wires={n_wires:2d} | "
            f"fwd_max={fwd_max_err:.3e} fwd_mean={fwd_mean_err:.3e} | "
            f"grad_max={grad_max_err:.3e} grad_mean={grad_mean_err:.3e}",
            flush=True,
        )

    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
