"""Check this PPO-Q checkout and active Python environment without training."""
import argparse
import math
import os
import sys
from importlib.util import find_spec
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def report(message):
    print(f"[rank {os.environ.get('RANK', '0')}] {message}", flush=True)


def check_imports(cpu):
    # Do not repair sys.path here: main.py must see this checkout too.
    expected = ROOT / "third_party/torchquantum/torchquantum/__init__.py"
    spec = find_spec("torchquantum")
    if not spec or not spec.origin or Path(spec.origin).resolve() != expected:
        raise RuntimeError(
            f"Expected {expected}, found {spec.origin if spec else 'no torchquantum'}. "
            'From the repo root, export PYTHONPATH="$PWD/third_party/torchquantum:$PWD"'
        )
    modules = ["torch", "numpy", "yaml", "gymnasium", "tqdm", "tensorboard",
               "torchpack", "opt_einsum", "matplotlib", "scipy"]
    if not cpu:
        modules.append("triton")
    missing = [name for name in modules if find_spec(name) is None]
    if missing:
        raise RuntimeError("Missing Python modules: " + ", ".join(missing) +
                           ". See README setup. Use vendor builds of torch and triton on PPU.")
    report(f"Python {sys.version.split()[0]} ({sys.executable}), TorchQuantum {expected}")


def check_envs(all_envs):
    import gymnasium
    from model.utils import make_env, setup_training

    config = ROOT / "config"
    presets = sorted(config.glob("*.yaml")) if all_envs else [config / "CartPole.yaml"]
    if not presets:
        raise RuntimeError(f"No YAML presets in {config}")
    for preset in presets:
        args = setup_training(preset)
        try:
            env = make_env(args, args.seed, args.is_continuous)()
            try:
                env.reset(seed=args.seed)
                env.step(env.action_space.sample())
            finally:
                env.close()
        except Exception as exc:
            box2d = args.env_name.startswith(("LunarLander", "BipedalWalker"))
            hint = " Check the Box2D installation in README." if box2d else ""
            raise RuntimeError(f"{preset.name}: {exc}.{hint}") from exc
    report(f"Gymnasium {gymnasium.__version__}, reset and step: " +
           ", ".join(p.stem for p in presets))


def check_triton(torch, device):
    import triton
    from torchquantum.functional.triton_tier2_gates import triton_apply_rot_1q

    name = torch.cuda.get_device_name(device)
    if "PPU" not in name.upper():
        raise RuntimeError(f"Expected a PPU, found {name}. Check the allocated device and vendor runtime.")
    free, total = torch.cuda.mem_get_info(device)
    report(f"{name} on {device}, free {free / 2**30:.2f}/{total / 2**30:.2f} GiB, "
           f"Triton {triton.__version__}")
    # A direct call prevents a fallback to eager operations from passing this test.
    state = torch.tensor([[1., 0.]], device=device, dtype=torch.complex64)
    theta = torch.tensor([0.6], device=device, requires_grad=True)
    result = triton_apply_rot_1q(state, theta, 0, "ry")
    z = result.real[0, 0].square() - result.real[0, 1].square()
    z.backward()
    torch.testing.assert_close(z.item(), math.cos(0.6), rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(theta.grad.item(), -math.sin(0.6), rtol=1e-5, atol=1e-6)
    report("Triton RY forward and angle gradient match the analytic result")


def check_circuit(torch, rt):
    from model.models import PQCLayer
    from model.trainer import PPO  # noqa: F401 - exercise training imports including TensorBoard

    multi = rt.world_size > 1
    if multi:
        import torch.distributed as dist
        value = torch.ones(1, device=rt.device)
        dist.all_reduce(value)
        if value.item() != rt.world_size:
            raise RuntimeError("Incorrect all-reduce result")
        report(f"{dist.get_backend()} all-reduce across {rt.world_size} ranks passed")

    torch.manual_seed(42)
    layer = PQCLayer(4, 1, distributed=multi, circuit_cache=True).to(rt.device)
    effective = layer.execution_config(rt.device)["effective_config"]
    report(f"PQC settings: {effective}")
    if rt.device.type == "cuda" and effective["triton_level"] != 2:
        raise RuntimeError("Expected level 2. Check TQ_COMPLEX_BACKEND and TQ_TRITON_TIER2.")
    for scale in (0.1, 0.2):
        layer.zero_grad(set_to_none=True)
        x = torch.full((2, 4), scale, device=rt.device, requires_grad=True)
        z = layer(x)
        z.sum().backward()
        grads = [x.grad] + [p.grad for p in layer.parameters() if p.requires_grad]
        if z.shape != (2, 4) or not torch.isfinite(z).all():
            raise RuntimeError("Invalid Z readout")
        if any(g is None or not torch.isfinite(g).all() for g in grads):
            raise RuntimeError("Missing or non-finite input or parameter gradient")
    stats = layer.circuit_cache_info()
    if not stats["hits"] or stats["fallbacks"]:
        raise RuntimeError(f"Unexpected circuit cache statistics: {stats}")
    report(f"4-wire PQC forward/backward and cache reuse passed (hits={stats['hits']})")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu", action="store_true", help="Test CPU dependencies only, skipping PPU/Triton")
    parser.add_argument("--all-envs", action="store_true", help="Exercise all YAML presets including Box2D")
    args = parser.parse_args()
    if args.cpu:
        os.environ["PPOQ_DEVICE"] = "cpu"
    elif os.environ.get("PPOQ_DEVICE", "cuda") != "cuda":
        parser.error("Use PPOQ_DEVICE=cuda for PPU or pass --cpu for a CPU-only check")
    if int(os.environ.get("WORLD_SIZE", "1")) not in (1, 2, 4, 8):
        parser.error("Use one process or 2, 4 or 8 local ranks for this check")
    check_imports(args.cpu)
    import torch
    from model.distributed import training_runtime

    report(f"PyTorch {torch.__version__}, CUDA_VISIBLE_DEVICES={os.getenv('CUDA_VISIBLE_DEVICES', 'unset')}")
    # Bind each worker to its own card before the first device probe.
    with training_runtime() as rt:
        if not args.cpu:
            if rt.device.type != "cuda":
                raise RuntimeError("No PPU visible. Check the login shell, PPU PyTorch and CUDA_VISIBLE_DEVICES.")
            check_triton(torch, rt.device)
        if rt.primary:
            check_envs(args.all_envs)
        check_circuit(torch, rt)
        rt.barrier()
        if rt.primary:
            report("PASS: CPU only (PPU and Triton skipped)" if args.cpu else
                   f"PASS: PPU and Triton ({rt.world_size} rank(s))")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        report(f"FAIL: {type(error).__name__}: {error}")
        sys.exit(1)
