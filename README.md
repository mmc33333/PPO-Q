# PPO-Q: Proximal Policy Optimization with Parametrized Quantum Policies or Values

## Setup

### PPU quick start (Linux, single node)

The PPU implementation lives on `my-dev`. For a ZIP download, select
[`my-dev`](https://github.com/mmc33333/PPO-Q/tree/my-dev) first, extract the
archive and skip the clone command. These examples run
the simulator on PPU and require no quantum cloud account. Run commands
from the repository root in a **login shell** with the vendor SDK loaded.

```bash
git clone --branch my-dev --single-branch https://github.com/mmc33333/PPO-Q.git
cd PPO-Q
ppu-smi
```

**System prerequisites**

The tested PPU-ZW810E image provides driver `1.3.2-d7f5a2`, HGGC 13.0,
Python 3.12.3, PyTorch 2.9.0, torchvision 0.24.0 and Triton
`3.5.0+ppu2.0.0.oe`. These are reference versions. Use a compatible PPU
image or the matching runtime from your provider. PyTorch exposes PPU
through `torch.cuda` and the multi-card PCCL backend through `nccl`.
Keep the vendor builds of PyTorch, torchvision and Triton. Upstream GPU
wheels can replace the PPU runtime.

**Python dependencies**

Create the environment with the Python interpreter from the PPU image.
Check the inherited packages before installing the project dependencies.
If the import fails, fix the base image or SDK environment first.
The NumPy pin preserves the tested image's FlagGems requirement.

```bash
python -m venv --system-site-packages .venv
source .venv/bin/activate
python -c "import torch, torchvision, triton; print(torch.__version__, torchvision.__version__, triton.__version__)"
python -m pip install "gymnasium==0.29.1" "numpy==1.26.4" scipy PyYAML tqdm \
    tensorboard matplotlib opt-einsum "torchpack==0.3.1"
```

For all eight presets, add Box2D for `LunarLander`, `LunarLander(C)` and
`BipedalWalker`. Install SWIG first. Building `box2d-py` from source also
requires a C++ compiler and Python development headers.

```bash
python -m pip install "swig==4.*"
python -m pip install "gymnasium[box2d]==0.29.1"
```

**Shell settings**

Repeat this block in each new shell. The import path selects the bundled
[TorchQuantum](third_party/torchquantum/torchquantum) with this fork's
kernels and scheduler. Skip the general editable install below on PPU.

```bash
source .venv/bin/activate
export PYTHONPATH="$PWD/third_party/torchquantum:$PWD"
export PPOQ_DEVICE=cuda
export TQ_COMPLEX_BACKEND=triton TQ_TRITON_TIER2=1
export TQ_TRITON_FUSION=1 TQ_MEMORY_MODE=none
export OMP_NUM_THREADS=1
```

### PPU environment check

Replace the sample card IDs with cards allocated to you. Check load and
free memory with `ppu-smi` first. Keep any scheduler restrictions in place.

```bash
# One PPU and CartPole
CUDA_VISIBLE_DEVICES=0 python check_ppu.py

# Optional checks for all presets and for communication between two PPUs
CUDA_VISIBLE_DEVICES=0 python check_ppu.py --all-envs
CUDA_VISIBLE_DEVICES=0,1 python -m torch.distributed.run --standalone --nproc-per-node=2 check_ppu.py
```

[check_ppu.py](check_ppu.py) verifies the imported checkout, takes one
Gymnasium step, and checks a Triton RY kernel against its analytic output
and gradient. It runs a four-qubit layer twice to verify forward, backward
and circuit cache reuse. A multi-process launch also checks all-reduce and
a sharded layer. The first run may take longer while Triton compiles.

Look for `PASS: PPU and Triton` and exit code 0. A failure returns a
nonzero code. `python check_ppu.py --cpu` checks dependencies, Gymnasium
and the CPU layer only. The checker installs nothing and writes no weights.

### PPU training

All three examples use the same [CartPole preset](config/CartPole.yaml),
seed and global budget. The commands run two rollouts of 256 environment
steps each, with 20 PPO updates per rollout. Remove `--max-train-steps 512`
for the full preset. Change the preset name to run another task, quoting
names with parentheses such as `'LunarLander(C)'`.

```bash
# Single PPU
CUDA_VISIBLE_DEVICES=0 python main.py CartPole \
    --seed 42 --max-train-steps 512 --circuit-cache --output-dir bench_results/single

# Two PPUs, data parallelism (DDP)
CUDA_VISIBLE_DEVICES=0,1 python -m torch.distributed.run --standalone --nproc-per-node=2 \
    main.py CartPole --seed 42 --max-train-steps 512 --circuit-cache --output-dir bench_results/ddp

# Two PPUs, state parallelism (SP)
CUDA_VISIBLE_DEVICES=0,1 python -m torch.distributed.run --standalone --nproc-per-node=2 \
    main.py CartPole --state-parallel --sp-product-init --sp-reorder --sp-layout lookahead \
    --seed 42 --max-train-steps 512 --circuit-cache --output-dir bench_results/sp
```

| Mode | Work per card | Constraints |
| --- | --- | --- |
| Single PPU | Full state, all samples | All eight presets with Box2D installed |
| DDP | Full state per sample, different samples on each rank | Both `num_envs` and `mini_batch_size` must divide evenly across ranks. Disable running observation and reward normalization. |
| SP | A slice of every state, identical samples on each rank | Use `--state-parallel` with 2, 4 or 8 ranks and at least one amplitude per rank. Rank zero runs the environments. |

Use one process per allocated card. To scale the CartPole examples to
four cards, change both `CUDA_VISIBLE_DEVICES=0,1,2,3` and
`--nproc-per-node=4`. DDP and SP are alternative modes for the same
group. Gate fusion and `--circuit-cache` are independent and off by default.
The quick start enables both. Set `TQ_TRITON_FUSION=0` to disable fusion
and omit `--circuit-cache` to disable circuit plan reuse.

**Training outputs**

Under each output directory, rank zero writes TensorBoard events to
`runs/` and saves `PPO_actor.pt`, `PPO_critic.pt` and `training.json`
under `weights/<run>/`. Check `steps=512`, `updates=40`, `world_size`,
`effective_config` and `circuit_cache_info`. For two-card SP also check
`state_parallel_size=2`. These short runs verify execution only.

| Symptom | Check |
| --- | --- |
| Missing `libhggcrt1.so` | Start a login shell (`bash -l`), load the PPU SDK, then repeat the shell settings. |
| Wrong TorchQuantum path | Run from this checkout and re-export `PYTHONPATH` before launching workers. |
| No PPU, level 0 or Triton compilation failure | Check the card mask, PPU builds, backend settings and write access to the Triton cache. |
| Box2D import or build error | Install SWIG and build tools before the Gymnasium extra. Rerun `--all-envs`. |
| Multi-card check fails | Check PCCL, worker count and distinct physical card IDs. Each worker can report logical `cuda:0` after masking. |

### General setup outside PPU

The original Python 3.10 environment uses the full TorchQuantum dependency
set. Quark Studio is optional for local simulation.

```bash
python -m pip install --editable ./third_party/torchquantum
python -m pip install "swig==4.*"
python -m pip install "gymnasium[box2d]==0.29.1" tensorboard PyYAML
# Optional Quark integration
python -m pip install quarkstudio==7.0.5
```

## Usage

We offer a user-friendly Python script and accompanying configuration files to facilitate training hybrid quantum-classical models in diverse reinforcement learning environments.

```bash
python main.py <config_file_name>
```

- Replace `<config_file_name>` with the desired environment from the `./config` directory or create a custom configuration of your own.

### Single-node distributed PPO

Run from the project root. The ordinary Python command still trains on one
device. For data parallelism use one torchrun worker per accelerator. Pick
available physical cards before launching. The workers split that list and
each may report logical device `cuda:0`.

```bash
# Single accelerator
CUDA_VISIBLE_DEVICES=0 python main.py CartPole

# Two accelerators, one shared policy
CUDA_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc-per-node=2 main.py CartPole
CUDA_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc-per-node=2 main.py 'LunarLander(C)'

# Two complete CartPole rollouts for a quick integration check
CUDA_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc-per-node=2 main.py CartPole \
    --max-train-steps 512 --seed 42 --output-dir bench_results/smoke
```

Use `python -m torch.distributed.run` in place of `torchrun` to select the
current Python environment. CUDA and PCCL-compatible PPU use the NCCL interface.
`PPOQ_DEVICE=cpu` selects Gloo. The default remains CUDA when available,
otherwise CPU. For a PPU gate fusion comparison, keep the same cards,
seed, circuit cache and memory mode. Run once with `TQ_TRITON_FUSION=0`
and once with `TQ_TRITON_FUSION=1` using the PPU shell settings above.

The optional `--fused-adam` flag on `main.py` and `bench_distributed.py`
selects PyTorch's fused Adam for both networks. It is independent of
TorchQuantum gate fusion. For a fair card-count comparison use the same
flag on both runs. The default leaves Adam's backend selection to PyTorch.
Fused Adam can change floating-point rounding and the sampled trajectory.
It requires a compatible PyTorch build and device.

All YAML sizes are global except `n_steps`, which counts steps per environment.
Only complete rollouts fit in the interaction budget. Each mini-batch updates
both networks once, including a shorter final mini-batch when present.

| Preset | Global environments | Global rollout | Global mini-batch | Epochs | Environments / worker at 2 ranks | Updates / rollout |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CartPole | 8 | 256 | 256 | 20 | 4 | 20 |
| LunarLander(C) | 16 | 16384 | 64 | 4 | 8 | 1024 |

- Both `num_envs` and `mini_batch_size` must divide evenly among workers. Each
  global mini-batch needs at least two samples for its sample standard deviation.
- DDP supports presets with observation and reward normalization disabled.
  Presets using running normalization still run in single-process mode.
- Workers own independent environments and compute GAE locally. Full-rollout
  updates share only advantages for normalization. For multiple mini-batches,
  workers gather the detached rollout fields once, apply the same global
  permutation per epoch, then train on disjoint slices of each mini-batch.
  For evenly sized DDP mini-batches the trainer prepares one epoch at a
  time. Each row is normalized over its own global mini-batch, then split
  across workers. Smaller final batches keep the per-batch implementation.
  This replicates the compact rollout data and uses a local copy of the
  shuffled epoch. Each sample's quantum state stays on one device. Gradients
  share storage with DDP reduction buckets and are averaged before clipping
  and Adam. Keep gradients compatible with bucket views (avoid in-place
  `grad.detach_()`).
- Rank zero writes TensorBoard events, `PPO_actor.pt`, `PPO_critic.pt` and
  `training.json`. The last file includes global steps, updates, throughput,
  peak allocated memory per worker and the final replica difference. Existing
  `eval_gif.py` accepts the saved weights. Different worker counts change
  sampling streams, so training curves can differ for a fixed base seed.

#### Correctness and timing

```bash
python test_distributed.py --cpu-pair
CUDA_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc-per-node=2 test_distributed.py
CUDA_VISIBLE_DEVICES=0 python bench_distributed.py CartPole --warmup 1 --iterations 5
CUDA_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc-per-node=2 bench_distributed.py CartPole --warmup 1 --iterations 5
```

The CPU pair test uses two local Gloo processes and requires no GPUs.
The benchmark records synchronized phase timings in `bench_results/`. PPO
update time includes forward, backward and optimizer work. Backward includes
DDP. The standalone all-reduce probe measures a separate gradient-sized buffer.
For end-to-end comparisons use `main.py`, whose training loop avoids the
benchmark's per-phase synchronization. The timer excludes process startup,
environment creation and checkpoint I/O.

### Shard a single quantum state across devices

Use `distributed=True` on a TorchQuantum device or a `PQCLayer` to split
**each** state. This flag defaults to `False`. It is independent of
`triton_level`, `fusion`, `max_fusion_gates` and `memory_mode`. The existing
configuration precedence is unchanged.

#### Local execution of a shard

The sharding scheduler resolves rank bits before it selects a local gate.
For example, when the first wire selects the rank, `CRY(0, 1, theta)`
becomes `RY(theta)` on rank 1 and `RY(0 * theta)` on rank 0. Both ranks
retain the parameter in the backward pass. The original fusion boundary
still applies, including on the inactive rank.

Local gates use the same dispatcher and memory settings as ordinary gates.
Level 2 prefers a registered kernel for eligible BMM calls. Levels 0 and 1
keep the existing PyTorch and generic matrix settings. Some operations,
including multi-controlled X, MultiRZ and global phase, have a matrix-free
PyTorch fallback. An eligible local QFT can use the butterfly kernel.
Rank-spanning QFTs and segments that require primitive gates for planning
still use H, controlled phase and SWAP. Exact projected blocks preserve
the relative phases of CU, RCCX, RC3X and C3SX.

Run `python test_state_parallel.py --workers 2 --suites local_gates local_boundaries`
for CPU checks. To verify actual specialized kernel dispatch on two devices,
run `torchrun --standalone --nproc-per-node=2 test_state_parallel.py --suites local_gates local_boundaries --json sp.json`
and inspect `local_cases[].hits_by_rank`.

#### Reusing local gate plans

Ordinary devices and local state shards share a per-process cache of up to
512 plans for eligible level-2 pure-state gates. Each plan binds an execution
function to the gate name, local wire count and **ordered local wires**. A
layout change that moves a gate to different wires selects a different plan.
Registering, replacing or removing a gate invalidates existing plans.

All 61 built-in gate names support these plans on eligible local pure states.
Aliases use the canonical name. Single-angle and multi-angle gates keep their
original shape checks for shared and per-example inputs. The plan stores no
angle values. Local QFTs retain the specified wire order and butterfly stages.
Sharding may first map a gate to a different local operation or decompose it.

The dispatcher checks the current state, angles and backend at execution.
Plans hold no state, parameter, gradient or device tensors. Density matrices,
custom plugins and gates without a plan keep their existing adapters.
The configuration resolver shares up to 128 immutable snapshots by effective
value, including live environment defaults. Queued gates retain their own
configuration for replay. No new flag or change to fusion boundaries is needed.

Run `python -m unittest -v test_gate_plan test_gate_plan_full test_config_epoch` for cache and
configuration checks. The numerical replay tests require a Triton device.

#### Reusing a complete PQC circuit

Pass `circuit_cache=True` to `model.models.PQCLayer`, or use the optional
`--circuit-cache` flag in training and the state-parallel benchmark. The
default is off. The flag works independently of the Triton level, fusion,
memory mode and SP policies. Existing checkpoints keep their original keys.

```bash
python main.py CartPole --circuit-cache --output-dir runs/cached
torchrun --standalone --nproc-per-node=2 main.py CartPole --state-parallel \
    --circuit-cache --max-train-steps 512 --output-dir runs/cached-sp
python bench_state_parallel.py --cases 4x64 --circuit-cache --jsonl cached.jsonl
```

Each fixed simulated PQC layer owns up to eight recent plans. The first
forward captures the logical gate sequence and parameter slots. Later calls
bind the current gate weights and recompute both input encoders, including
their trainable scales. They skip the original gate modules. SP submits the
segment once and reuses the separable prefix grouping, ordering and exchange
instructions when compatible. The actual gates, state transfers, measurement,
rank agreement and gradient reductions still run. Each call has a fresh
quantum device and autograd graph. No tensors are stored in the circuit plan.

The key separates batch size, device, dtype, rank and group size, grad and
inference modes, effective execution settings, registry version, circuit
structure and parameter sharing. Eligible local fusion runs can reuse their
packing and grouping instructions with `memory_mode="none"`. Other runs
use the existing local dispatcher, including checkpoint and adjoint replay.
Unsupported SP routes such as QFT decomposition use the original scheduler.
An incompatible module, child hook, noise model or custom gate can trigger
ordinary execution. The Quafu route is outside automatic capture.

Use `layer.circuit_cache_info()` to inspect hits, misses, fallbacks and
current capacity usage. SP and fusion counters describe the subplans still
resident in this process. Training summaries and benchmark JSON include
these counters when enabled. Call `layer.clear_circuit_cache()` to reset
plans and statistics, or set `layer.circuit_cache = False` to bypass them.
As with eager SP, every rank must run the same circuit with the same settings.

For other fixed pure-state circuits, the lower-level
`torchquantum.circuit_cache.CircuitCache` accepts an explicit, gate-only
callback. Keep the cache on a long-lived owner, supply a fresh device each
time and change the immutable structure key when the circuit changes.
Compute data-dependent angles before capture. Only pass tensors listed in
the slot tuple to parameterized gates. Keep measurements, resets, side
effects, conditional logic, configuration changes and state reads outside
the callback. An unsupported gate returns control to the caller for eager
execution. This API does not trace arbitrary Python control flow.

```python
from torchquantum.circuit_cache import CircuitCache

cache = CircuitCache()

def fixed_pair(qdev, angle):
    def emit():
        qdev.ry(0, angle)
        qdev.cnot([0, 1])

    if not cache.run(qdev, (angle,), emit, structure="ry-cnot"):
        emit()
    return qdev.get_states_1d()
```

Run `python test_circuit_cache.py --workers 1` and repeat with `--workers 2`
for CPU checks. On accelerators run `python test_circuit_cache.py` and
`torchrun --standalone --nproc-per-node=2 test_circuit_cache.py`.

#### Control the sharding scheduler

Set the following options on a device, a quantum module, or through
`tq.triton_config(...)` and `tq.set_triton_config(...)`. Device overrides take
priority. The same options are available in `main.py` and `bench_state_parallel.py`.
They have no effect on ordinary single-device execution or DDP.

| Keyword | Default | Effect when sharding |
|---|---|---|
| `sp_product_init` | `False` | Batch a uniform, separable prefix of H/RX/RY/RZ gates on an untouched pure zero state. Neither fusion nor a minimum fusion length is required. |
| `sp_reorder` | `False` | Group independent single-wire gates within each uninterrupted single-wire run, preserving the order on each wire. |
| `sp_layout` | `"lookahead"` | Choose where to place a rank bit when a local gate needs it. All three policies retain necessary communication. |

`restore` uses the first eligible local slot and reverses the swaps after
each gate. `dynamic` uses the same slot rule and keeps the new layout.
`lookahead` keeps the layout and evicts the eligible wire used farthest in
the future by a non-diagonal gate. It works with reordering disabled.
Reading the full state in logical order can add swaps. Measuring Z on a pure
state can use the current layout directly.

| Process group | Execution |
|---|---|
| One rank, pure state, product initialization, reordering and effective fusion off, `memory_mode="none"`, outside a checkpoint block | Gates run immediately via the ordinary local path. Standard expectation values also use local readout. |
| One rank with other settings, including density matrices | Shards collects gates and executes the segment on demand. |
| Multiple ranks, all three layouts | Shards always queues gates, even with every optional optimization off. |

The Triton level and layout policy are independent of this choice. A measurement
or public state read executes pending gates. Submitting a gate under different
execution settings or gradient mode first drains the previous segment. Each
rank must issue the same operations, settings, reads and backward calls in order.

Multi-rank execution checks agreement before dispatch and shares repeated
parameter tensors within a segment. Backward sums parameter contributions
once per device and dtype per segment, including zero contributions from
inactive controls. Input shard gradients stay local. Replicated full inputs,
measurement and layout restoration may require separate communication.

Run `python test_sp_direct.py --workers 2` for CPU checks, or
`torchrun --standalone --nproc-per-node=2 test_sp_direct.py` on two accelerators.
For a single rank, compare `python bench_state_parallel.py --cases 4x64 --no-fusion --modes none`
with the same command plus `--one-shard`.

For an original-order control, explicitly disable both SP transformations
and local fusion, and use ordinary autograd. For example, after initializing
the group, use `tq.QuantumDevice(3, distributed=True, device=rt.device,
sp_product_init=False, sp_reorder=False, sp_layout="lookahead", fusion=False,
memory_mode="none")`. Floating-point reductions can still vary across runs.
All ranks must use the same circuit and settings. A small collective checks
segment settings and prefix eligibility before dispatch. It does not compare
the gate contents or inputs.

Before this change, SP always reordered independent gates and only tried
product initialization with effective fusion and an eligible prefix within
the fusion limit. To reproduce that configuration, use `--sp-reorder
--sp-layout lookahead` and choose `--sp-product-init` or
`--no-sp-product-init` according to the previous run's eligibility. Specify
the original backend, fusion and memory settings explicitly. The benchmark
now defaults to `--no-fusion --modes none`.

```bash
# Controlled PPO run. Change only --sp-layout for the three-way comparison.
TQ_TRITON_FUSION=0 TQ_MEMORY_MODE=none torchrun --standalone --nproc-per-node=2 \
    main.py CartPole --state-parallel --no-sp-product-init --no-sp-reorder \
    --sp-layout lookahead --max-train-steps 512 --output-dir bench_results/sp_control

# Product preparation with local fusion disabled.
torchrun --standalone --nproc-per-node=2 bench_state_parallel.py --cases 12x8 \
    --sp-product-init --no-sp-reorder --sp-layout dynamic --no-fusion \
    --modes none --jsonl sp_init.jsonl
python test_state_parallel.py --workers 2 --suites policy --json policy.json
```

Training summaries and benchmark records include requested and effective
settings plus relevant environment overrides. In benchmarks, `product_gates`,
`reordered_gates` (gates whose positions changed) and `layout_swaps` are
forward counts per timed call. `exchanges` and `sent_mib` include backward
point-to-point traffic when gradients are enabled. They exclude collectives.
`warmup_fusion_calls` counts instrumented fusion calls in the first warmup,
including replay, and is null with zero warmups.

#### Local kernels and usage

Single-device and sharded execution share the Triton parameter-gradient
reduction in `functional/triton_reduction.py`. For angle and matrix kernels,
up to 256 contributing programs per output scalar use direct FP32 atomic
adds. Larger grids write partial sums and reduce them on the same device.
Small fused tapes group updates by shared slot and account for repeated
uses. The threshold is a heuristic and needs no configuration. The sharding
scheduler still handles cross-device exchanges and gradient synchronization.
Run `python -m unittest -v test_angle_reduction` on a Triton-capable device
to check both paths.

Run [the three-wire demo](demo_state_parallel.py) from the project root.
It prints each worker's amplitudes and checks the final measurement and
its gradient against the exact solution.

```bash
python demo_state_parallel.py --cpu-pair
CUDA_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc-per-node=2 demo_state_parallel.py
```

The application owns the default process group. The PPO-Q helper binds each
worker to its local device and initializes Gloo on CPU or NCCL on CUDA/PPU.
Applications that already initialize `torch.distributed` can use their own
process group setup and device binding.

```python
from model.distributed import training_runtime

with training_runtime() as rt:
    import torch
    import torchquantum as tq

    q = tq.QuantumDevice(n_wires=3, bsz=1, device=rt.device,
                         distributed=True, memory_mode="adjoint",
                         triton_level=2, fusion=True)
    theta = torch.tensor([0.6], device=rt.device, requires_grad=True)
    q.ry(0, theta)
    q.cnot([0, 2])
    z = tq.MeasureAll(tq.PauliZ)(q)  # [1, 3] on every rank
    z[0, 2].backward()
    if rt.primary:
        print(z, theta.grad)  # <Z2> = cos(theta), gradient = -sin(theta)
```

For PPO, use `--state-parallel` with 2, 4 or 8 processes on the tested node.
Omitting the flag keeps the usual single-device or DDP behavior. Each launch
uses the entire group for one method. Rank zero steps all environments and
shares observations and rollout data. All ranks process the same mini-batches
and update identical policies. Quantum parameter gradients are summed once.
The DDP divisibility rules above apply only to data parallelism.

```bash
export TQ_COMPLEX_BACKEND=triton TQ_TRITON_TIER2=1 TQ_TRITON_FUSION=1 TQ_MEMORY_MODE=adjoint
CUDA_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc-per-node=2 main.py CartPole \
    --state-parallel --max-train-steps 512 --output-dir bench_results/state_smoke

# CPU verification with two Gloo processes, also supported on Windows
python test_state_parallel.py --workers 2

# PPU checks and a comparison using the same scheduler on one and two cards
CUDA_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc-per-node=2 test_state_parallel.py
CUDA_VISIBLE_DEVICES=0 python bench_state_parallel.py --one-shard --cases 20x16 \
    --sp-product-init --sp-reorder --fusion --modes adjoint --buffers 8 --jsonl bench_single.jsonl
CUDA_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc-per-node=2 bench_state_parallel.py \
    --cases 20x16 --sp-product-init --sp-reorder --fusion --modes adjoint --buffers 8 --jsonl bench_pair.jsonl
```

- Use a power-of-two process count with at most one rank per amplitude.
  Run the same gates, measurements, state reads and backward passes in the
  same order, with matching inputs, weights and scalar loss on every rank.
  Only output and file I/O should be rank-specific. Avoid DDP wrapping the
  same shard group or multiplying the loss by the group size.
- `q.states` and `q.get_states_1d()` restore logical order and expose this
  rank's contiguous slice. `q.set_states` accepts a local slice or a replicated
  full input. Use slices for large states. `NoiseDevice` shards a row-major
  density tensor. Sampled histograms above 16 qubits omit zero counts.
- Local gates reuse the configured backend. Gates that mix rank bits exchange
  data with peers. Diagonal gates and fixed rank controls can use the rank
  directly. Arbitrary user-supplied matrices still require memory for the matrix.
  Both `checkpoint` and `adjoint` remain available. Some operations, including
  non-unitary boundaries and streamed matrices, use ordinary autograd.
  Density evolution uses checkpointing for adjoint mode.
- The default state is `complex64` (8 bytes per amplitude). A pure-state
  shard costs `8 * batch_size * 2**n_wires / world_size` bytes, before
  differentiation, temporaries, allocator caching and communication.
  Check free memory on every card. The benchmark's `--reserve` and
  `--buffers` help limit memory usage. Omit `--one-shard` on one device to
  benchmark the original single-device path.

### Description of Configuration Parameters

| Parameter         | Description                                                  | Example Value    |
| ----------------- | ------------------------------------------------------------ | ---------------- |
| `env_name`        | Name of the reinforcement learning environment.              | `LunarLander-v2` |
| `n_steps`         | Number of steps per environment per update.                  | 1024             |
| `mini_batch_size` | Size of the mini-batch.                                      | 64               |
| `max_train_steps` | Maximum number of training steps.                            | 1,750,000        |
| `lr_a`            | Learning rate for the actor network.                         | 0.003            |
| `lr_c`            | Learning rate for the critic network.                        | 0.0003           |
| `gamma`           | Discount factor.                                             | 0.999            |
| `lamda`           | GAE parameter.                                               | 0.98             |
| `epsilon`         | PPO clip parameter.                                          | 0.2              |
| `K_epochs`        | Number of PPO epochs.                                        | 4                |
| `entropy_coef`    | Entropy coefficient.                                         | 0.01             |
| `num_envs`        | Number of environments to run in parallel.                   | 16               |
| `n_blocks`        | Number of blocks in the quantum reinforcement learning network. | 1                |
| `n_wires`         | Number of qubits in the quantum circuit.                     | 4                |
| `use_quafu`       | Specify whether to use Quafu quantum hardware                | True             |
| `key`             | Token required for accessing Quafu cloud quantum hardware    | ' '              |

Training results can be visualized using TensorBoard:

```bash
tensorboard --logdir=./runs
```

## Results

Benchmark reinforcement learning environments have been successfully solved using PPO-Q, as illustrated in the following table and figures.

|    Environment     | State Space Dimension | Action Space Dimension |
| :----------------: | :-------------------: | :--------------------: |
|    **CartPole**    |           4           |           2            |
|  **MountainCar**   |           2           |           3            |
|    **Acrobot**     |           6           |           3            |
|  **LunarLander**   |           8           |           4            |
| **MountainCar(C)** |           2           |           1            |
|    **Pendulum**    |           3           |           1            |
| **LunarLander(C)** |           8           |           2            |
| **BipedalWalker**  |          24           |           4            |

|            **CartPole**            |           **Acrobot**            |           **LunarLander**            |
|:----------------------------------:|:--------------------------------:|:------------------------------------:|
| <img src="./img/CartPole-v1.gif" width="250"/> | <img src="./img/gym_AB_PPO.gif" width="250"/> | <img src="./img/LunarLander-v2.gif" width="250"/> |

| **MountainCarC**       |          **Pendulum**           | **BipedalWalker**      |
|:----------------------:|:-------------------------------:|:----------------------:|
| <img src="./img/gym_MC_PPO.gif" width="250"/> | <img src="./img/Pendulum-v1.gif" width="250"/>  | <img src="./img/bipedal.gif" width="250"/> |

## Citation

```
arxiv is coming soon!
```


