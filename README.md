# PPO-Q: Proximal Policy Optimization with Parametrized Quantum Policies or Values

## Setup

```bash
# Ensure that the Python version is 3.10
pip install --editable ./third_party/torchquantum
pip install quarkstudio==7.0.5
pip install gymnasium[box2d]==0.29.1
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
otherwise CPU. For the PPU fusion comparison set `TQ_COMPLEX_BACKEND=triton`,
`TQ_TRITON_TIER2=1`, `TQ_TRITON_FUSION=1` and `TQ_MEMORY_MODE=none` for
both runs. Fusion is optional and off by default.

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


