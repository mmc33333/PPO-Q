"""Local parameter gradients for a (blocks_per_sample, batch) Triton grid.

One program first sums its own lanes. A short reduction can accumulate into
the output directly. For long reductions each program writes a disjoint row,
then PyTorch sums those rows on the same stream. No layout changes, host
synchronization, persistent workspace or cross-rank operations are needed.
"""
import torch

try:
    import triton
    import triton.language as tl
except (ImportError, OSError):
    triton = None


# Limit contention and serial FP32 additions per scalar. This is a heuristic,
# not an error bound. Count the whole batch only for a shared parameter.
MAX_ATOMIC_BLOCKS = 256


def gradient_buffer(param, grid, batched):
    """Return (storage, use_partials) for packed parameters, including matrices.

    A row contains all real components of one parameter. A shared parameter
    has one output row even when multiple samples contribute to its gradient.
    """
    blocks, batch = grid
    rows = batch if batched else 1
    depth = blocks if batched else batch * blocks
    if not batch or depth <= MAX_ATOMIC_BLOCKS:
        return torch.zeros_like(param), False
    return param.new_empty((rows, depth, param.numel() // rows)), True


def finish_gradient(buffer, param, partials):
    if not partials:
        return buffer
    return buffer.sum(dim=1).reshape_as(param)


if triton is not None:
    @triton.jit
    def write_gradient(dest, total, batch_stride, PARTIALS: tl.constexpr,
                       WIDTH: tl.constexpr = 1, COMPONENT: tl.constexpr = 0):
        """Emit one component per program. Stride is zero for a shared input."""
        row = tl.program_id(1).to(tl.int64)
        if PARTIALS:
            index = row * tl.num_programs(0) + tl.program_id(0)
            tl.store(dest + index * WIDTH + COMPONENT, total)
        else:
            tl.atomic_add(dest + row * batch_stride + COMPONENT, total, sem="relaxed")
