"""Differentiable communication for one MSB-first state per process group.

The same circuit, trainable parameters, inputs and scalar loss must be used by
all ranks. Only the state is sharded. There is no DDP averaging in this group.
"""
from collections import defaultdict

import torch
import torch.distributed as dist
from torch.autograd.function import once_differentiable


def _real(x):
    x = x.resolve_conj().resolve_neg().contiguous()
    return torch.view_as_real(x) if x.is_complex() else x


def _sum(x):
    # In-place collectives must never overwrite a saved tensor or a grad view.
    y = x.resolve_conj().resolve_neg().clone(memory_format=torch.contiguous_format)
    if dist.get_world_size() > 1:
        dist.all_reduce(_real(y))
    return y


class Sum(torch.autograd.Function):
    """An internal reduction has a SUM adjoint. A replicated readout has one loss."""

    @staticmethod
    def forward(ctx, x, replicated_loss):
        ctx.replicated_loss = replicated_loss
        return _sum(x)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        return (grad if ctx.replicated_loss else _sum(grad)), None


class _Replicated(torch.autograd.Function):
    """Coalesce the parameter contributions of a whole circuit segment."""

    @staticmethod
    def forward(ctx, *params):
        return tuple(p.view_as(p) for p in params)

    @staticmethod
    @once_differentiable
    def backward(ctx, *grads):
        result = [None] * len(grads)
        buckets = defaultdict(list)
        for i, g in enumerate(grads):
            buckets[g.device, g.dtype].append(i)
        for ids in buckets.values():
            parts = [grads[i].reshape(-1) for i in ids]
            buf = torch.cat(parts)
            dist.all_reduce(_real(buf))
            for i, g in zip(ids, buf.split([p.numel() for p in parts])):
                result[i] = g.view_as(grads[i])
        return tuple(result)


def replicate(params, device):
    """One edge per distinct trainable tensor, including shared gate matrices."""
    if not torch.is_grad_enabled() or dist.get_world_size() == 1:
        return {}
    unique = {id(p): p.to(device) for p in params
              if isinstance(p, torch.Tensor) and p.requires_grad}
    return dict(zip(unique, _Replicated.apply(*unique.values()))) if unique else {}


class _Exchange(torch.autograd.Function):
    """Swap a rank bit and a local axis. The transpose is the same permutation."""

    @staticmethod
    def forward(ctx, x, link, mask, axis):
        ctx.args = link, mask, axis
        return link.exchange(x, mask, axis)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        link, mask, axis = ctx.args
        return link.exchange(grad, mask, axis), None, None, None


class Link:
    """Pairwise transfers on the default group. All partners enter in lockstep."""

    # Additional packing storage stays bounded even on very wide circuits.
    chunk_bytes = 16 * 1024 * 1024

    def __init__(self, n_bits):
        if not dist.is_initialized():
            raise RuntimeError("distributed=True requires an initialized torch.distributed process group")
        self.size = dist.get_world_size()
        self.rank = dist.get_rank()
        if self.size & (self.size - 1):
            raise ValueError("State parallelism needs a power-of-two group")
        self.k = self.size.bit_length() - 1
        if n_bits < self.k:
            raise ValueError("More ranks than state amplitudes")
        # Forward scheduling decisions, independent of backward/replay traffic.
        self.product_gates = 0
        self.reordered_gates = 0
        self.layout_swaps = 0
        self.transfers = 0
        self.sent_bytes = 0

    def agree_segment(self, device, pristine, **fields):
        """Check a deferred segment once, before ranks can choose different swaps.

        A user may edit just one rank's zero shard. Share its eligibility in
        the same collective, falling back to the original gates on every rank.
        All processes still have to submit the same circuit and readouts.
        """
        if self.size == 1:
            return pristine
        # A collective may write its outputs outside the caller's inference scope.
        with torch.inference_mode(False):
            row = torch.tensor((*fields.values(), pristine), device=device, dtype=torch.int64)
            rows = [torch.empty_like(row) for _ in range(self.size)]
            dist.all_gather(rows, row)
            rows = torch.stack(rows).tolist()
        if any(row[:-1] != rows[0][:-1] for row in rows[1:]):
            different = [name for i, name in enumerate(fields)
                         if any(row[i] != rows[0][i] for row in rows[1:])]
            raise RuntimeError("SP configuration or segment mismatch across ranks: "
                               + ", ".join(different))
        return all(row[-1] for row in rows)

    def mask(self, position):
        return 1 << (self.k - 1 - position)

    def bit(self, position):
        return int(bool(self.rank & self.mask(position)))

    def swap(self, x, mask, axis=None):
        return _Exchange.apply(x, self, mask, axis)

    def _pair(self, send, recv, peer):
        a, b = _real(send), _real(recv)
        reqs = dist.batch_isend_irecv([
            dist.P2POp(dist.isend, a, peer),
            dist.P2POp(dist.irecv, b, peer),
        ])
        for work in reqs:
            work.wait()
        self.sent_bytes += a.numel() * a.element_size()

    def exchange(self, state, mask, axis):
        self.transfers += 1
        peer = self.rank ^ mask
        x = state.resolve_conj().resolve_neg().contiguous()
        out = torch.empty_like(x)
        if axis is None:
            # Only used by the streamed matrix path when the gate cannot fit locally.
            self._pair(x, out, peer)
            return out
        own = int(bool(self.rank & mask))
        tail = 1 << (x.ndim - 1 - axis)
        rows = max(1, self.chunk_bytes // (tail * x.element_size()))
        src, dst = x.view(-1, 2, tail), out.view(-1, 2, tail)
        dst[:, own].copy_(src[:, own])
        # When a whole row is larger than a chunk, split along the inner axis.
        cols = min(tail, self.chunk_bytes // x.element_size())
        for i in range(0, src.shape[0], rows):
            for j in range(0, tail, cols):
                idx = (slice(i, i + rows), 1 - own, slice(j, j + cols))
                # A contiguous row can land directly in the output. Otherwise
                # release both packing buffers before submitting the next chunk.
                target = dst[idx]
                if target.is_contiguous():
                    self._pair(src[idx], target, peer)
                else:
                    send = src[idx].contiguous()
                    recv = torch.empty_like(send)
                    self._pair(send, recv, peer)
                    target.copy_(recv)
                    del send, recv
        return out
