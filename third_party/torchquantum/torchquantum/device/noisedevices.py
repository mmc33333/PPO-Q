"""
MIT License

Copyright (c) 2020-present TorchQuantum Authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""

import torch
import numpy as np

from torchquantum.macro import C_DTYPE
from torchquantum.functional import func_name_dict, func_name_dict_collect
from typing import Union
from ..backend_config import _UNSET, _init_instance_config
from .devices import _PendingStateDevice

__all__ = ["NoiseDevice"]


class NoiseDevice(_PendingStateDevice):
    _tq_buffer_name = "densities"

    def __init__(
        self,
        n_wires: int,
        device_name: str = "noisedevice",
        bsz: int = 1,
        device: Union[torch.device, str] = "cpu",
        record_op: bool = False,
        *, triton_level=None, fusion=None, max_fusion_gates=_UNSET, memory_mode=None,
        distributed: bool = False,
        sp_product_init=None, sp_reorder=None, sp_layout=None,
    ):
        """A quantum device that support the density matrix simulation
        Args:
            n_wires: number of qubits
            device_name: name of the quantum device
            bsz: batch size of the quantum state
            device: which classical computing device to use, 'cpu' or 'cuda'
            distributed: shard the row-major density tensor over an initialized default group.
            sp_product_init: accepted for compatibility, never used for density matrices.
            sp_reorder: group independent one-wire gates in a sharded segment.
            sp_layout: sharded wire placement policy (restore, dynamic or lookahead).
            record_op: whether to record the operations on the quantum device and then
                they can be used to construct a static computation graph
        """
        super().__init__()
        _init_instance_config(self, triton_level, fusion, max_fusion_gates, memory_mode,
                              sp_product_init, sp_reorder, sp_layout)
        # number of qubits
        # the states are represented in a multi-dimension tensor
        # from left to right: qubit 0 to n
        self.n_wires = n_wires
        self.device_name = device_name
        self.bsz = bsz
        self.device = device

        if not isinstance(distributed, bool):
            raise TypeError("distributed must be a bool")
        self.distributed = distributed
        if distributed:
            from ..distributed.engine import Shards
            self._sp = Shards(self, density=True)
        dims = self._sp.local if distributed else 2 * n_wires
        _density = torch.zeros(1 << dims, dtype=C_DTYPE, device=device if distributed else None)
        if not distributed or self._sp.link.rank == 0:
            _density[0] = 1 + 0j
        _density = torch.reshape(_density, [2] * dims)
        self._dims = 2 * self.n_wires
        self.register_buffer("density", _density)

        repeat_times = [bsz] + [1] * len(self.density.shape)  # type: ignore
        self.register_buffer("densities", self.density.repeat(*repeat_times))

        self.record_op = record_op
        self.op_history = []

    def _get_raw_densities(self):
        return self._buffers["densities"]

    def _set_raw_densities(self, val):
        self._buffers["densities"] = val

    @property
    def name(self):
        """Return the name of the device."""
        return self.__class__.__name__

    def __repr__(self):
        return f" class: {self.name} \n device name: {self.device_name} \n number of qubits: {self.n_wires} \n batch size: {self.bsz} \n current computing device: {self.density.device} \n recording op history: {self.record_op} \n current states: {repr(self.get_probs_1d().cpu().detach().numpy())}"


    '''
    Get the probability of measuring each state to a one dimension
    tensor
    '''
    def get_probs_1d(self):
        """Return the states in a 1d tensor."""
        if self.distributed:
            from ..distributed.readout import _diagonal
            return _diagonal(self)[0]
        bsz = self.densities.shape[0]
        densities2d=torch.reshape(self.densities, [bsz, 2**self.n_wires,2**self.n_wires])
        return torch.diagonal(densities2d, offset=0, dim1=1, dim2=2)

    def get_prob_1d(self):
        """Return the state in a 1d tensor."""
        if self.distributed:
            stride = (1 << self.n_wires) + 1
            offset = (-self._sp.link.rank * self.density.numel()) % stride
            return self.density.flatten()[offset::stride].real
        density2d=torch.reshape(self.density, [2**self.n_wires,2**self.n_wires])
        return torch.diagonal(density2d, offset=0, dim1=0, dim2=1)


for func_name, func in func_name_dict.items():
    setattr(NoiseDevice, func_name, func)

for func_name, func in func_name_dict_collect.items():
    setattr(NoiseDevice, func_name, func)
