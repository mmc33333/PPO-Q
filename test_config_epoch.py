"""CPU checks for sharing and invalidation of TorchQuantum configuration snapshots."""
import gc
import os
import sys
import unittest
import weakref
from contextvars import copy_context
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent / "third_party" / "torchquantum"))
import torchquantum as tq
from torchquantum import backend_config as config


class ConfigEpochTests(unittest.TestCase):
    def setUp(self):
        env = patch.dict(os.environ)
        env.start()
        self.addCleanup(env.stop)
        for key in list(os.environ):
            if key.startswith("TQ_"):
                del os.environ[key]
        tq.reset_triton_config()
        self.addCleanup(tq.reset_triton_config)

    def test_live_environment_and_explicit_none(self):
        dev = tq.QuantumDevice(2)
        resolve = config.resolve_triton_config
        default = resolve(dev)
        self.assertIs(resolve(dev), default)
        os.environ["TQ_TRITON_TIER2"] = "off"
        self.assertEqual(resolve(dev).triton_level, 1)
        del os.environ["TQ_TRITON_TIER2"]
        os.environ.update(TQ_TRITON_FUSION="yes", TQ_MAX_FUSION_GATES="4", TQ_MEMORY_MODE=" AdjOint ")
        self.assertEqual(resolve(dev), tq.TritonConfig(2, True, 4, "adjoint"))
        os.environ["TQ_COMPLEX_BACKEND"] = "native"
        self.assertEqual(resolve(dev), tq.TritonConfig(0, False, 4, "adjoint"))
        dev.set_triton_config(max_fusion_gates=None)
        os.environ["TQ_MAX_FUSION_GATES"] = "invalid"
        self.assertIsNone(resolve(dev).max_fusion_gates)
        dev.reset_triton_config()
        with self.assertRaises(ValueError):
            resolve(dev)
        os.environ["TQ_MAX_FUSION_GATES"] = "none"
        self.assertIsNone(resolve(dev).max_fusion_gates)

    def test_scope_replay_and_sp_filtering(self):
        dev = tq.QuantumDevice(2, fusion=True)
        tq.set_triton_config(max_fusion_gates=4, sp_reorder=True)
        with tq.triton_config(max_fusion_gates=2, sp_product_init=True, sp_layout="dynamic"):
            ctx = copy_context()
            local = config.resolve_triton_config(dev)
            self.assertEqual(local, tq.TritonConfig(2, True, 2))
            full = dev.get_triton_config()
            self.assertEqual(full, tq.TritonConfig(2, True, 2, "none", True, True, "dynamic"))
            with config.activate_config(full):
                tq.reset_triton_config()
                dev.set_triton_config(fusion=False)
                os.environ["TQ_MEMORY_MODE"] = "checkpoint"
                self.assertIs(config.resolve_triton_config(dev), full)
                self.assertIs(dev.get_triton_config(), full)
            self.assertEqual(config.resolve_triton_config(dev), tq.TritonConfig(2, False, 2, "checkpoint"))
        self.assertEqual(dev.get_triton_config(), tq.TritonConfig(memory_mode="checkpoint"))
        self.assertEqual(ctx.run(dev.get_triton_config), tq.TritonConfig(2, False, 2, "checkpoint",
                                                                       True, False, "dynamic"))

    def test_warnings_and_errors_are_not_cached(self):
        tq.set_triton_config(fusion=True)
        os.environ["TQ_TRITON_TIER2"] = "0"
        for _ in range(2):
            with self.assertWarnsRegex(UserWarning, "requires triton_level=2"):
                self.assertFalse(tq.get_triton_config().fusion)
        with self.assertRaises(TypeError):
            tq.set_triton_config(fusion=1)
        with self.assertRaises(ValueError):
            tq.set_triton_config(max_fusion_gates=False)
        self.assertTrue(tq.QuantumDevice(2, triton_level=2).get_triton_config().fusion)

    def test_cache_is_bounded_and_retains_no_device(self):
        class Limit(int):
            pass

        dev = tq.QuantumDevice(2, triton_level=2, max_fusion_gates=4)
        ref = weakref.ref(dev)
        config.resolve_triton_config(dev)
        limit = Limit(8)
        limit.device = dev
        dev.set_triton_config(max_fusion_gates=limit)
        self.assertIs(config.resolve_triton_config(dev).max_fusion_gates, limit)
        del dev, limit
        gc.collect()
        self.assertIsNone(ref())
        size = config._cached_config.cache_info().maxsize
        self.assertIsNotNone(size)
        for i in range(size + 1):
            self.assertEqual(tq.set_triton_config(max_fusion_gates=i).max_fusion_gates, i)
        self.assertLessEqual(config._cached_config.cache_info().currsize, size)


if __name__ == "__main__":
    unittest.main()
