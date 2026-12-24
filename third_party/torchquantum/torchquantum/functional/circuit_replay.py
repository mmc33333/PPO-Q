"""Local fusion plans terminate at an existing readout or shard boundary."""
import os


class LocalFusion:
    def __init__(self, ops):
        self.ops = ops
        self.plan = None

    def try_run(self, device, cfg, slots):
        if (not cfg.effective_fusion or cfg.memory_mode != "none"
                or not device._get_raw_states().is_cuda or device.has_pending
                or device.__dict__.get("_tq_checkpoint_block")):
            return False
        from .circuit_fusion import SmallTapePlan
        from .circuit_large import LargeFusionPlan

        limit = min(8, int(os.environ.get("TQ_FUSION_SMALL_MAX_WIRES", "8")))
        kind = SmallTapePlan if 1 <= device.n_wires <= limit else LargeFusionPlan
        if not isinstance(self.plan, kind):
            self.plan = kind(self.ops)
        return self.plan.try_run(device, cfg, slots)

    def counts(self):
        return (self.plan.builds, self.plan.hits) if self.plan is not None else (0, 0)
