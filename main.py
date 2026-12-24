"""PPO-Q entry point. Keep torch imports out of spawned Gym workers."""
import argparse


def add_sp_options(parser):
    """Shared circuit options. Omitted SP policies inherit TorchQuantum settings."""
    parser.add_argument("--circuit-cache", action=argparse.BooleanOptionalAction, default=False,
                        help="Reuse fixed PQC execution plans across batches, with or without SP (default off)")
    parser.add_argument("--sp-product-init", action=argparse.BooleanOptionalAction,
                        help="Batch eligible separable initial gates under SP (default off)")
    parser.add_argument("--sp-reorder", action=argparse.BooleanOptionalAction,
                        help="Group independent single-wire gates under SP (default off)")
    parser.add_argument("--sp-layout", choices=("restore", "dynamic", "lookahead"),
                        help="SP layout after a swap: restore per gate, keep, or plan ahead (default lookahead)")


def main():
    parser = argparse.ArgumentParser(description="Train a PPO-Q policy locally or with torchrun.")
    parser.add_argument("config", nargs="?", default="CartPole", help="Preset name from config/")
    parser.add_argument("--seed", type=int, help="Override the preset's base seed")
    parser.add_argument("--max-train-steps", type=int, help="Global interaction budget, rounded down to full rollouts")
    parser.add_argument("--fused-adam", action="store_true", help="Use PyTorch's optional fused Adam implementation")
    parser.add_argument("--state-parallel", action="store_true",
                        help="Shard each quantum state over the torchrun group. Default: single device or DDP")
    add_sp_options(parser)
    parser.add_argument("--output-dir", default=".", help="Parent directory for runs/ and weights/")
    cli = parser.parse_args()

    from model.distributed import training_runtime
    from model.utils import get_config_path, setup_training

    try:
        args = setup_training(get_config_path(cli.config))
    except FileNotFoundError as error:
        parser.error(str(error))
    if cli.seed is not None:
        args.seed = cli.seed
    if cli.max_train_steps is not None:
        args.max_train_steps = cli.max_train_steps
    args.fused_adam = cli.fused_adam
    args.state_parallel = cli.state_parallel
    args.circuit_cache = cli.circuit_cache
    args.sp_product_init = cli.sp_product_init
    args.sp_reorder = cli.sp_reorder
    args.sp_layout = cli.sp_layout

    with training_runtime() as runtime:
        from model.trainer import trainer

        trainer(args, runtime, output_dir=cli.output_dir)


if __name__ == "__main__":
    main()
