import argparse
import ast
import os
import numpy as np
if not hasattr(np, "float_"):
    np.float_ = np.float64
import torch
import gymnasium as gym
from PIL import Image

from model.models import DiscreteActor, ContinuousActor
from model.utils import setup_training, get_config_path, _patch_box2d_numpy2


def load_norm_stats(stats_path):
    mean, var = None, None
    if stats_path and os.path.exists(stats_path):
        with open(stats_path, "r") as f:
            for line in f:
                if line.startswith("Mean:"):
                    mean = np.array(ast.literal_eval(line.split("Mean:", 1)[1].strip()), dtype=np.float32)
                elif line.startswith("Variance:"):
                    var = np.array(ast.literal_eval(line.split("Variance:", 1)[1].strip()), dtype=np.float32)
    return mean, var


def main():
    parser = argparse.ArgumentParser(description="Evaluate a trained PPO-Q actor and export a GIF.")
    parser.add_argument("config", type=str, help="Config name in config/ (e.g., CartPole, Pendulum)")
    parser.add_argument("--weights", type=str, required=True, help="Path to PPO_actor.pt or its parent folder")
    parser.add_argument("--out", type=str, required=True, help="Output .gif path")
    parser.add_argument("--episodes", type=int, default=3, help="Number of eval episodes; best episode is saved to GIF")
    parser.add_argument("--seed", type=int, default=42, help="Evaluation seed")
    parser.add_argument("--fps", type=int, default=30, help="GIF frames per second")
    parser.add_argument("--stride", type=int, default=2, help="Keep every N-th frame to keep GIF size compact")
    parser.add_argument("--max-frames", type=int, default=300, help="Max frames in exported GIF")
    parser.add_argument("--device", type=str, default="cpu", help="Inference device (cpu or cuda)")
    args_cli = parser.parse_args()

    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

    config_path = get_config_path(args_cli.config)
    args = setup_training(config_path)

    if os.path.isdir(args_cli.weights):
        actor_path = os.path.join(args_cli.weights, "PPO_actor.pt")
        stats_path = os.path.join(args_cli.weights, "PPO_norm_stats.txt")
    else:
        actor_path = args_cli.weights
        stats_path = os.path.join(os.path.dirname(actor_path), "PPO_norm_stats.txt")

    mean, var = load_norm_stats(stats_path)

    if args.is_continuous and args.env_name == "LunarLander-v2":
        _patch_box2d_numpy2()
        env = gym.make("LunarLander-v2", continuous=True, render_mode="rgb_array")
    else:
        env = gym.make(args.env_name, render_mode="rgb_array")

    args.state_dim = env.observation_space.shape[0]
    args.action_dim = env.action_space.shape[0] if args.is_continuous else env.action_space.n

    device = torch.device(args_cli.device)
    if args.is_continuous:
        actor = ContinuousActor(
            n_wires=args.n_wires,
            n_blocks=args.n_blocks,
            input_dim=args.state_dim,
            output_dim=args.action_dim,
            ini_method=args.ini_method,
        ).to(device)
    else:
        actor = DiscreteActor(
            n_wires=args.n_wires,
            n_blocks=args.n_blocks,
            input_dim=args.state_dim,
            output_dim=args.action_dim,
            ini_method=args.ini_method,
        ).to(device)

    state_dict = torch.load(actor_path, map_location=device, weights_only=True)
    actor.load_state_dict(state_dict)
    actor.eval()

    best_return = -1e18
    best_frames = []
    returns = []

    for ep in range(args_cli.episodes):
        obs, _ = env.reset(seed=args_cli.seed + ep)
        frames = []
        ep_ret = 0.0
        step = 0
        done = False
        use_sample = (ep >= max(1, args_cli.episodes // 2))
        while not done:
            if getattr(env.unwrapped, "last_u", None) is not None:
                try:
                    env.unwrapped.last_u = float(np.asarray(env.unwrapped.last_u).reshape(-1)[0])
                except Exception:
                    pass
            frame = env.render()
            if frame is not None and (step % args_cli.stride == 0) and len(frames) < args_cli.max_frames:
                frames.append(Image.fromarray(frame))

            s_in = obs.astype(np.float32)
            if mean is not None and var is not None:
                s_in = np.clip((s_in - mean) / np.sqrt(var + 1e-8), -10.0, 10.0)
            s_t = torch.tensor(s_in, dtype=torch.float32, device=device).unsqueeze(0)

            with torch.no_grad():
                if args.is_continuous:
                    if use_sample:
                        a_unit = actor.get_dist(s_t).sample().cpu().numpy()[0]
                    else:
                        alpha, beta = actor(s_t)
                        a_unit = (alpha / (alpha + beta)).cpu().numpy()[0]
                    action = env.action_space.low + a_unit * (env.action_space.high - env.action_space.low)
                else:
                    probs = actor(s_t)
                    if use_sample:
                        action = int(torch.distributions.Categorical(probs=probs).sample().item())
                    else:
                        action = int(torch.argmax(probs, dim=-1).item())

            obs, reward, terminated, truncated, _ = env.step(action)
            ep_ret += float(reward)
            done = terminated or truncated
            step += 1

        returns.append(ep_ret)
        if ep_ret > best_return:
            best_return = ep_ret
            best_frames = frames

    env.close()

    os.makedirs(os.path.dirname(os.path.abspath(args_cli.out)), exist_ok=True)
    if best_frames:
        duration_ms = max(20, int(1000 / args_cli.fps))
        best_frames[0].save(
            args_cli.out,
            save_all=True,
            append_images=best_frames[1:],
            duration=duration_ms,
            loop=0,
            optimize=True,
        )
    print(
        f"GIF_SAVED | config={args_cli.config} | env={args.env_name} | "
        f"eval_returns={[round(r, 2) for r in returns]} | best={best_return:.2f} | "
        f"frames={len(best_frames)} | out={args_cli.out}"
    )


if __name__ == "__main__":
    main()
