from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
from collections import deque
from dataclasses import asdict, dataclass
import json
import logging
import math
from pathlib import Path
import queue as queue_lib
import random
import signal
import time

try:
    import gymnasium as gym
    import numpy as np
    import torch
    import torch.multiprocessing as mp
    from torch import nn
    from torch.nn import functional as F
except ImportError as exc:
    raise SystemExit(
        'Need to install box2d'
    ) from exc

LOG = logging.getLogger("a3c")

LOG_2PI = math.log(2.0 * math.pi)
ACTION_SCALE = np.array([1.0, 0.5, 0.5], dtype=np.float32)
ACTION_BIAS = np.array([0.0, 0.5, 0.5], dtype=np.float32)
ACTION_LOW = np.array([-1.0, 0.0, 0.0], dtype=np.float32)
ACTION_HIGH = np.array([1.0, 1.0, 1.0], dtype=np.float32)
LOG_ACTION_SCALE = float(np.log(ACTION_SCALE).sum())


@dataclass
class Config:
    timesteps: int = 2_000_000
    numWorkers: int = 0
    t_max: int = 5
    learning_rate: float = 1e-4
    rmsprop_alpha: float = 0.99
    gamma: float = 0.99
    value_coef: float = 0.5
    entropy_coef: float = 0.001
    max_grad_norm: float = 0.5
    reward_scale: float = 0.1
    frame_stack: int = 4
    action_repeat: int = 4
    seed: int = 1
    torch_threads: int = 4
    save_every: int = 50_000
    log_every: float = 30.0
    output_dir: str = "runs/a3c_carracing"
    env_id: str = "auto"


class RacingObservation(gym.Wrapper):
    """Makes the RGB frames grayscale and sums rewards.
    """

    def __init__(self, env: gym.Env, stack: int, repeat: int):
        super().__init__(env)
        self.frames: deque = deque(maxlen=stack)
        self.repeat = repeat
        self.observation_space = gym.spaces.Box(0, 255, (stack, 96, 96), np.uint8)

    @staticmethod
    def gray(obs: np.ndarray) -> np.ndarray:
        return np.rint(obs @ np.array([0.299, 0.587, 0.114], np.float32)).astype(np.uint8)

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        frame = self.gray(obs)
        self.frames.clear()
        self.frames.extend(frame.copy() for _ in range(self.frames.maxlen))
        return np.stack(self.frames), info

    def step(self, action):
        reward_sum = 0.0
        for _ in range(self.repeat):
            obs, reward, terminated, truncated, info = self.env.step(action)
            reward_sum += float(reward)
            if terminated or truncated:
                break
        self.frames.append(self.gray(obs))
        return np.stack(self.frames), reward_sum, terminated, truncated, info


def resolve_env_id(requested: str = "auto") -> str:
    """Checks for car racing version
    """
    candidates = ("CarRacing-v3", "CarRacing-v2") if requested == "auto" else (requested,)
    for env_id in candidates:
        if env_id in gym.envs.registry:
            return env_id
    available = sorted(key for key in gym.envs.registry if key.startswith("CarRacing-v"))
    raise ValueError(
        f"The CarRacing environment {requested!r} is unavailable. "
        f"Installed versions: {available}"
    )


def make_env(cfg: Config, render: bool = False) -> gym.Env:
    env_id = resolve_env_id(cfg.env_id)
    env = gym.make(env_id, continuous=True,
                   render_mode="human" if render else None)
    return RacingObservation(env, cfg.frame_stack, cfg.action_repeat)


def latent_to_action(latent: np.ndarray) -> np.ndarray:
    action = np.tanh(latent) * ACTION_SCALE + ACTION_BIAS
    return np.clip(action, ACTION_LOW, ACTION_HIGH).astype(np.float32)


class ActorCritic(nn.Module):

    def __init__(self, stack: int):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(stack, 32, 8, 4), nn.ReLU(),
            nn.Conv2d(32, 64, 4, 2), nn.ReLU(),
            nn.Conv2d(64, 64, 3, 1), nn.ReLU(), nn.Flatten(),
            nn.Linear(64 * 8 * 8, 256), nn.ReLU(),
        )
        self.mu_head = nn.Linear(256, 3)
        self.std_head = nn.Linear(256, 3)
        self.value_head = nn.Linear(256, 1)
        for layer in self.modules():
            if isinstance(layer, (nn.Conv2d, nn.Linear)):
                nn.init.orthogonal_(layer.weight, math.sqrt(2))
                nn.init.zeros_(layer.bias)
        nn.init.orthogonal_(self.mu_head.weight, 0.01)
        nn.init.orthogonal_(self.std_head.weight, 0.01)
        nn.init.orthogonal_(self.value_head.weight, 1.0)
        with torch.no_grad():
            self.mu_head.bias[2] = -2.0
            self.std_head.bias.fill_(math.log(math.expm1(0.59)))

    def features(self, obs: torch.Tensor) -> torch.Tensor:
        return self.encoder(obs.float() / 255.0)

    def policy(self, features: torch.Tensor):
        mu = self.mu_head(features)
        std = (F.softplus(self.std_head(features)) + 0.01).clamp(max=2.0)
        return mu, std

    def act(self, obs: torch.Tensor, deterministic: bool = False) -> torch.Tensor:
        mu, std = self.policy(self.features(obs))
        latent = mu if deterministic else mu + std * torch.randn_like(mu)
        return latent.squeeze(0)


def a3c_loss(model: ActorCritic, states: torch.Tensor, final_state, latents: torch.Tensor,
             rewards: torch.Tensor, cfg: Config):
    """Computes n-step returns and actor-critic loss for a rollout segment.
    """
    k = states.shape[0]
    batch = states if final_state is None else torch.cat((states, final_state), dim=0)
    features = model.features(batch)
    mu, std = model.policy(features[:k])
    values = model.value_head(features).squeeze(-1)

    with torch.no_grad():
        running = values[k].detach() if final_state is not None else torch.zeros((), dtype=values.dtype)
        returns = torch.empty(k, dtype=values.dtype)
        for i in range(k - 1, -1, -1):
            running = rewards[i] + cfg.gamma * running
            returns[i] = running

    advantages = returns - values[:k]
    log_std = std.log()
    log_prob = (-0.5 * ((latents - mu) / std).pow(2) - log_std - 0.5 * LOG_2PI).sum(dim=-1)

    u_fresh = mu + std * torch.randn_like(mu)
    log_jacobian = 2.0 * (math.log(2.0) - u_fresh - F.softplus(-2.0 * u_fresh))
    entropy = (0.5 + 0.5 * LOG_2PI + log_std + log_jacobian + LOG_ACTION_SCALE).sum(dim=-1)

    policy_loss = -(log_prob * advantages.detach()).mean()
    value_loss = advantages.pow(2).mean()
    entropy_mean = entropy.mean()
    loss = policy_loss + cfg.value_coef * value_loss - cfg.entropy_coef * entropy_mean
    return loss, policy_loss.detach(), value_loss.detach(), entropy_mean.detach()


class SharedRMSprop(torch.optim.Optimizer):
    """RMSProp with shared memory state across worker processes.
    """

    def __init__(self, params, lr: float = 1e-4, alpha: float = 0.99, eps: float = 1e-5):
        super().__init__(params, dict(lr=lr, alpha=alpha, eps=eps))
        for group in self.param_groups:
            for p in group["params"]:
                self.state[p]["square_avg"] = torch.zeros_like(p)
        self.share_state()

    def share_state(self) -> None:
        for group in self.param_groups:
            for p in group["params"]:
                for value in self.state[p].values():
                    if torch.is_tensor(value):
                        value.share_memory_()

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr, alpha, eps = group["lr"], group["alpha"], group["eps"]
            for p in group["params"]:
                grad = p.grad
                if grad is None:
                    continue
                square_avg = self.state[p]["square_avg"]
                square_avg.mul_(alpha).addcmul_(grad, grad, value=1 - alpha)
                p.addcdiv_(grad, square_avg.sqrt().add_(eps), value=-lr)
        return loss


def save_checkpoint(path, model, optimizer, cfg, step, episodes):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    torch.save({"format_version": 1, "config": asdict(cfg), "model": model.state_dict(),
                "optimizer": optimizer.state_dict(), "step": step, "episodes": episodes}, temporary)
    os.replace(temporary, path)


def load_checkpoint(path, model, optimizer):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["model"])
    if optimizer is not None:
        optimizer.load_state_dict(checkpoint["optimizer"])
    return int(checkpoint["step"]), int(checkpoint["episodes"])


def worker_main(rank: int, cfg: Config, global_model: ActorCritic, optimizer, global_step,
                stop_event, results):
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    torch.set_num_threads(1)
    seed = cfg.seed + 1000 * (rank + 1)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    env = make_env(cfg)
    local = ActorCritic(cfg.frame_stack)
    local.train()
    obs, _ = env.reset(seed=seed)
    episode_return, episode_length = 0.0, 0
    try:
        while not stop_event.is_set() and global_step.value < cfg.timesteps:
            local.load_state_dict(global_model.state_dict())
            states, latents, rewards = [], [], []
            terminated = truncated = False
            for _ in range(cfg.t_max):
                states.append(obs)
                with torch.no_grad():
                    latent = local.act(torch.from_numpy(obs).unsqueeze(0)).numpy()
                obs, reward, terminated, truncated, _ = env.step(latent_to_action(latent))
                latents.append(latent)
                rewards.append(reward * cfg.reward_scale)
                episode_return += reward
                episode_length += 1
                if terminated or truncated:
                    break

            states_t = torch.from_numpy(np.stack(states))
            latents_t = torch.from_numpy(np.stack(latents)).float()
            rewards_t = torch.tensor(rewards, dtype=torch.float32)
            final_t = None if terminated else torch.from_numpy(obs).unsqueeze(0)

            loss, policy_loss, value_loss, entropy = a3c_loss(
                local, states_t, final_t, latents_t, rewards_t, cfg)
            local.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(local.parameters(), cfg.max_grad_norm)
            for local_param, global_param in zip(local.parameters(), global_model.parameters()):
                global_param.grad = local_param.grad
            lr = cfg.learning_rate * max(0.0, 1.0 - global_step.value / cfg.timesteps)
            for group in optimizer.param_groups:
                group["lr"] = lr
            optimizer.step()
            for global_param in global_model.parameters():
                global_param.grad = None

            with global_step.get_lock():
                global_step.value += len(rewards)
                current_step = global_step.value

            if terminated or truncated:
                results.put((rank, episode_return, episode_length, current_step,
                             float(policy_loss), float(value_loss), float(entropy)))
                episode_return, episode_length = 0.0, 0
                obs, _ = env.reset()
    finally:
        env.close()


def train(cfg: Config, checkpoint=None):
    n_workers = cfg.numWorkers if cfg.numWorkers > 0 else max(1, min(16, (os.cpu_count() or 1) - 1))
    ctx = mp.get_context("spawn")

    global_model = ActorCritic(cfg.frame_stack)
    optimizer = SharedRMSprop(global_model.parameters(), lr=cfg.learning_rate, alpha=cfg.rmsprop_alpha)
    step, episodes = (0, 0) if checkpoint is None else load_checkpoint(checkpoint, global_model, optimizer)
    if step >= cfg.timesteps:
        LOG.info("Checkpoint has already reached the requested total timesteps (%d)", step)
        return
    global_model.share_memory()
    optimizer.share_state()

    output = Path(cfg.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    global_step = ctx.Value("q", step)
    stop_event = ctx.Event()
    results = ctx.Queue()
    processes = []
    started = time.monotonic()
    initial_step = step
    last_saved_step = step
    last_log = started
    recent_returns = deque(maxlen=100)
    last_losses = (0.0, 0.0, 0.0)

    LOG.info("Starting A3C with %d workers", n_workers)
    with (output / "metrics.jsonl").open("a", encoding="utf-8") as log:
        try:
            for rank in range(n_workers):
                p = ctx.Process(
                    target=worker_main, daemon=True,
                    args=(rank, cfg, global_model, optimizer, global_step, stop_event, results))
                p.start()
                processes.append(p)

            while any(p.is_alive() for p in processes):
                try:
                    msg = results.get(timeout=1.0)
                    while True:
                        rank, ep_ret, ep_len, ep_step, p_loss, v_loss, ent = msg
                        episodes += 1
                        recent_returns.append(float(ep_ret))
                        last_losses = (p_loss, v_loss, ent)
                        log.write(json.dumps({"event": "episode", "step": int(ep_step),
                                              "worker": int(rank), "return": float(ep_ret),
                                              "decisions": int(ep_len)}) + "\n")
                        msg = results.get_nowait()
                except queue_lib.Empty:
                    pass

                current = int(global_step.value)
                now = time.monotonic()
                if now - last_log >= cfg.log_every:
                    last_log = now
                    speed = (current - initial_step) / max(now - started, 1e-6)
                    mean_ret = float(np.mean(recent_returns)) if recent_returns else None
                    log.write(json.dumps({
                        "event": "update", "step": current, "episodes": episodes,
                        "mean_return_100": mean_ret, "decisions_per_second": speed,
                        "policy_loss": last_losses[0], "value_loss": last_losses[1],
                        "entropy": last_losses[2],
                    }) + "\n")
                    log.flush()
                    LOG.info("step=%d return=%s value_loss=%.4f entropy=%.4f decisions/s=%.1f",
                             current, mean_ret, last_losses[1], last_losses[2], speed)

                if current - last_saved_step >= cfg.save_every:
                    save_checkpoint(output / "latest.pt", global_model, optimizer, cfg, current, episodes)
                    last_saved_step = current
        except KeyboardInterrupt:
            LOG.info("Keyboard interrupt :(")
        else:
            LOG.info("Training completed!!!!!!!!")
        finally:
            stop_event.set()
            for p in processes:
                p.join(timeout=5.0)
                if p.is_alive():
                    p.terminate()
            log.flush()

    save_checkpoint(output / "latest.pt", global_model, optimizer, cfg, int(global_step.value), episodes)


def evaluate(cfg: Config, checkpoint, episodes: int, render: bool = False):
    """Runs the policy and shows the gui"""
    model = ActorCritic(cfg.frame_stack)
    load_checkpoint(checkpoint, model, None)
    model.eval()
    env = make_env(cfg, render=render)
    returns = []
    try:
        for episode in range(episodes):
            obs, _ = env.reset(seed=cfg.seed + episode)
            episode_return = 0.0
            while True:
                with torch.no_grad():
                    latent = model.act(torch.from_numpy(obs).unsqueeze(0), deterministic=True).numpy()
                obs, reward, terminated, truncated, _ = env.step(latent_to_action(latent))
                episode_return += reward
                if terminated or truncated:
                    break
            returns.append(episode_return)
            LOG.info("Evaluation episode %d/%d: raw return %.2f",
                     episode + 1, episodes, episode_return)
    finally:
        env.close()
    LOG.info("Evaluation mean return %.2f +/- %.2f over %d episodes",
             float(np.mean(returns)), float(np.std(returns)), episodes)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", choices=("train", "eval"), default="train")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--eval-episodes", type=int, default=5)
    parser.add_argument("--render", action="store_true",
                        help="Show the environment during evaluation")
    for key, default in asdict(Config()).items():
        parser.add_argument("--" + key.replace("_", "-"), type=type(default), default=default)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = Config(**{key: getattr(args, key) for key in asdict(Config())})
    torch.set_num_threads(cfg.torch_threads)
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    if args.eval_episodes < 1:
        parser.error("--eval-episodes must be positive!!")
    if (args.mode == "eval" or args.resume) and args.checkpoint is None:
        parser.error("--checkpoint is required for evaluation or resuming!!")
    if args.mode == "train" and args.checkpoint is not None and not args.resume:
        parser.error("Use --resume with --checkpoint when training!!!!")
    if args.mode == "eval" and args.resume:
        parser.error("--resume is only valid in training mode!!!!!!!!!")
    cfg.env_id = resolve_env_id(cfg.env_id)
    LOG.info("Environment: %s (Gymnasium %s)", cfg.env_id, gym.__version__)
    if args.mode == "eval":
        evaluate(cfg, args.checkpoint, args.eval_episodes, render=args.render)
    else:
        train(cfg, args.checkpoint)


if __name__ == "__main__":
    main()