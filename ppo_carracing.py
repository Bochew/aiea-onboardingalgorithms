from __future__ import annotations

import argparse
from collections import deque
from dataclasses import asdict, dataclass
import json
import logging
import math
import os
from pathlib import Path
import random
import time

try:
    import gymnasium as gym
    import numpy as np
    import torch
    from torch import nn
    from torch.distributions import Normal
    from torch.nn import functional as F
except ImportError as exc:
    raise SystemExit(
        'Need to install box2d'
    ) from exc

LOG = logging.getLogger("ppo")


@dataclass
class Config:
    timesteps: int = 1_000_000
    numOfEnvs: int = 4
    rolloutSteps: int = 256
    minibatchSize: int = 128
    update_epochs: int = 10
    learning_rate: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_coef: float = 0.2
    value_coef: float = 0.5
    entropy_coef: float = 0.01
    max_grad_norm: float = 0.5
    target_kl: float = 0.03  
    reward_scale: float = 0.01
    frame_stack: int = 4
    action_repeat: int = 4
    seed: int = 1
    torch_threads: int = 4
    save_every: int = 10
    output_dir: str = "runs/ppo_carracing"
    device: str = "auto"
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


class ActorCritic(nn.Module):

    def __init__(self, stack: int):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(stack, 32, 8, 4), nn.ReLU(),
            nn.Conv2d(32, 64, 4, 2), nn.ReLU(),
            nn.Conv2d(64, 64, 3, 1), nn.ReLU(), nn.Flatten(),
            nn.Linear(64 * 8 * 8, 256), nn.ReLU(),
        )
        self.actor = nn.Linear(256, 3)
        self.critic = nn.Linear(256, 1)
        self.log_std = nn.Parameter(torch.full((3,), -0.5))
        self.register_buffer("action_scale", torch.tensor([1., 0.5, 0.5]))
        self.register_buffer("action_bias", torch.tensor([0., 0.5, 0.5]))
        for layer in self.modules():
            if isinstance(layer, (nn.Conv2d, nn.Linear)):
                nn.init.orthogonal_(layer.weight, math.sqrt(2))
                nn.init.zeros_(layer.bias)
        nn.init.orthogonal_(self.actor.weight, 0.01)
        nn.init.orthogonal_(self.critic.weight, 1.0)

    def features(self, obs):
        return self.encoder(obs.float() / 255.0)

    def value(self, obs):
        return self.critic(self.features(obs)).squeeze(-1)

    def distribution(self, features):
        return Normal(self.actor(features), self.log_std.clamp(-5, 2).exp())

    def log_prob(self, dist, latent):
        log_jacobian = 2 * (math.log(2) - latent - F.softplus(-2 * latent))
        return (dist.log_prob(latent) - log_jacobian - self.action_scale.log()).sum(-1)

    def act(self, obs, deterministic=False):
        features = self.features(obs)
        dist = self.distribution(features)
        latent = dist.mean if deterministic else dist.sample()
        action = latent.tanh() * self.action_scale + self.action_bias
        return action, latent, self.log_prob(dist, latent), self.critic(features).squeeze(-1)

    def evaluate(self, obs, latent):
        features = self.features(obs)
        dist = self.distribution(features)
        entropy = -self.log_prob(dist, dist.rsample())
        return self.log_prob(dist, latent), entropy, self.critic(features).squeeze(-1)


def compute_gae(rewards, values, next_values, terminated, ended, gamma, lam):
    """Bootstrap truncations, but never propagate advantages across resets.

    next_values must describe the actual next observation BEFORE any reset.
    True terminal states have zero bootstrap, even if also marked truncated.
    """
    advantages = np.zeros_like(rewards, dtype=np.float32)
    carry = np.zeros(rewards.shape[1], dtype=np.float32)
    for t in reversed(range(len(rewards))):
        delta = rewards[t] + gamma * next_values[t] * (~terminated[t]) - values[t]
        carry = delta + gamma * lam * (~ended[t]) * carry
        advantages[t] = carry
    return advantages, advantages + values


def update(model, optimizer, batch, cfg, device):
    obs, latents, old_logp, advantages, returns = batch
    advantages = (advantages - advantages.mean()) / max(float(advantages.std()), 1e-8)
    n = len(obs)
    metrics = np.zeros(5, dtype=np.float64)
    samples = 0
    stopped = False
    for _ in range(cfg.update_epochs):
        for indices in np.array_split(np.random.permutation(n), math.ceil(n / cfg.minibatchSize)):
            x, u, old, adv, target = (
                torch.as_tensor(a[indices], device=device)
                for a in (obs, latents, old_logp, advantages, returns)
            )
            logp, entropy, value = model.evaluate(x, u)
            log_ratio = logp - old
            ratio = log_ratio.exp()
            kl = ((ratio - 1) - log_ratio).mean()
            if cfg.target_kl and kl.item() > cfg.target_kl:
                stopped = True
                break
            #papoi
            policy_loss = -torch.minimum(ratio * adv, ratio.clamp(
                1 - cfg.clip_coef, 1 + cfg.clip_coef) * adv).mean()
            value_loss = F.mse_loss(value, target)
            entropy_mean = entropy.mean()
            loss = policy_loss + cfg.value_coef * value_loss - cfg.entropy_coef * entropy_mean
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
            optimizer.step()
            with torch.no_grad():
                clip_fraction = ((ratio - 1).abs() > cfg.clip_coef).float().mean()
            metrics += np.array([policy_loss.item(), value_loss.item(), entropy_mean.item(),
                                 kl.item(), clip_fraction.item()]) * len(indices)
            samples += len(indices)
        if stopped:
            break
    result = dict(zip(("policy_loss", "value_loss", "entropy", "approx_kl", "clip_fraction"),
                      (metrics / max(samples, 1)).tolist()))
    result["kl_early_stop"] = stopped
    return result


def save_checkpoint(path, model, optimizer, cfg, step, iteration):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    torch.save({"format_version": 1, "config": asdict(cfg), "model": model.state_dict(),
                "optimizer": optimizer.state_dict(), "step": step, "iteration": iteration}, temporary)
    os.replace(temporary, path)


def load_checkpoint(path, model, optimizer, cfg, device):
    checkpoint = torch.load(path, map_location=device)
    model.load_state_dict(checkpoint["model"])
    if optimizer is not None:
        optimizer.load_state_dict(checkpoint["optimizer"])
    return int(checkpoint["step"]), int(checkpoint["iteration"])


def train(cfg, model, device, checkpoint=None, render=False):
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate, eps=1e-5)
    step, iteration = (0, 0) if checkpoint is None else load_checkpoint(
        checkpoint, model, optimizer, cfg, device)
    if step >= cfg.timesteps:
        LOG.info("Checkpoint hasalready reached the requested total timesteps (%d)", step)
        return
    envs = []
    output = Path(cfg.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    initial_step = step
    recent_returns = deque(maxlen=100)
    episode_returns = np.zeros(cfg.numOfEnvs, np.float64)
    episode_lengths = np.zeros(cfg.numOfEnvs, np.int64)
    model.train()
    try:
        for index in range(cfg.numOfEnvs):
            envs.append(make_env(cfg, render=render and index == 0))
        observations = np.stack([env.reset(seed=cfg.seed + i)[0] for i, env in enumerate(envs)])
        with (output / "metrics.jsonl").open("a", encoding="utf-8") as log:
            while step < cfg.timesteps:
                horizon = min(cfg.rolloutSteps, math.ceil((cfg.timesteps - step) / cfg.numOfEnvs))
                shape = (horizon, cfg.numOfEnvs)
                pixels = np.empty((*shape, cfg.frame_stack, 96, 96), np.uint8)
                latent_buffer = np.empty((*shape, 3), np.float32)
                logps, values, next_values, rewards = [np.empty(shape, np.float32) for _ in range(4)]
                terminals, ends = [np.empty(shape, bool) for _ in range(2)]
                for t in range(horizon):
                    pixels[t] = observations
                    with torch.no_grad():
                        action, latent, logp, value = model.act(torch.as_tensor(observations, device=device))
                    actions = action.cpu().numpy()
                    latent_buffer[t], logps[t], values[t] = latent.cpu().numpy(), logp.cpu().numpy(), value.cpu().numpy()
                    next_obs = []
                    for i, env in enumerate(envs):
                        obs, reward, terminated, truncated, _ = env.step(actions[i])
                        next_obs.append(obs)
                        rewards[t, i] = reward * cfg.reward_scale
                        terminals[t, i] = terminated
                        ends[t, i] = terminated or truncated
                        episode_returns[i] += reward
                        episode_lengths[i] += 1
                    observations = np.stack(next_obs)
                    with torch.no_grad():
                        next_values[t] = model.value(torch.as_tensor(observations, device=device)).cpu().numpy()
                    for i, env in enumerate(envs):
                        if ends[t, i]:
                            recent_returns.append(float(episode_returns[i]))
                            log.write(json.dumps({"event": "episode", "step": step + cfg.numOfEnvs,
                                                  "env": i, "return": float(episode_returns[i]),
                                                  "decisions": int(episode_lengths[i])}) + "\n")
                            episode_returns[i] = episode_lengths[i] = 0
                            observations[i] = env.reset()[0]
                    step += cfg.numOfEnvs
                advantages, returns = compute_gae(rewards, values, next_values, terminals, ends,
                                                  cfg.gamma, cfg.gae_lambda)
                for group in optimizer.param_groups:
                    group["lr"] = cfg.learning_rate * max(0.0, 1 - (step - horizon * cfg.numOfEnvs) / cfg.timesteps)
                batch = (pixels.reshape(-1, cfg.frame_stack, 96, 96), latent_buffer.reshape(-1, 3),
                         logps.ravel(), advantages.ravel(), returns.ravel())
                metrics = update(model, optimizer, batch, cfg, device)
                iteration += 1
                metrics.update(event="update", step=step, iteration=iteration,
                               decisions_per_second=(step - initial_step) / max(time.monotonic() - started, 1e-6),
                               mean_return_100=float(np.mean(recent_returns)) if recent_returns else None)
                log.write(json.dumps(metrics, allow_nan=False) + "\n")
                log.flush()
                LOG.info("step=%d return=%s value_loss=%.4f KL=%.5f decisions/s=%.1f", step,
                         metrics["mean_return_100"], metrics["value_loss"], metrics["approx_kl"],
                         metrics["decisions_per_second"])
                if iteration % cfg.save_every == 0:
                    save_checkpoint(output / "latest.pt", model, optimizer, cfg, step, iteration)
    except KeyboardInterrupt:
        LOG.info("Keyboard interrupt :(")
    else:
        LOG.info("Training completed!!!!!!!!")
    finally:
        for env in envs:
            env.close()
    save_checkpoint(output / "latest.pt", model, optimizer, cfg, step, iteration)


def evaluate(cfg, model, device, checkpoint, episodes, render=False):
    """Runs the policy and shows the gui"""
    load_checkpoint(checkpoint, model, None, cfg, device)
    model.eval()
    env = make_env(cfg, render=render)
    returns = []
    try:
        for episode in range(episodes):
            obs, _ = env.reset(seed=cfg.seed + episode)
            episode_return = 0.0
            while True:
                with torch.no_grad():
                    action = model.act(
                        torch.as_tensor(obs[None], device=device), deterministic=True
                    )[0]
                obs, reward, terminated, truncated, _ = env.step(action[0].cpu().numpy())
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
                        help="Show the environment during training or evaluation")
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
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if cfg.device == "auto" else cfg.device)
    LOG.info("Device: %s; seed: %d", device, cfg.seed)
    model = ActorCritic(cfg.frame_stack).to(device)
    if args.mode == "eval":
        evaluate(cfg, model, device, args.checkpoint, args.eval_episodes, render=args.render)
    else:
        train(cfg, model, device, args.checkpoint, render=args.render)


if __name__ == "__main__":
    main()
