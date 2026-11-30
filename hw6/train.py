from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from torch import nn
from torch.distributions import Normal

DEVICE = torch.device("cpu")


class EpisodeReturnMonitor(gym.Wrapper):
    """Small helper that records complete episode returns and lengths."""

    def __init__(self, env):
        super().__init__(env)
        self.returns = []
        self.lengths = []
        self._return = 0.0
        self._length = 0

    def reset(self, **kwargs):
        self._return = 0.0
        self._length = 0
        return self.env.reset(**kwargs)

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self._return += float(reward)
        self._length += 1
        if terminated or truncated:
            self.returns.append(self._return)
            self.lengths.append(self._length)
        return obs, reward, terminated, truncated, info


class ReplayBuffer:
    """Fixed-capacity FIFO buffer with O(1) addition and vectorized sampling."""

    def __init__(self, size: int, state_dim: int, action_dim: int):
        self.maxsize = size
        self.pos = 0
        self.full = False
        self.states = np.zeros((size, state_dim), dtype=np.float32)
        self.actions = np.zeros((size, action_dim), dtype=np.float32)
        self.rewards = np.zeros(size, dtype=np.float32)
        self.next_states = np.zeros((size, state_dim), dtype=np.float32)
        self.dones = np.zeros(size, dtype=np.float32)

    def __len__(self):
        return self.maxsize if self.full else self.pos

    def add(self, state, action, reward, next_state, done):
        p = self.pos
        self.states[p] = state
        self.actions[p] = action
        self.rewards[p] = reward
        self.next_states[p] = next_state
        self.dones[p] = float(done)
        self.pos = (p + 1) % self.maxsize
        self.full = self.full or self.pos == 0

    def sample(self, batch_size: int):
        idx = np.random.randint(0, len(self), size=batch_size)
        return (
            self.states[idx],
            self.actions[idx],
            self.rewards[idx],
            self.next_states[idx],
            self.dones[idx],
        )


def mlp(input_dim: int, output_dim: int, output_activation=None) -> nn.Sequential:
    layers = [nn.Linear(input_dim, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, output_dim)]
    if output_activation is not None:
        layers.append(output_activation)
    return nn.Sequential(*layers)


class Critic(nn.Module):
    def __init__(self, state_dim: int, action_dim: int):
        super().__init__()
        self.net = mlp(state_dim + action_dim, 1)

    def forward(self, states, actions):
        return self.net(torch.cat((states, actions), dim=-1)).squeeze(-1)


class TD3Actor(nn.Module):
    def __init__(self, state_dim: int, action_dim: int):
        super().__init__()
        self.net = mlp(state_dim, action_dim, nn.Tanh())

    def forward(self, states):
        return self.net(states)

    @torch.no_grad()
    def act(self, state, noise_std=0.1):
        state = torch.as_tensor(state, dtype=torch.float32, device=DEVICE).unsqueeze(0)
        action = self(state).cpu().numpy()[0]
        if noise_std:
            action += np.random.normal(0.0, noise_std, size=action.shape)
        return np.clip(action, -1.0, 1.0)

    def greedy_action(self, state):
        state = torch.as_tensor(state, dtype=torch.float32, device=DEVICE).unsqueeze(0)
        with torch.no_grad():
            return self(state).cpu().numpy()[0]

    def target_action(self, states, noise_std=0.2, noise_clip=0.5):
        with torch.no_grad():
            actions = self(states)
            noise = (torch.randn_like(actions) * noise_std).clamp(-noise_clip, noise_clip)
            return (actions + noise).clamp(-1.0, 1.0)


class SACActor(nn.Module):
    def __init__(self, state_dim: int, action_dim: int, log_std_min=-20.0, log_std_max=2.0):
        super().__init__()
        self.net = mlp(state_dim, 2 * action_dim)
        self.action_dim = action_dim
        self.log_std_min = log_std_min
        self.log_std_max = log_std_max

    def forward(self, states):
        out = self.net(states)
        mu, log_std = out.chunk(2, dim=-1)
        # Clamping is both a stabilization and a parameterization choice.
        log_std = log_std.clamp(self.log_std_min, self.log_std_max)
        return mu, log_std

    def sample(self, states, deterministic=False):
        mu, log_std = self(states)
        std = log_std.exp()
        distribution = Normal(mu, std)
        raw_actions = mu if deterministic else distribution.rsample()
        actions = raw_actions.tanh()
        if deterministic:
            log_prob = torch.zeros(states.shape[0], device=states.device)
        else:
            log_prob = distribution.log_prob(raw_actions)
            log_prob -= torch.log((1 - actions.pow(2)).clamp_min(1e-6))
            log_prob = log_prob.sum(dim=-1)
        return actions, log_prob

    @torch.no_grad()
    def act(self, state, noise_std=None):
        state = torch.as_tensor(state, dtype=torch.float32, device=DEVICE).unsqueeze(0)
        actions, _ = self.sample(state)
        return actions.cpu().numpy()[0]

    @torch.no_grad()
    def greedy_action(self, state):
        state = torch.as_tensor(state, dtype=torch.float32, device=DEVICE).unsqueeze(0)
        actions, _ = self.sample(state, deterministic=True)
        return actions.cpu().numpy()[0]


def soft_update(source: nn.Module, target: nn.Module, tau: float):
    with torch.no_grad():
        for p, tp in zip(source.parameters(), target.parameters()):
            tp.mul_(1.0 - tau).add_(p, alpha=tau)


class TD3Agent:
    name = "TD3"

    def __init__(self, state_dim, action_dim, lr=3e-4, tau=0.005, policy_delay=2):
        self.actor = TD3Actor(state_dim, action_dim).to(DEVICE)
        self.target_actor = TD3Actor(state_dim, action_dim).to(DEVICE)
        self.target_actor.load_state_dict(self.actor.state_dict())
        self.critic1 = Critic(state_dim, action_dim).to(DEVICE)
        self.critic2 = Critic(state_dim, action_dim).to(DEVICE)
        self.target_critic1 = Critic(state_dim, action_dim).to(DEVICE)
        self.target_critic2 = Critic(state_dim, action_dim).to(DEVICE)
        self.target_critic1.load_state_dict(self.critic1.state_dict())
        self.target_critic2.load_state_dict(self.critic2.state_dict())
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=lr)
        self.critic_opt = torch.optim.Adam(list(self.critic1.parameters()) + list(self.critic2.parameters()), lr=lr)
        self.tau = tau
        self.policy_delay = policy_delay
        self._updates = 0

    def act(self, state):
        return self.actor.act(state, noise_std=0.1)

    def greedy_action(self, state):
        return self.actor.greedy_action(state)

    def update(self, batch, gamma=0.99, grad_norm=10.0):
        states, actions, rewards, next_states, dones = batch
        with torch.no_grad():
            next_actions = self.target_actor.target_action(next_states)
            next_q = torch.min(self.target_critic1(next_states, next_actions), self.target_critic2(next_states, next_actions))
            target = rewards + gamma * (1.0 - dones) * next_q
        q1 = self.critic1(states, actions)
        q2 = self.critic2(states, actions)
        critic_loss = nn.functional.mse_loss(q1, target) + nn.functional.mse_loss(q2, target)
        self.critic_opt.zero_grad()
        critic_loss.backward()
        nn.utils.clip_grad_norm_(list(self.critic1.parameters()) + list(self.critic2.parameters()), grad_norm)
        self.critic_opt.step()

        self._updates += 1
        actor_loss = torch.tensor(0.0, device=DEVICE)
        if self._updates % self.policy_delay == 0:
            actor_actions = self.actor(states)
            actor_loss = -self.critic1(states, actor_actions).mean()
            self.actor_opt.zero_grad()
            actor_loss.backward()
            nn.utils.clip_grad_norm_(self.actor.parameters(), grad_norm)
            self.actor_opt.step()
            soft_update(self.critic1, self.target_critic1, self.tau)
            soft_update(self.critic2, self.target_critic2, self.tau)
            soft_update(self.actor, self.target_actor, self.tau)
        return {"critic_loss": float(critic_loss.item()), "actor_loss": float(actor_loss.item())}

    def save(self, path):
        torch.save({
            "actor": self.actor.state_dict(),
            "target_actor": self.target_actor.state_dict(),
            "critic1": self.critic1.state_dict(),
            "critic2": self.critic2.state_dict(),
            "target_critic1": self.target_critic1.state_dict(),
            "target_critic2": self.target_critic2.state_dict(),
        }, path)

    def load(self, path):
        ckpt = torch.load(path, map_location=DEVICE, weights_only=True)
        self.actor.load_state_dict(ckpt["actor"])
        self.target_actor.load_state_dict(ckpt["target_actor"])
        self.critic1.load_state_dict(ckpt["critic1"])
        self.critic2.load_state_dict(ckpt["critic2"])
        self.target_critic1.load_state_dict(ckpt["target_critic1"])
        self.target_critic2.load_state_dict(ckpt["target_critic2"])


class SACAgent:
    name = "SAC"

    def __init__(self, state_dim, action_dim, lr=3e-4, tau=0.005, alpha=0.1):
        self.actor = SACActor(state_dim, action_dim).to(DEVICE)
        self.critic1 = Critic(state_dim, action_dim).to(DEVICE)
        self.critic2 = Critic(state_dim, action_dim).to(DEVICE)
        self.target_critic1 = Critic(state_dim, action_dim).to(DEVICE)
        self.target_critic2 = Critic(state_dim, action_dim).to(DEVICE)
        self.target_critic1.load_state_dict(self.critic1.state_dict())
        self.target_critic2.load_state_dict(self.critic2.state_dict())
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=lr)
        self.critic_opt = torch.optim.Adam(list(self.critic1.parameters()) + list(self.critic2.parameters()), lr=lr)
        self.tau = tau
        self.alpha = alpha

    def act(self, state):
        return self.actor.act(state)

    def greedy_action(self, state):
        return self.actor.greedy_action(state)

    def update(self, batch, gamma=0.99, grad_norm=10.0):
        states, actions, rewards, next_states, dones = batch
        with torch.no_grad():
            next_actions, next_log_prob = self.actor.sample(next_states)
            next_q = torch.min(self.target_critic1(next_states, next_actions), self.target_critic2(next_states, next_actions))
            target = rewards + gamma * (1.0 - dones) * (next_q - self.alpha * next_log_prob)
        q1 = self.critic1(states, actions)
        q2 = self.critic2(states, actions)
        critic_loss = nn.functional.mse_loss(q1, target) + nn.functional.mse_loss(q2, target)
        self.critic_opt.zero_grad()
        critic_loss.backward()
        nn.utils.clip_grad_norm_(list(self.critic1.parameters()) + list(self.critic2.parameters()), grad_norm)
        self.critic_opt.step()

        new_actions, log_prob = self.actor.sample(states)
        q_new = torch.min(self.critic1(states, new_actions), self.critic2(states, new_actions))
        actor_loss = (self.alpha * log_prob - q_new).mean()
        self.actor_opt.zero_grad()
        actor_loss.backward()
        nn.utils.clip_grad_norm_(self.actor.parameters(), grad_norm)
        self.actor_opt.step()

        soft_update(self.critic1, self.target_critic1, self.tau)
        soft_update(self.critic2, self.target_critic2, self.tau)
        return {"critic_loss": float(critic_loss.item()), "actor_loss": float(actor_loss.item()), "entropy": float(-log_prob.mean().item())}

    def save(self, path):
        torch.save({
            "actor": self.actor.state_dict(),
            "critic1": self.critic1.state_dict(),
            "critic2": self.critic2.state_dict(),
            "target_critic1": self.target_critic1.state_dict(),
            "target_critic2": self.target_critic2.state_dict(),
        }, path)

    def load(self, path):
        ckpt = torch.load(path, map_location=DEVICE, weights_only=True)
        self.actor.load_state_dict(ckpt["actor"])
        self.critic1.load_state_dict(ckpt["critic1"])
        self.critic2.load_state_dict(ckpt["critic2"])
        self.target_critic1.load_state_dict(ckpt["target_critic1"])
        self.target_critic2.load_state_dict(ckpt["target_critic2"])


def evaluate(agent, env, n_episodes=20, max_steps=1000):
    rewards = []
    for _ in range(n_episodes):
        state, _ = env.reset()
        total = 0.0
        for _ in range(max_steps):
            action = agent.greedy_action(state)
            state, reward, terminated, truncated, _ = env.step(action)
            total += float(reward)
            if terminated or truncated:
                break
        rewards.append(total)
    return np.asarray(rewards)


def train(algorithm: str, total_steps: int, seed: int, output_dir: Path):
    torch.set_num_threads(max(1, min(8, os.cpu_count() or 1)))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    env = EpisodeReturnMonitor(gym.make("Ant-v4"))
    env.action_space.seed(seed)
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]
    buffer = ReplayBuffer(100_000, state_dim, action_dim)
    if algorithm.upper() == "TD3":
        agent = TD3Agent(state_dim, action_dim, tau=0.005, policy_delay=2)
    else:
        agent = SACAgent(state_dim, action_dim, tau=0.005, alpha=0.1)

    eval_steps = []
    eval_means = []
    eval_stds = []
    state, _ = env.reset(seed=seed + 1)
    start_time = time.time()
    best_eval = -float("inf")

    for step in range(1, total_steps + 1):
        if len(buffer) < 5000:
            action = env.action_space.sample()
        else:
            action = agent.act(state)
        next_state, reward, terminated, truncated, _ = env.step(action)
        buffer.add(state, action, reward, next_state, terminated)
        state = next_state
        if terminated or truncated:
            state, _ = env.reset()

        if len(buffer) >= 5000:
            batch = [torch.as_tensor(x, dtype=torch.float32, device=DEVICE) for x in buffer.sample(128)]
            agent.update(batch)

        if step % 10_000 == 0:
            # Evaluation is deterministic for both algorithms.
            eval_env = EpisodeReturnMonitor(gym.make("Ant-v4"))
            eval_env.reset(seed=seed + 10_000 + step)
            scores = evaluate(agent, eval_env, n_episodes=10)
            eval_env.close()
            eval_steps.append(step)
            eval_means.append(float(scores.mean()))
            eval_stds.append(float(scores.std()))
            if scores.mean() > best_eval:
                best_eval = float(scores.mean())
                agent.save(output_dir / f"{algorithm.lower()}_best.pt")
            print(f"[{algorithm}] step={step:7d} eval={scores.mean():8.2f} +/- {scores.std():6.2f} best={best_eval:8.2f} episodes={len(env.returns)}", flush=True)

    elapsed = time.time() - start_time
    # Evaluate on a fresh environment: the training monitor must record
    # training episodes only, not the final evaluation episodes.
    with gym.make("Ant-v4") as eval_env:
        eval_env.reset(seed=seed + 20_000)
        final_scores = evaluate(agent, eval_env, n_episodes=20)
    # Include all complete training episodes observed by the monitor.
    episode_rewards = env.returns
    episode_steps = env.lengths

    agent.save(output_dir / f"{algorithm.lower()}_final.pt")
    np.savez(
        output_dir / f"{algorithm.lower()}_history.npz",
        episode_rewards=np.asarray(episode_rewards),
        episode_lengths=np.asarray(episode_steps),
        eval_steps=np.asarray(eval_steps),
        eval_means=np.asarray(eval_means),
        eval_stds=np.asarray(eval_stds),
    )
    with open(output_dir / f"{algorithm.lower()}_metadata.json", "w") as f:
        json.dump({
            "algorithm": algorithm,
            "seed": seed,
            "total_steps": total_steps,
            "elapsed_seconds": elapsed,
            "final_eval_mean": float(final_scores.mean()),
            "final_eval_std": float(final_scores.std()),
            "final_eval_scores": final_scores.tolist(),
            "best_eval_mean": best_eval,
        }, f, indent=2)
    env.close()
    print(f"[{algorithm}] final: {final_scores.mean():.2f} +/- {final_scores.std():.2f}; elapsed {elapsed/60:.1f} min", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("algorithm", choices=("td3", "sac"))
    parser.add_argument("--steps", type=int, default=600_000)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).parent)
    args = parser.parse_args()
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    train(args.algorithm.upper(), args.steps, args.seed, output_dir)


if __name__ == "__main__":
    main()
