"""
train.py
========
Training loop + exploration schedules + smoothing.

Exploration schedules (the "epsilon-decay" strategies the brief asks us to
compare). Both start exploration-heavy and end exploitation-heavy, which is
the Exploration-vs-Exploitation trade-off from Week 6 / Week 7:
  - early training: high epsilon  -> explore, discover states & rewards
  - late training : low  epsilon  -> exploit the learned Q-table
"""

import numpy as np
from agent import QLearningAgent


# ----------------------------------------------------------------------
# Epsilon-decay schedules
# ----------------------------------------------------------------------
def epsilon_exponential(ep, n_episodes, eps_max=1.0, eps_min=0.05, k=5.0):
    """Fast, smooth exponential decay: explores a lot, then commits quickly."""
    frac = ep / n_episodes
    return eps_min + (eps_max - eps_min) * np.exp(-k * frac)


def epsilon_linear(ep, n_episodes, eps_max=1.0, eps_min=0.05):
    """Slow linear decay: keeps exploring for much longer."""
    frac = ep / n_episodes
    return max(eps_min, eps_max - (eps_max - eps_min) * frac)


SCHEDULES = {
    "exponential": epsilon_exponential,
    "linear": epsilon_linear,
}


# ----------------------------------------------------------------------
# Simple Moving Average  (Week 7 "Background: Moving average")
# ----------------------------------------------------------------------
def sma(x, window=50):
    x = np.asarray(x, dtype=float)
    if len(x) < window:
        return x
    kernel = np.ones(window) / window
    return np.convolve(x, kernel, mode="valid")


# ----------------------------------------------------------------------
# One training run
# ----------------------------------------------------------------------
def train(env, alpha=0.2, gamma=0.95, n_episodes=2000, max_steps=100,
          schedule="exponential", seed=0):
    """
    Train a Q-learning agent. Returns a dict with the trained agent and
    per-episode logs (total reward, steps, whether the main goal was reached,
    and the epsilon used).
    """
    rng = np.random.default_rng(seed)
    agent = QLearningAgent(env.n_states, env.n_actions,
                           alpha=alpha, gamma=gamma, rng=rng)
    sched_fn = SCHEDULES[schedule]

    rewards, steps_log, success_log, eps_log = [], [], [], []
    goal_idx = env.goal[0] * 6 + env.goal[1]

    for ep in range(n_episodes):
        epsilon = sched_fn(ep, n_episodes)
        s = env.reset()
        total_r, done, steps = 0.0, False, 0

        while not done and steps < max_steps:
            a = agent.select_action(s, epsilon)
            s_next, r, done = env.step(a)
            agent.update(s, a, r, s_next, done)
            s = s_next
            total_r += r
            steps += 1

        rewards.append(total_r)
        steps_log.append(steps)
        success_log.append(1 if s == goal_idx else 0)
        eps_log.append(epsilon)

    return {
        "agent": agent,
        "rewards": np.array(rewards),
        "steps": np.array(steps_log),
        "success": np.array(success_log),
        "epsilon": np.array(eps_log),
        "config": dict(alpha=alpha, gamma=gamma, schedule=schedule,
                       n_episodes=n_episodes, seed=seed),
    }
