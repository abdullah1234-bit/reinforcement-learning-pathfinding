"""
value_iteration.py
==================
GROUND-TRUTH solver using Dynamic Programming / Value Iteration (Week 5).

Because WE designed the environment, we actually know the model
(P and R). So we can compute the true optimal values V*(s) and policy
pi*(s) with the Bellman optimality backup:

    V_k(s) = max_a  sum_s' P(s'|s,a) [ R(s') + gamma V_{k-1}(s') ]

This is *not* part of what the agent is allowed to use (the agent is
model-free, Week 7). We use it only to CHECK whether Q-learning converged
to the genuine optimum, and to decide what the "correct" answer is.
"""

import numpy as np
from gridworld import (FactoryGridWorld, N_ROWS, N_COLS, ACTIONS,
                       ACTION_DELTAS, to_index, to_rc, WALLS, TELEPORTS)

GAMMA = 0.95


def deterministic_next(env, rc, action):
    """Return the next cell for a deterministic transition (same logic as env)."""
    r, c = rc
    dr, dc = ACTION_DELTAS[action]
    target = (r + dr, c + dc)
    if env.is_blocked(target):
        target = (r, c)
    if target in TELEPORTS:
        return TELEPORTS[target], env.reward_map[(r, c)] if False else -1.0
    return target, env.reward_map[target]


def value_iteration(gamma=GAMMA, theta=1e-6):
    env = FactoryGridWorld()
    V = np.zeros(env.n_states)
    while True:
        delta = 0.0
        for idx in range(env.n_states):
            rc = to_rc(idx)
            if rc in WALLS or rc in env.terminal:
                continue
            q_vals = []
            for a in ACTIONS:
                nxt, r = deterministic_next(env, rc, a)
                q_vals.append(r + gamma * V[to_index(nxt)])
            best = max(q_vals)
            delta = max(delta, abs(best - V[idx]))
            V[idx] = best
        if delta < theta:
            break

    policy = np.zeros(env.n_states, dtype=int)
    for idx in range(env.n_states):
        rc = to_rc(idx)
        if rc in WALLS or rc in env.terminal:
            continue
        q_vals = []
        for a in ACTIONS:
            nxt, r = deterministic_next(env, rc, a)
            q_vals.append(r + gamma * V[to_index(nxt)])
        policy[idx] = int(np.argmax(q_vals))
    return env, V, policy


def rollout(env, policy, max_steps=60):
    s = env.reset()
    path = [to_rc(s)]
    done, steps = False, 0
    while not done and steps < max_steps:
        s, _, done = env.step(int(policy[s]))
        path.append(to_rc(s))
        steps += 1
    return path


if __name__ == "__main__":
    env, V, policy = value_iteration()
    start = to_index(env.start)
    print(f"V*(start) = {V[start]:.3f}")
    path = rollout(env, policy)
    print("Optimal greedy path:", path)
    print("Reaches:", "GOAL" if path[-1] == env.goal else path[-1])
