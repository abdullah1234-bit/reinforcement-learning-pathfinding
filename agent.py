r"""
agent.py
========
The Q-LEARNING AGENT (Week 7).

Implements exactly the update rule from the Week 7 slide "Q-Learning":

    Q(s,a) <- Q(s,a) + alpha * [ r + gamma * max_a' Q(s', a') - Q(s,a) ]
              \_______/         \______________________________________/
               old value                    TD-error  (delta_t)

Key properties from the slides:
  * model-free   : we never use P(s'|s,a) or R(s'); we only sample (s,a,r,s')
  * off-policy   : the target uses max_a' Q(s',a') regardless of the action
                   actually taken (Week 7: "Q-Learning vs SARSA")
  * bootstrapping: an estimate is updated using another estimate
  * exploration  : epsilon-greedy (Week 6 & 7) -- explore w.p. epsilon,
                   exploit (argmax Q) w.p. (1 - epsilon)

α is the learning rate. It sits between 0 and 1. 
It controls one thing and one thing only
— how much weight you give to the newest experience 
compared to everything you have learned before
α = 0.01 → 1% new, 99% old. Barely updates. Takes forever to learn.
α = 0.1 → 10% new, 90% old. Sensible balance. Works well.
α = 0.5 → 50% new, 50% old. Learns fast. Risky if environment is noisy.
α = 1.0 → 100% new, 0% old. Throws away all history. Remembers only the very last thing that happened.


γ is the discount factor. It answers one question: 
how much does the robot care about rewards in the future compared to rewards 
right now?
"""

import numpy as np


class QLearningAgent:
    def __init__(self, n_states, n_actions, alpha=0.2, gamma=0.95,
                 rng=None):
        self.n_states = n_states
        self.n_actions = n_actions
        self.alpha = alpha            # learning rate (Week 7)
        self.gamma = gamma            # discount factor (Week 4)
        self.rng = rng or np.random.default_rng()
        # Q-table initialised to 0  ->  Q_0(s,a) = 0  for all (s,a)
        self.Q = np.zeros((n_states, n_actions), dtype=float)

    # ------------------------------------------------------------------
    def select_action(self, state, epsilon):
        """epsilon-greedy action selection."""
        if self.rng.random() < epsilon:
            return int(self.rng.integers(self.n_actions))   # explore
        # exploit: greedy w.r.t. current Q (break ties randomly)
        q_row = self.Q[state]
        best = np.flatnonzero(q_row == q_row.max())
        return int(self.rng.choice(best))

    # ------------------------------------------------------------------
    def update(self, s, a, r, s_next, done):
        """One Q-learning update (the temporal-difference backup)."""
        # If s_next is terminal, there is no future utility to bootstrap from.
        best_next = 0.0 if done else self.Q[s_next].max()
        td_target = r + self.gamma * best_next
        td_error = td_target - self.Q[s, a]
        self.Q[s, a] += self.alpha * td_error
        return td_error

    # ------------------------------------------------------------------
    def greedy_policy(self):
        """pi*(s) = argmax_a Q(s,a)  (Week 4/5 policy extraction)."""
        return np.argmax(self.Q, axis=1)

    def state_values(self):
        """V(s) = max_a Q(s,a)  (Week 4: V*(s) = max_a Q*(s,a))."""
        return np.max(self.Q, axis=1)
