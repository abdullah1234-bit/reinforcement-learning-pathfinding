"""
gridworld.py
============
The ENVIRONMENT for the Q-learning project.

Theme: "Lost Robot in an Abandoned Factory"
A robot must travel from the loading dock (START) to the exit (GOAL),
through a static, deterministic factory floor full of hazards.

This file defines the Markov Decision Process (MDP) M = (S, A, P, R, gamma)
exactly in the sense of Week 4:
  - S : the set of grid cells (states)
  - A : {Up, Down, Left, Right}
  - P : the transition function (deterministic here -> P(s'|s,a) = 1)
  - R : reward-on-arrival convention R(s')  (Week 4, slide "MDP: Rewards")
  - gamma : discount factor (handled by the agent)

NOTE on the deliverable: the brief says do NOT design dynamic/stochastic
environments, so transitions are DETERMINISTIC and the layout is STATIC.
The "learning" challenge is that the AGENT does not know P or R in advance
(Week 7: Unknown MDP) -- it must discover them by interacting.
"""

import numpy as np

# ----------------------------------------------------------------------
# Grid geometry
# ----------------------------------------------------------------------
N_ROWS = 6
N_COLS = 6
N_STATES = N_ROWS * N_COLS          # 36 states
ACTIONS = [0, 1, 2, 3]              # 0=Up, 1=Down, 2=Left, 3=Right
ACTION_NAMES = ["Up", "Down", "Left", "Right"]
ACTION_DELTAS = {0: (-1, 0), 1: (1, 0), 2: (0, -1), 3: (0, 1)}

# ----------------------------------------------------------------------
# Special states  (>= 10 required by the brief)
# Coordinates are (row, col), row 0 = top.
# ----------------------------------------------------------------------
START      = (0, 0)
GOAL       = (5, 5)                 # main goal   (terminal, big reward)
SECONDARY  = (3, 3)                 # secondary goal (terminal, small reward)
TRAPS      = [(1, 3), (4, 1)]       # danger zones (terminal, big penalty)
WALLS      = [(1, 1), (2, 4), (4, 2)]   # obstacles (impassable)
PENALTIES  = {(0, 2): -10,          # "oil spill" cells (non-terminal cost)
              (1, 5): -15,
              (3, 0): -10}
# Teleporters: stepping ONTO the pad instantly relocates the robot.
TELEPORTS  = {(2, 0): (4, 3),       # T1: a helpful shortcut down towards the goal
              (0, 5): (3, 0)}       # T2: a trap-pad that throws you backwards

# Reward-on-arrival values, R(s')
REWARD_GOAL      = +100.0
REWARD_SECONDARY = +30.0
REWARD_TRAP      = -100.0
REWARD_STEP      = -1.0             # "living reward" (Week 4 reward structure)


def to_index(rc):
    """(row, col) -> integer state id 0..35."""
    return rc[0] * N_COLS + rc[1]


def to_rc(idx):
    """integer state id -> (row, col)."""
    return (idx // N_COLS, idx % N_COLS)


class FactoryGridWorld:
    """A deterministic, static grid-world MDP."""

    def __init__(self):
        self.n_states = N_STATES
        self.n_actions = len(ACTIONS)
        self.start = START
        self.goal = GOAL
        self._build_reward_and_terminal_tables()
        self.reset()

    # ------------------------------------------------------------------
    def _build_reward_and_terminal_tables(self):
        """Pre-compute R(s') and which states are terminal."""
        self.reward_map = {}
        self.terminal = set()
        for r in range(N_ROWS):
            for c in range(N_COLS):
                cell = (r, c)
                if cell == GOAL:
                    self.reward_map[cell] = REWARD_GOAL
                    self.terminal.add(cell)
                elif cell == SECONDARY:
                    self.reward_map[cell] = REWARD_SECONDARY
                    self.terminal.add(cell)
                elif cell in TRAPS:
                    self.reward_map[cell] = REWARD_TRAP
                    self.terminal.add(cell)
                elif cell in PENALTIES:
                    self.reward_map[cell] = PENALTIES[cell]
                else:
                    self.reward_map[cell] = REWARD_STEP

    # ------------------------------------------------------------------
    def reset(self):
        """Start a new episode at the start state. Returns state index."""
        self.agent_rc = START
        self.done = False
        return to_index(self.agent_rc)

    # ------------------------------------------------------------------
    def is_blocked(self, rc):
        """Walls and out-of-grid cells cannot be entered."""
        r, c = rc
        if r < 0 or r >= N_ROWS or c < 0 or c >= N_COLS:
            return True
        if rc in WALLS:
            return True
        return False

    # ------------------------------------------------------------------
    def step(self, action):
        """
        Apply an action. Implements the transition function P and reward R.
        Returns (next_state_index, reward, done).
        """
        if self.done:
            raise RuntimeError("Episode finished -- call reset().")

        r, c = self.agent_rc
        dr, dc = ACTION_DELTAS[action]
        target = (r + dr, c + dc)

        # If target is a wall / off-grid, the robot stays put (bumps).
        if self.is_blocked(target):
            target = (r, c)

        # Teleporters relocate the robot the instant it lands on the pad.
        if target in TELEPORTS:
            landing = target            # reward is computed for the pad cell
            self.agent_rc = TELEPORTS[target]
            reward = REWARD_STEP        # cost of taking the step onto the pad
            # the destination of a teleport is never a terminal in this layout
            self.done = False
            return to_index(self.agent_rc), reward, self.done

        # Normal move: reward is R(s') of the cell we arrive in.
        self.agent_rc = target
        reward = self.reward_map[target]
        self.done = target in self.terminal
        return to_index(self.agent_rc), reward, self.done

    # ------------------------------------------------------------------
    def cell_type(self, rc):
        """Human-readable label, used for plotting/printing."""
        if rc == GOAL:        return "GOAL"
        if rc == SECONDARY:   return "SECONDARY"
        if rc in TRAPS:       return "TRAP"
        if rc in WALLS:       return "WALL"
        if rc in PENALTIES:   return "PENALTY"
        if rc in TELEPORTS:   return "TELEPORT"
        if rc == START:       return "START"
        return "EMPTY"


if __name__ == "__main__":
    env = FactoryGridWorld()
    print("States:", env.n_states, "Actions:", env.n_actions)
    print("Terminal states:", sorted(env.terminal))
    s = env.reset()
    print("Start index:", s, "->", to_rc(s))
    for a in [0, 3, 3, 1]:
        ns, rwd, done = env.step(a)
        print(f"action={ACTION_NAMES[a]:5s} -> state {to_rc(ns)} reward={rwd} done={done}")
        if done:
            break
