# Project A — Q-Learning: Step-by-Step Build Guide

**Course:** Principles of Autonomy and Decision Making (AI_PrincAutonomy_2808)
**Covers:** Week 2 (Agents & Environments) → Week 7 (Reinforcement Learning & Q-Learning)

This guide explains **how the project was built, one step at a time**, and after every
step it points back to the **exact slide** the idea comes from. If you follow the steps
in order you will reproduce the whole project yourself.

The theme is a **"Lost Robot in an Abandoned Factory"**: a robot must travel from the
loading dock to the exit through a static, deterministic factory floor full of hazards.

---

## 0. How the project maps onto the course

| Course idea | Slide | Where it lives in the code |
|---|---|---|
| Agent / Environment / State / Action / Reward | Week 2, *Problem Formulation* | `gridworld.py` |
| Reward design (`R(s')`, living reward) | Week 4, *MDP: Rewards* | `gridworld.py` reward table |
| MDP `M = (S, A, P, R, γ)` | Week 4, *Markov Decision Processes* | `gridworld.py` + `agent.py` (γ) |
| Value `V(s)`, Q-value `Q(s,a)`, policy `π*(s)` | Week 4, *Values and Q-values* | `agent.py` |
| Bellman optimality + Value Iteration (ground truth) | Week 5, *Value-Iteration* | `value_iteration.py` |
| Exploration vs Exploitation, ε-greedy | Week 6/7 | `agent.py`, `train.py` |
| Moving averages (smoothing curves) | Week 7, *Background: Moving average* | `train.py` (`sma`) |
| Q-learning update, TD-error, bootstrapping | Week 7, *Q-Learning* | `agent.py` (`update`) |
| Off-policy (`max_a'`) | Week 7, *Q-Learning vs SARSA* | `agent.py` (`update`) |
| Q-table → policy | Week 7, *Q-table* | `agent.py` (`greedy_policy`) |

---

## Step 1 — Formulate the problem as an agent–environment system

**Slide reference:** Week 2 — *Problem Formulation* (the agent–environment interaction
cycle: state `s_t` → action `a_t` → reward `R_t` → next state `s_{t+1}`).

We choose a `6 × 6` grid (36 states). The five MDP ingredients are:

- **Agent** — the robot (it has no built-in knowledge of the map).
- **Environment** — the factory floor (everything except the robot, exactly the Week 2
  definition: *"the environment encompasses everything apart from the agent"*).
- **State `s`** — which cell the robot is in. The state is *complete, unique and relevant*
  (the three properties from Week 2's *State and Action* slide).
- **Action `a`** — `{Up, Down, Left, Right}`. *Feasible* and *relevant*, again per Week 2.
- **Reward `R`** — defined in Step 3.

> **Design constraint from the brief:** *do not build dynamic or stochastic environments.*
> So our transition function is **deterministic**: `P(s'|s,a) = 1`. This is the
> *deterministic* environment of Week 2 (*Deterministic vs. Stochastic*) and the
> `is_slippery=False` case from Week 4.

**Environment type (Week 2 classification):** discrete, static, deterministic,
sequential, fully observable. Sequential matters most here — *"current action affects
future decisions"* — which is exactly why we need planning/learning rather than a reflex
agent.

---

## Step 2 — Place the special states (≥ 10 required)

**Slide reference:** Week 2 — *Agent-Environment Interaction* workshop (robot vacuum,
traffic control, etc. — designing states, actions and rewards for a real scenario).

The brief asks for **at least 10 special states**. We placed **13**:

| # | Type | Cells | Behaviour |
|---|---|---|---|
| 1 | Main goal | `(5,5)` | terminal, reward **+100** |
| 2 | Secondary goal | `(3,3)` | terminal, reward **+30** (a *distractor*) |
| 3–4 | Traps (danger zones) | `(1,3)`, `(4,1)` | terminal, reward **−100** |
| 5–7 | Walls (obstacles) | `(1,1)`, `(2,4)`, `(4,2)` | impassable; bumping wastes a step |
| 8–10 | Penalty cells (oil spills) | `(0,2)=−10`, `(1,5)=−15`, `(3,0)=−10` | non-terminal cost |
| 11 | Teleporter T1 | `(2,0) → (4,3)` | helpful shortcut toward the goal |
| 12 | Teleporter T2 | `(0,5) → (3,0)` | trap-pad: throws the robot backwards |

The **secondary goal** is deliberately a *trap for a lazy learner*: it is closer than the
main goal, so an agent that does not explore enough may settle for `+30` instead of
finding the `+100` exit. This directly sets up the exploration experiment in Step 7.

---

## Step 3 — Design the reward function

**Slide reference:** Week 4 — *MDP: Rewards*. We adopt the **course convention
`R(s')`** ("we reward for transitioning into `s'`", the same convention Gymnasium uses).

```
R(goal)        = +100      (terminal)
R(secondary)   = +30       (terminal)
R(trap)        = −100      (terminal)
R(penalty)     = −10 / −15 (non-terminal)
R(normal cell) = −1        ("living reward", Week 4 reward structure 2)
```

The **living reward −1** is the Week 4 idea of a small per-step cost. It pushes the agent
toward the *shortest* good path instead of wandering. Because **every positive reward is
on a terminal cell**, there is no positive loop the agent could exploit forever — so the
values stay bounded and the optimal policy is well-defined.

---

## Step 4 — Implement the transition function `P`

**Slide reference:** Week 2 — *State and Action* (*"an action may or may not change the
state"* — e.g. bumping a wall) and Week 4 — *MDP: Transition Function*.

In `gridworld.step(action)`:

1. Compute the target cell from the action.
2. If the target is a **wall or off-grid**, the robot **stays put** (the "action that does
   not change the state" case).
3. If the target is a **teleporter pad**, the robot is **relocated** to the pad's
   destination.
4. Otherwise the robot moves, and receives `R(s')` of the cell it lands on.
5. Return `(next_state, reward, done)`.

This is the deterministic special case of the Week 4 transition function
`T(s, a, s') = P(s'|s, a)`, with `P = 1` for the single resulting state.

---

## Step 5 — Build the ground-truth solver (Value Iteration)

**Slide reference:** Week 5 — *Value-Iteration: Introduction* and the Bellman optimality
equation
`V*(s) = max_a Σ_s' P(s'|s,a) [ R(s') + γ V*(s') ]`.

Because **we designed the environment, we know the model** (`P` and `R`). So we can solve
the MDP *exactly* with Dynamic Programming and use it as the **"correct answer"** to check
whether Q-learning converges to the true optimum.

> This is *not* something the agent is allowed to use — the agent is **model-free**
> (Week 7). Value Iteration is only our grading key.

Running `value_iteration.py` reports:

```
γ=0.95:  V*(start) = 77.74,  optimal path = (0,0)→(1,0)→[T1]→(4,3)→(5,3)→(5,4)→(5,5)
```

So the **true optimal policy uses the teleporter shortcut and reaches the main goal in 5
steps**. This tells us what a correctly trained Q-learning agent *should* discover.

*(Building this step early also caught a bug: an earlier layout had the goal walled off
and therefore unreachable — Value Iteration returned a path to the secondary goal, which
exposed the problem immediately. Lesson: a known-model solver is a cheap, powerful sanity
check.)*

---

## Step 6 — Implement the Q-learning agent

**Slide reference:** Week 7 — *Q-Learning*. The update rule, copied verbatim into
`agent.update()`:

```
Q(s,a) ← Q(s,a) + α · [ r + γ · max_a' Q(s',a') − Q(s,a) ]
                       └────────────── TD-error δ_t ──────────────┘
```

Each term maps onto a slide label:

- `α` — **learning rate** (how strongly a new sample changes the estimate).
- `r` — **immediate reward** for transitioning into `s_{t+1}` (`R(s')`).
- `γ · max_a' Q(s',a')` — **maximum expected future utility** (discounted).
- `δ_t` — the **temporal-difference (TD) error**.
- Updating an estimate from another estimate = **bootstrapping** (Week 7 note).

We also implement, all from Week 4/7:

- `Q` initialised to **0** for all `(s,a)` — `Q_0(s,a)=0`.
- `select_action` — **ε-greedy**: explore (random action) with probability `ε`, otherwise
  exploit `argmax_a Q(s,a)` (Week 7, *Exploration vs. Exploitation*).
- `greedy_policy` — `π*(s) = argmax_a Q(s,a)` (Week 4 *Policy to Optimal Policy*).
- `state_values` — `V(s) = max_a Q(s,a)` (Week 4 same slide).

Q-learning is **model-free** (it never reads `P` or `R`; it only samples
`(s, a, r, s')`) and **off-policy** (the target uses `max_a'`, regardless of the action
actually taken — Week 7 *Q-Learning vs SARSA*).

---

## Step 7 — The training loop and the ε-decay schedules

**Slide reference:** Week 6/7 — *Exploration vs. Exploitation*; Week 7 — *Background:
Moving average*.

`train.py` runs episodes. In every episode the robot starts at the dock, then repeatedly
`select_action → step → update` until it reaches a terminal state or hits the step limit.

The exploration probability `ε` **decays over training** — explore early, exploit late.
We implement the **two strategies the brief asks us to compare**:

- **Exponential decay:** `ε = ε_min + (ε_max − ε_min)·e^(−k·ep/N)` — drops fast, the agent
  *commits early*.
- **Linear decay:** `ε` falls in a straight line from `ε_max` to `ε_min` — keeps exploring
  much longer.

Both go from `ε_max = 1.0` to `ε_min = 0.05`.

To smooth the noisy reward curves we use the **Simple Moving Average (SMA)** from Week 7's
moving-average slide (window = 50 episodes).

---

## Step 8 — Experiment 1: exploration strategy (exponential vs linear ε-decay)

**Justification (theory):** Week 6/7 say a good agent must *balance* exploration and
exploitation. We hold `α = 0.1`, `γ = 0.95` fixed and vary only the ε schedule, averaging
over 5 random seeds.

**Finding** (`outputs/exp1_exploration.png`):

- **Exponential decay converges much faster.** It commits to exploiting the discovered
  teleporter route within a few hundred episodes.
- **Linear decay keeps taking random actions for longer**, so its reward during training is
  lower and its variance band (across seeds) is wider — it is still "wasting" steps on
  exploration when it no longer needs to.
- **Both converge to the same ~95 reward** eventually, because the environment is small
  enough that even slow exploration eventually finds the optimum.

**Take-away:** more exploration is not automatically better. Once the good route is found,
continued random exploration only costs reward. Exponential decay matches this environment
better.

---

## Step 9 — Experiment 2: learning rate `α` (0.01 vs 0.1 vs 0.5)

**Justification (theory):** Week 7 — `α` "controls how strongly the new observation
changes the estimate", and is the EMA weight in `Q ← (1−α)Q + α·target`. We hold the
exploration schedule fixed (exponential) and vary `α`, again averaging over 5 seeds.

**Finding** (`outputs/exp2_learning_rate.png`):

| `α` | mean reward (last 200 ep) | behaviour |
|---|---|---|
| 0.01 | ~29 | **too slow** — TD updates are tiny, so the `+100` reward barely propagates back along the path within 2000 episodes |
| 0.1 | ~95 | converges quickly and smoothly |
| 0.5 | ~95 | converges just as fast |

**Take-away:** a tiny `α` learns too slowly; a moderate-to-large `α` is fine **here because
the environment is deterministic** (no noise to over-react to). The slides note that in a
*stochastic* environment a large `α` would be unstable — which is exactly why the brief
asked us to keep the environment deterministic.

---

## Step 10 — Final analysis: Q-table, policy, values, rollout

**Slide reference:** Week 4 (*Values and Q-values*, *Policy to Optimal Policy*),
Week 5 (validation against `V*`), Week 7 (*Q-table*).

We train one final agent (`α = 0.1`, exponential decay, seed 0) and produce:

1. **Full Q-table** — `outputs/final_qtable.csv`: every state, its four Q-values, and the
   best action. This is the Week 7 *Q-table* slide made concrete.
2. **Derived optimal policy** — `outputs/final_policy.txt` and
   `outputs/final_policy_arrows.png`: `π*(s) = argmax_a Q(s,a)` for every non-terminal,
   non-wall cell.
3. **State-value heat-map** — `outputs/final_value_heatmap.png`: `V(s) = max_a Q(s,a)`.
   Notice the **top-left cells have high value even though they are far from the goal** —
   because they lead to the teleporter shortcut. The value function has "learned" the
   shortcut, a nice illustration of value propagation (Week 5 optimal substructure).
4. **Greedy rollout GIF** — `outputs/greedy_rollout.gif`: the trained robot following its
   greedy policy from start to goal in 5 steps, including the teleporter jump.

**Validation:** the learned greedy path is
`(0,0)→(1,0)→[T1]→(4,3)→(5,3)→(5,4)→(5,5)`, **identical to the Value-Iteration optimum**
from Step 5. So Q-learning, using *only sampled experience and no model*, recovered the
exact optimal policy.

> **How to read the Q-table → policy (Week 7):** for the row of a state, the action with
> the **largest Q-value is the optimal action** in that state. Terminal cells (goal, traps,
> secondary) and walls have no action (the agent never chooses an action *from* them), so
> their Q-values stay 0 and they are marked `-`.

---

## How to run

```bash
pip install -r requirements.txt
python value_iteration.py     # prints the ground-truth optimal policy (Week 5)
python run_experiments.py     # runs both experiments + final analysis, writes outputs/
```

All figures, the Q-table CSV, the policy text and the rollout GIF appear in `outputs/`.

## File map

```
gridworld.py        # the MDP: states, actions, deterministic P, reward R  (Weeks 2,4)
agent.py            # Q-learning agent: update rule, ε-greedy, policy/value  (Weeks 4,7)
train.py            # training loop, ε-decay schedules, SMA smoothing        (Weeks 6,7)
value_iteration.py  # ground-truth DP solver for validation                 (Week 5)
run_experiments.py  # the two experiments + all analysis artifacts          (Week 7)
outputs/            # generated figures, Q-table, policy, GIF
```

---

## What to say in the presentation (theory checklist from the brief)

- **Q-value `Q(s,a)`** — expected return from taking `a` in `s`; stored in the Q-table.
- **Value `V(s) = max_a Q(s,a)`** — shown in the heat-map.
- **Policy `π*(s) = argmax_a Q(s,a)`** — the arrows plot.
- **Exploration vs exploitation** — Experiment 1; ε controls the balance.
- **Learning rate / TD-error / bootstrapping** — Experiment 2 and the update rule.
- **Model-free & off-policy** — the agent uses only `(s,a,r,s')`, and the target uses
  `max_a'`.
- **Discount factor γ** — why a distant `+100` is still preferred here (γ = 0.95 keeps it
  worth more than the near `+30`), validated by Value Iteration.

---

## Bridge to Project B (Deep Q-Learning)

Week 7's *Limitations of Q-learning* slide is the motivation for Project B: a Q-table needs
one row per state, which is impossible for large or continuous state spaces, and it cannot
generalise between similar states. Project B replaces the table with a neural network
(approximate Q-learning / DQN, Week 9). The environment-design, reward-shaping, ε-greedy,
TD-error and training-curve skills from this project carry over directly.
