"""
run_experiments.py
==================
Runs the required experiments and produces every analysis artifact:

EXPERIMENT 1 (Exploration):  exponential vs linear epsilon-decay
EXPERIMENT 2 (Learning rate): alpha in {0.05, 0.2, 0.5}
FINAL ANALYSIS:              full Q-table, derived optimal policy,
                             value heat-map + policy arrows, greedy rollout GIF
"""

import os
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrow
import matplotlib.animation as animation

from gridworld import (FactoryGridWorld, N_ROWS, N_COLS, ACTION_NAMES,
                       to_rc, to_index, WALLS, TELEPORTS)
from train import train, sma

OUT = os.path.join(os.path.dirname(__file__), "outputs")
os.makedirs(OUT, exist_ok=True)

GAMMA = 0.95
N_EPISODES = 2000
SEEDS = [0, 1, 2, 3, 4]          # average over seeds for fair comparison

# Colours for the grid cells
CELL_COLOURS = {
    "GOAL": "#2e7d32", "SECONDARY": "#9ccc65", "TRAP": "#c62828",
    "WALL": "#37474f", "PENALTY": "#ef9a9a", "TELEPORT": "#7e57c2",
    "START": "#1e88e5", "EMPTY": "#eceff1",
}


# ----------------------------------------------------------------------
def averaged_runs(alpha, schedule):
    """Train across several seeds and return mean/std of episode rewards."""
    all_rewards = []
    last = None
    for seed in SEEDS:
        env = FactoryGridWorld()
        res = train(env, alpha=alpha, gamma=GAMMA, n_episodes=N_EPISODES,
                    schedule=schedule, seed=seed)
        all_rewards.append(res["rewards"])
        last = res
    return np.array(all_rewards), last


# ----------------------------------------------------------------------
def experiment_exploration():
    print("Experiment 1: exploration strategies ...")
    plt.figure(figsize=(9, 5))
    summary = {}
    for sched, colour in [("exponential", "#1565c0"), ("linear", "#ef6c00")]:
        rewards, _ = averaged_runs(alpha=0.1, schedule=sched)
        mean_r = rewards.mean(axis=0)
        smooth = sma(mean_r, window=50)
        x = np.arange(len(smooth))
        plt.plot(x, smooth, color=colour, label=f"{sched} decay")
        # variability band across seeds (smoothed)
        std_r = sma(rewards.std(axis=0), window=50)
        plt.fill_between(x, smooth - std_r, smooth + std_r,
                         color=colour, alpha=0.15)
        summary[sched] = mean_r[-200:].mean()
    plt.xlabel("Episode (50-episode moving average)")
    plt.ylabel("Total reward per episode")
    plt.title("Experiment 1: Exponential vs Linear $\\epsilon$-decay  ($\\alpha=0.1$)")
    plt.legend(); plt.grid(alpha=0.3); plt.tight_layout()
    plt.savefig(os.path.join(OUT, "exp1_exploration.png"), dpi=130)
    plt.close()

    # epsilon schedules themselves
    from train import epsilon_exponential, epsilon_linear
    eps = np.arange(N_EPISODES)
    plt.figure(figsize=(7, 4))
    plt.plot(eps, [epsilon_exponential(e, N_EPISODES) for e in eps],
             color="#1565c0", label="exponential")
    plt.plot(eps, [epsilon_linear(e, N_EPISODES) for e in eps],
             color="#ef6c00", label="linear")
    plt.xlabel("Episode"); plt.ylabel("$\\epsilon$ (exploration prob.)")
    plt.title("The two $\\epsilon$-decay schedules")
    plt.legend(); plt.grid(alpha=0.3); plt.tight_layout()
    plt.savefig(os.path.join(OUT, "exp1_epsilon_schedules.png"), dpi=130)
    plt.close()
    return summary


# ----------------------------------------------------------------------
def experiment_learning_rate():
    print("Experiment 2: learning rates ...")
    plt.figure(figsize=(9, 5))
    summary = {}
    palette = {0.01: "#6a1b9a", 0.1: "#2e7d32", 0.5: "#c62828"}
    for alpha in [0.01, 0.1, 0.5]:
        rewards, _ = averaged_runs(alpha=alpha, schedule="exponential")
        mean_r = rewards.mean(axis=0)
        smooth = sma(mean_r, window=50)
        plt.plot(np.arange(len(smooth)), smooth,
                 color=palette[alpha], label=f"$\\alpha$ = {alpha}")
        summary[alpha] = mean_r[-200:].mean()
    plt.xlabel("Episode (50-episode moving average)")
    plt.ylabel("Total reward per episode")
    plt.title("Experiment 2: Learning rate $\\alpha$  (exponential $\\epsilon$-decay)")
    plt.legend(); plt.grid(alpha=0.3); plt.tight_layout()
    plt.savefig(os.path.join(OUT, "exp2_learning_rate.png"), dpi=130)
    plt.close()
    return summary


# ----------------------------------------------------------------------
def draw_grid(ax, env):
    """Draw the static factory layout."""
    for r in range(N_ROWS):
        for c in range(N_COLS):
            t = env.cell_type((r, c))
            ax.add_patch(Rectangle((c, N_ROWS - 1 - r), 1, 1,
                                   facecolor=CELL_COLOURS[t],
                                   edgecolor="white", lw=2))
            label = {"GOAL": "GOAL", "SECONDARY": "G2", "TRAP": "TRAP",
                     "WALL": "", "PENALTY": str(int(env.reward_map[(r, c)])),
                     "TELEPORT": "TP", "START": "S", "EMPTY": ""}[t]
            if label:
                ax.text(c + 0.5, N_ROWS - 1 - r + 0.5, label,
                        ha="center", va="center", fontsize=9,
                        color="white" if t in ("WALL", "TRAP", "GOAL",
                                                "TELEPORT", "START") else "black")
    ax.set_xlim(0, N_COLS); ax.set_ylim(0, N_ROWS)
    ax.set_xticks([]); ax.set_yticks([]); ax.set_aspect("equal")


def plot_policy_and_values(env, agent):
    """Value heat-map shaded per cell + greedy policy arrows."""
    V = agent.state_values()
    policy = agent.greedy_policy()
    arrow = {0: (0, 0.3), 1: (0, -0.3), 2: (-0.3, 0), 3: (0.3, 0)}

    fig, ax = plt.subplots(figsize=(6.5, 6.5))
    draw_grid(ax, env)
    for r in range(N_ROWS):
        for c in range(N_COLS):
            cell = (r, c)
            if cell in WALLS or cell in env.terminal:
                continue
            idx = to_index(cell)
            a = policy[idx]
            dx, dy = arrow[a]
            ax.add_patch(FancyArrow(c + 0.5 - dx, N_ROWS - 1 - r + 0.5 - dy,
                                    2 * dx, 2 * dy, width=0.04,
                                    head_width=0.18, length_includes_head=True,
                                    color="black"))
    ax.set_title("Derived optimal policy  $\\pi^*(s)=\\arg\\max_a Q(s,a)$")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "final_policy_arrows.png"), dpi=130)
    plt.close()

    # value heat-map (numbers)
    fig, ax = plt.subplots(figsize=(6.5, 6.5))
    grid_v = np.full((N_ROWS, N_COLS), np.nan)
    for r in range(N_ROWS):
        for c in range(N_COLS):
            if (r, c) not in WALLS:
                grid_v[r, c] = V[to_index((r, c))]
    im = ax.imshow(grid_v, cmap="viridis")
    for r in range(N_ROWS):
        for c in range(N_COLS):
            if (r, c) not in WALLS:
                ax.text(c, r, f"{grid_v[r, c]:.0f}", ha="center", va="center",
                        color="white", fontsize=9)
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title("State values  $V(s)=\\max_a Q(s,a)$")
    fig.colorbar(im, ax=ax, fraction=0.046)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "final_value_heatmap.png"), dpi=130)
    plt.close()


def export_qtable(env, agent):
    """Write the FULL Q-table (all state-action pairs) + derived policy."""
    policy = agent.greedy_policy()
    csv_path = os.path.join(OUT, "final_qtable.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["state_idx", "row", "col", "cell_type",
                    "Q_Up", "Q_Down", "Q_Left", "Q_Right",
                    "best_action", "terminal"])
        for idx in range(env.n_states):
            r, c = to_rc(idx)
            cell = (r, c)
            term = cell in env.terminal
            row = [idx, r, c, env.cell_type(cell)]
            row += [f"{q:.3f}" for q in agent.Q[idx]]
            row += ["-" if (term or cell in WALLS) else ACTION_NAMES[policy[idx]]]
            row += [term]
            w.writerow(row)

    # human-readable policy text
    txt_path = os.path.join(OUT, "final_policy.txt")
    with open(txt_path, "w") as f:
        f.write("Derived optimal policy  pi*(s) = argmax_a Q(s,a)\n")
        f.write("(W=wall, T=terminal)\n\n")
        sym = {0: " ^ ", 1: " v ", 2: " < ", 3: " > "}
        for r in range(N_ROWS):
            line = ""
            for c in range(N_COLS):
                cell = (r, c)
                if cell in WALLS:
                    line += "[W]"
                elif cell in env.terminal:
                    line += "[T]"
                else:
                    line += sym[policy[to_index(cell)]]
            f.write(line + "\n")
    return csv_path, txt_path


def greedy_rollout(env, agent, max_steps=60):
    """Follow the greedy policy from START; return the visited cells."""
    s = env.reset()
    path = [to_rc(s)]
    done, steps = False, 0
    while not done and steps < max_steps:
        a = int(np.argmax(agent.Q[s]))
        s, _, done = env.step(a)
        path.append(to_rc(s))
        steps += 1
    return path


def animate_rollout(env, agent, path):
    """Save a GIF of the robot following the learned greedy policy."""
    fig, ax = plt.subplots(figsize=(6, 6))

    def frame(i):
        ax.clear()
        draw_grid(ax, env)
        r, c = path[i]
        ax.add_patch(plt.Circle((c + 0.5, N_ROWS - 1 - r + 0.5), 0.28,
                                color="#ffd600", ec="black", lw=2, zorder=5))
        ax.set_title(f"Greedy rollout  (step {i}/{len(path)-1})")

    anim = animation.FuncAnimation(fig, frame, frames=len(path),
                                   interval=400, repeat=False)
    gif_path = os.path.join(OUT, "greedy_rollout.gif")
    anim.save(gif_path, writer=animation.PillowWriter(fps=2))
    plt.close()
    return gif_path


# ----------------------------------------------------------------------
def main():
    exp1 = experiment_exploration()
    exp2 = experiment_learning_rate()

    # Final agent: the best configuration we justify in the report
    print("Training final agent (alpha=0.1, exponential decay) ...")
    env = FactoryGridWorld()
    res = train(env, alpha=0.1, gamma=GAMMA, n_episodes=N_EPISODES,
                schedule="exponential", seed=0)
    agent = res["agent"]

    plot_policy_and_values(env, agent)
    csv_path, txt_path = export_qtable(env, agent)
    path = greedy_rollout(env, agent)
    gif_path = animate_rollout(env, agent, path)

    # save the final learning curve too
    plt.figure(figsize=(9, 5))
    plt.plot(sma(res["rewards"], 50), color="#2e7d32")
    plt.xlabel("Episode (50-ep moving average)")
    plt.ylabel("Total reward")
    plt.title("Final agent learning curve")
    plt.grid(alpha=0.3); plt.tight_layout()
    plt.savefig(os.path.join(OUT, "final_learning_curve.png"), dpi=130)
    plt.close()

    # console summary
    reached = "GOAL" if path[-1] == env.goal else f"ended at {path[-1]}"
    print("\n================ SUMMARY ================")
    print("Exp1 mean reward (last 200 ep):")
    for k, v in exp1.items():
        print(f"   {k:12s}: {v:7.2f}")
    print("Exp2 mean reward (last 200 ep):")
    for k, v in exp2.items():
        print(f"   alpha={k:<5}: {v:7.2f}")
    print(f"Greedy rollout: {reached} in {len(path)-1} steps")
    print(f"Path: {path}")
    print("Artifacts written to:", OUT)


if __name__ == "__main__":
    main()
