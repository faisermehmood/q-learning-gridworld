# Q-Learning on a Grid World

A minimal, from-scratch implementation of **tabular Q-learning** — one of the foundational algorithms in reinforcement learning — solving a simple 4x4 grid-world navigation task.

## Overview

An agent starts at the top-left cell of a 4x4 grid and must learn, purely through trial and error, how to reach the goal cell at the bottom-right (3,3). The notebook implements the full RL loop without any external RL libraries:

- **State space**: 16 states (one per grid cell), encoded as `row * n + col`
- **Action space**: 4 actions — up, down, left, right
- **Reward**: `+10` for reaching the goal, `-1` for every other step (encourages shorter paths)
- **Algorithm**: Q-learning update rule
  ```
  Q[s, a] += alpha * (reward + gamma * max(Q[s']) - Q[s, a])
  ```
- **Exploration**: pure random action selection (no epsilon-greedy / exploitation phase)
- **Training**: 500 episodes, learning rate `alpha = 0.1`, discount factor `gamma = 0.9`

## Requirements

- Python 3.8+
- [Jupyter](https://jupyter.org/)
- [NumPy](https://numpy.org/)

```bash
pip install numpy jupyter
```

## Usage

1. Install the dependencies above.
2. Open [`q-learning-gridworld.ipynb`](./q-learning-gridworld.ipynb) in Jupyter / VS Code.
3. Run all cells to train the agent and print the learned Q-table.

## Sample Output

The trained Q-table shows higher values for actions that move the agent closer to the goal (bottom-right corner), e.g. the goal-adjacent state has a max Q-value of `10`:

```text
[[ 0.629  1.810  0.629  1.810]
 [ 1.810  3.122  0.629  3.122]
 ...
 [ 6.2   10.     6.2    8.   ]
 [ 0.     0.     0.     0.   ]]
```

## Known Limitations

- Actions are chosen completely at random (no epsilon-greedy policy), so the agent relies on enough episodes/visits to converge rather than balancing exploration vs. exploitation.
- The Q-table is printed but never used afterward to actually derive/run the optimal policy (e.g. greedily walking the learned path from start to goal) — a natural next step to add.

## Suggested Git Repo Name

```
q-learning-gridworld
```

(Alternatives: `reinforcement-learning-basics`, `rl-grid-world-q-learning`)

## License

MIT (or your preferred license).
