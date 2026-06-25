# Policy Inversion Attack for GridWorld Environments

This repository provides the simulated-annealing policy inversion attack and
GridWorld environment used to evaluate deployment-time privacy defenses in the
paper:

> **Entropy-Driven Action Randomization for Environment Privacy Protection
> in Deep Reinforcement Learning**

## Structure

| File | Description |
|---|---|
| `environment.py` | Discrete GridWorld with 8-directional LiDAR observation |
| `attack.py` | SA-based policy inversion attack and NRR metric |

## Requirements

```
numpy >= 1.21
```

## Quick start

```python
from environment import GridWorldEnv
from attack import policy_inversion_attack, compute_nrr

env = GridWorldEnv("9x9_maze")

# `agent` must expose `inference_action(obs: np.ndarray) -> int`
inferred_grid, nrr = policy_inversion_attack(agent, env, n_queries=20)
print(f"NRR: {nrr:.4f}")
```

## Available maps

| Name | Size | Description |
|---|---|---|
| `7x7_simple` | 7×7 | Simple corridor layout |
| `9x9_maze` | 9×9 | Maze with dead ends |
| `11x11_rooms` | 11×11 | Two-room layout |
| `13x13_fourrooms` | 13×13 | Four-room layout |

## Citation

If you use this code, please cite:

```
@article{your_citation_here}
```
