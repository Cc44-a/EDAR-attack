EDAR: Entropy-Driven Action Randomization
This repository provides the complete implementation of the paper:
> **Entropy-Driven Action Randomization for Environment Privacy Protection
> in Deep Reinforcement Learning**
Structure
File	Description
`environment.py`	Discrete GridWorld with 8-directional LiDAR observation
`attack.py`	SA-based policy inversion attack and NRR metric
`edar_defense.py`	EDAR defense core implementation (Equations 5–8)
Requirements
```
numpy >= 1.21
```
Quick Start
1. Run the defense
```python
from edar_defense import edar_action

# q_values: raw Q-values from your trained network, shape (num_actions,)
action, eps = edar_action(q_values, eps_min=1.0, eps_max=10.0)
```
`edar_action` implements:
Eq.(5) utility function (min-max normalization)
Eq.(6) exponential mechanism sampling: P(a|s) ∝ exp(ε(s)·u(s,a) / 2)
Eq.(7) normalized Shannon entropy with Softmax τ = 0.5
Eq.(8) linear budget mapping: ε(s) = ε_min + (ε_max − ε_min)·H(a|s)
2. Evaluate with the policy inversion attack
```python
from environment import GridWorldEnv
from attack import policy_inversion_attack, compute_nrr

env = GridWorldEnv("9x9_maze")

# agent must expose: inference_action(obs: np.ndarray) -> int
inferred_grid, nrr = policy_inversion_attack(agent, env, n_queries=20)
print(f"NRR: {nrr:.4f}")
```
Available Maps
Name	Size	Description
`7x7_simple`	7×7	Simple corridor layout
`9x9_maze`	9×9	Maze with dead ends
`11x11_rooms`	11×11	Two-room layout
`13x13_fourrooms`	13×13	Four-room layout
Citation
If you use this code, please cite:
```
@article{your_citation_here}
```
