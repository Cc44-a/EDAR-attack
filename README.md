EDAR: Entropy-Driven Action Randomization

This repository provides the complete implementation of the paper:


Entropy-Driven Action Randomization for Environment Privacy Protection
in Deep Reinforcement Learning



Structure

FileDescriptionenvironment.pyDiscrete GridWorld with 8-directional LiDAR observationattack.pySA-based policy inversion attack and NRR metricedar_defense.pyEDAR defense core implementation (Equations 5–8)

Requirements

numpy >= 1.21

Quick Start

1. Run the defense

pythonfrom edar_defense import edar_action

# q_values: raw Q-values from your trained network, shape (num_actions,)
action, eps = edar_action(q_values, eps_min=1.0, eps_max=10.0)

edar_action implements:


Eq.(5) utility function (min-max normalization)
Eq.(6) exponential mechanism sampling: P(a|s) ∝ exp(ε(s)·u(s,a) / 2)
Eq.(7) normalized Shannon entropy with Softmax τ = 0.5
Eq.(8) linear budget mapping: ε(s) = ε_min + (ε_max − ε_min)·H(a|s)


2. Evaluate with the policy inversion attack

pythonfrom environment import GridWorldEnv
from attack import policy_inversion_attack, compute_nrr

env = GridWorldEnv("9x9_maze")

# agent must expose: inference_action(obs: np.ndarray) -> int
inferred_grid, nrr = policy_inversion_attack(agent, env, n_queries=20)
print(f"NRR: {nrr:.4f}")

Available Maps

NameSizeDescription7x7_simple7×7Simple corridor layout9x9_maze9×9Maze with dead ends11x11_rooms11×11Two-room layout13x13_fourrooms13×13Four-room layout

Citation

If you use this code, please cite:

@article{your_citation_here}
