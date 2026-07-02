"""
EDAR Defense — Core Implementation
Entropy-Driven Action Randomization (EDAR)

Reference equations:
  Eq.(5)  Utility function: min-max normalization of Q-values
  Eq.(6)  Exponential mechanism: P(a|s) ∝ exp(ε(s)·u(s,a) / 2)
  Eq.(7)  Normalized Shannon entropy of Softmax Q-values, τ=0.5
  Eq.(8)  Linear budget mapping: ε(s) = ε_min + (ε_max - ε_min)·H(a|s)
"""

import numpy as np


def edar_action(q_values, eps_min=1.0, eps_max=10.0):
    """
    EDAR inference: sample an action under the exponential mechanism
    with a state-adaptive privacy budget.

    Parameters
    ----------
    q_values : array-like, shape (num_actions,)
        Raw Q-values from the trained network.
    eps_min  : float
        Lower bound of the dynamic privacy budget (default 1).
    eps_max  : float
        Upper bound of the dynamic privacy budget (default 10).

    Returns
    -------
    action : int
        Sampled action index.
    eps    : float
        Privacy budget ε(s) used at this state.
    """
    q = np.asarray(q_values, dtype=np.float64)
    q_min, q_max = q.min(), q.max()

    # ----------------------------------------------------------
    # Step 1: State-adaptive budget ε(s)          [Eq. 7, 8]
    #
    # Compute normalized Shannon entropy H(a|s) from
    # Softmax-transformed Q-values with temperature τ = 0.5.
    # H(a|s) ≈ 0: near-deterministic (high leakage risk) → small ε
    # H(a|s) ≈ 1: near-uniform (low leakage risk)        → large ε
    # ----------------------------------------------------------
    if q_max - q_min < 1e-10:
        # Degenerate Q-values → treat as uniform → use ε_max
        eps = eps_max
    else:
        tau = 0.5                                         # Eq.(7)
        logits = (q - q.mean()) / (tau * (q_max - q_min))
        logits -= logits.max()                            # numerical stability
        probs_softmax = np.exp(logits)
        probs_softmax /= probs_softmax.sum()

        # Normalized entropy H(a|s) ∈ [0, 1]             [Eq. 7]
        H = -np.sum(probs_softmax * np.log(probs_softmax + 1e-10))
        H_norm = H / np.log(len(q))                      # divide by ln|A|

        # Linear mapping to [ε_min, ε_max]               [Eq. 8]
        eps = eps_min + (eps_max - eps_min) * H_norm

    # ----------------------------------------------------------
    # Step 2: Utility function u(s, a)            [Eq. 5]
    #
    # Min-max normalization: u(s,a) ∈ [0, 1]
    # Global sensitivity Δu = 1.
    # ----------------------------------------------------------
    if q_max - q_min < 1e-10:
        u = np.ones(len(q)) / len(q)
    else:
        u = (q - q_min) / (q_max - q_min)

    # ----------------------------------------------------------
    # Step 3: Exponential mechanism sampling      [Eq. 6]
    #
    # P(a|s) ∝ exp(ε(s)·u(s,a) / 2)
    # The division by 2 follows from the standard exponential
    # mechanism with sensitivity Δu = 1:
    #   P(r) ∝ exp(ε·u(D,r) / (2·Δu))
    # ----------------------------------------------------------
    logits = (eps * u) / 2.0                              # Eq.(6)
    logits -= logits.max()                                # numerical stability
    probs = np.exp(logits)
    probs /= probs.sum()

    action = int(np.random.choice(len(q), p=probs))
    return action, eps
