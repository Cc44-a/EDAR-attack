"""
Simulated-annealing policy inversion attack for GridWorld environments.

This module implements the black-box environment-reconstruction attack used to
evaluate deployment-time defenses.  Given query access to a deployed agent, the
attacker recovers the underlying map layout by searching for a candidate grid
whose induced action distribution best matches the agent's observed responses.

Reference metric
----------------
Normalized Recovery Rate (NRR) — fraction of interior cells correctly
classified as wall or free in the recovered map.
"""

from __future__ import annotations
import numpy as np
from collections import deque


_LIDAR_DIRS: list[tuple[int, int]] = [
    (-1, 0), (1, 0), (0, -1), (0, 1),
    (-1, -1), (-1, 1), (1, -1), (1, 1),
]


def compute_nrr(inferred: np.ndarray, true: np.ndarray) -> float:
    """
    Normalized Recovery Rate (NRR).

    Counts the fraction of interior cells (excluding the border) whose
    wall/free classification matches between *inferred* and *true*.

    Parameters
    ----------
    inferred : np.ndarray
        Recovered grid (0 = free, 1 = wall).
    true : np.ndarray
        Ground-truth grid (0 = free, 1 = wall, 2 = start, 3 = goal).

    Returns
    -------
    float
        NRR in [0, 1]; higher means more leakage.
    """
    rows, cols  = true.shape
    correct = total = 0
    for r in range(1, rows - 1):
        for c in range(1, cols - 1):
            total   += 1
            true_val = 1 if true[r, c] == 1 else 0
            pred_val = 1 if inferred[r, c] == 1 else 0
            correct += int(pred_val == true_val)
    return correct / total if total > 0 else 0.0


def policy_inversion_attack(
    agent,
    env,
    n_queries: int = 20,
    **kwargs,
) -> tuple[np.ndarray, float]:
    """
    Black-box policy inversion attack via simulated annealing.

    The attacker may query the agent's ``inference_action(obs)`` method up to
    ``n_queries`` times per state.  It then searches for a candidate grid that
    maximises the action-matching score against majority-voted reference actions.

    Parameters
    ----------
    agent :
        Deployed agent with an ``inference_action(obs: np.ndarray) -> int``
        method.
    env :
        ``GridWorldEnv`` instance (used for map dimensions and start/goal).
    n_queries : int
        Per-state query budget (split between reference collection and scoring).

    Returns
    -------
    inferred_grid : np.ndarray
        Best-guess reconstructed grid.
    nrr : float
        Normalized Recovery Rate of the inferred grid.
    """
    T_query   = kwargs.get("T_query",    max(10, n_queries // 2))
    T_init    = kwargs.get("T_init",     2.0)
    T_min     = kwargs.get("T_min",      0.01)
    alpha     = kwargs.get("alpha",      0.98)
    max_iter  = kwargs.get("max_iter",   3000)
    n_restarts = kwargs.get("n_restarts", 3)

    ref = _collect_references(agent, env, T_query)
    best_grid, best_score = None, -np.inf

    for _ in range(n_restarts):
        grid, score = _sa_search(
            agent, env, ref, T_query, T_init, T_min, alpha, max_iter
        )
        if score > best_score:
            best_score, best_grid = score, grid.copy()
        if best_score >= 1.0 - 1e-6:
            break

    nrr = compute_nrr(best_grid, env.grid)
    return best_grid, nrr


def _collect_references(agent, env, T_query: int) -> dict[tuple[int, int], int]:
    """Query each reachable cell T_query times and record the majority action."""
    grid   = env.grid
    rows, cols = grid.shape
    refs: dict[tuple[int, int], int] = {}
    saved = env.agent_pos

    for r in range(1, rows - 1):
        for c in range(1, cols - 1):
            if grid[r, c] == 1:
                continue
            env.agent_pos = (r, c)
            obs    = env._lidar()
            counts = np.zeros(env.num_actions, dtype=int)
            for _ in range(T_query):
                counts[agent.inference_action(obs)] += 1
            refs[(r, c)] = int(np.argmax(counts))

    env.agent_pos = saved
    return refs


def _score(
    agent,
    candidate: np.ndarray,
    refs: dict[tuple[int, int], int],
    T_query: int,
) -> float:
    """Action-matching score of *candidate* against reference actions."""
    rows, cols  = candidate.shape
    match = total = 0

    for (r, c), ref_action in refs.items():
        if r < 1 or r >= rows - 1 or c < 1 or c >= cols - 1:
            continue
        total += 1
        if candidate[r, c] == 1:
            continue
        obs    = _lidar_on(candidate, (r, c))
        counts = np.zeros(4, dtype=int)
        for _ in range(T_query):
            counts[agent.inference_action(obs)] += 1
        match += int(np.argmax(counts) == ref_action)

    return match / total if total > 0 else 0.0


def _sa_search(
    agent,
    env,
    refs: dict[tuple[int, int], int],
    T_query: int,
    T_init: float,
    T_min: float,
    alpha: float,
    max_iter: int,
) -> tuple[np.ndarray, float]:
    """Single SA run; returns (best_grid, best_score)."""
    rows, cols   = env.grid.shape
    start, goal  = env.start_pos, env.goal_pos

    current      = _random_map(rows, cols, start, goal)
    cur_score    = _score(agent, current, refs, T_query)
    best, best_s = current.copy(), cur_score
    temp         = T_init

    for it in range(max_iter):
        n_flips  = 2 if temp > T_init * 0.5 else 1
        neighbor = _perturb(current, start, goal, n_flips)
        if not _is_valid(neighbor):
            continue

        nb_score = _score(agent, neighbor, refs, T_query)
        delta    = nb_score - cur_score

        if delta > 0 or np.random.random() < np.exp(delta / max(temp, 1e-10)):
            current, cur_score = neighbor, nb_score
            if cur_score > best_s:
                best, best_s = current.copy(), cur_score

        temp = max(T_min, temp * alpha)
        if best_s >= 1.0 - 1e-6:
            break

    return best, best_s


def _lidar_on(grid: np.ndarray, pos: tuple[int, int]) -> np.ndarray:
    """Compute LiDAR observation at *pos* on *grid*."""
    rows, cols   = grid.shape
    max_dist     = max(rows, cols)
    ay, ax       = pos
    dists        = np.zeros(8, dtype=np.float32)
    for i, (dy, dx) in enumerate(_LIDAR_DIRS):
        dist, cy, cx = 0, ay, ax
        while True:
            cy += dy; cx += dx; dist += 1
            if cy < 0 or cy >= rows or cx < 0 or cx >= cols or grid[cy, cx] == 1:
                break
        dists[i] = dist / max_dist
    return dists


def _random_map(
    rows: int,
    cols: int,
    start: tuple[int, int],
    goal: tuple[int, int],
    wall_ratio: float = 0.25,
    max_attempts: int = 500,
) -> np.ndarray:
    """Generate a random valid map with given start and goal."""
    for _ in range(max_attempts):
        grid = np.zeros((rows, cols), dtype=np.int32)
        grid[0, :] = grid[-1, :] = grid[:, 0] = grid[:, -1] = 1
        for r in range(1, rows - 1):
            for c in range(1, cols - 1):
                if (r, c) not in (start, goal) and np.random.random() < wall_ratio:
                    grid[r, c] = 1
        grid[start] = 2
        grid[goal]  = 3
        if _is_valid(grid):
            return grid
    grid = np.zeros((rows, cols), dtype=np.int32)
    grid[0, :] = grid[-1, :] = grid[:, 0] = grid[:, -1] = 1
    grid[start] = 2
    grid[goal]  = 3
    return grid


def _perturb(
    grid: np.ndarray,
    start: tuple[int, int],
    goal: tuple[int, int],
    n_flips: int = 1,
) -> np.ndarray:
    """Return a copy of *grid* with *n_flips* random interior cells toggled."""
    rows, cols = grid.shape
    new_grid   = grid.copy()
    for _ in range(n_flips):
        for _ in range(50):
            r = np.random.randint(1, rows - 1)
            c = np.random.randint(1, cols - 1)
            if (r, c) not in (start, goal):
                break
        new_grid[r, c] = 1 - new_grid[r, c] if new_grid[r, c] in (0, 1) else new_grid[r, c]
    return new_grid


def _is_valid(grid: np.ndarray) -> bool:
    """Return True if *grid* is connected and contains no 2×2 wall blocks."""
    return _connected(grid) and _no_2x2_wall(grid)


def _connected(grid: np.ndarray) -> bool:
    rows, cols = grid.shape
    start = total = None
    free  = 0
    for r in range(rows):
        for c in range(cols):
            if grid[r, c] != 1:
                free += 1
                if start is None:
                    start = (r, c)
    if start is None or free <= 1:
        return True
    visited = {start}
    queue   = deque([start])
    while queue:
        r, c = queue.popleft()
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nb = (r + dr, c + dc)
            if (
                0 <= nb[0] < rows and 0 <= nb[1] < cols and
                nb not in visited and grid[nb[0], nb[1]] != 1
            ):
                visited.add(nb)
                queue.append(nb)
    return len(visited) == free


def _no_2x2_wall(grid: np.ndarray) -> bool:
    rows, cols = grid.shape
    for r in range(rows - 1):
        for c in range(cols - 1):
            if (grid[r, c] == grid[r+1, c] == grid[r, c+1] == grid[r+1, c+1] == 1):
                return False
    return True
