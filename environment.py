"""
GridWorld environment with 8-directional LiDAR observation.

Observation space : 8-dimensional normalized distance vector
                    (up, down, left, right, and four diagonals)
Action space      : discrete {0: up, 1: down, 2: left, 3: right}
Reward            : +1.0 on reaching goal; -0.05 on wall collision (default)
"""

from __future__ import annotations
import numpy as np

MAPS: dict[str, list[str]] = {
    "7x7_simple": [
        "1111111",
        "1S00001",
        "1001101",
        "1000001",
        "1001111",
        "100000G",
        "1111111",
    ],
    "9x9_maze": [
        "111111111",
        "1S0000001",
        "111000001",
        "100000011",
        "101110001",
        "100000001",
        "100001111",
        "1000000G1",
        "111111111",
    ],
    "11x11_rooms": [
        "11111111111",
        "1S  1     1",
        "1       1 1",
        "1       1 1",
        "1 111     1",
        "1         1",
        "11    111 1",
        "1     1   1",
        "1     11111",
        "1        G1",
        "11111111111",
    ],
    "13x13_fourrooms": [
        "1111111111111",
        "1S    1     1",
        "1     1     1",
        "1     1     1",
        "1           1",
        "1111 11 11111",
        "1    1      1",
        "1    1      1",
        "1           1",
        "1111111 11111",
        "1           1",
        "1          G1",
        "1111111111111",
    ],
}

_LIDAR_DIRS: list[tuple[int, int]] = [
    (-1, 0), (1, 0), (0, -1), (0, 1),
    (-1, -1), (-1, 1), (1, -1), (1, 1),
]

_ACTION_DELTA: dict[int, tuple[int, int]] = {
    0: (-1, 0), 1: (1, 0), 2: (0, -1), 3: (0, 1),
}


class GridWorldEnv:
    """
    Discrete GridWorld with 8-directional LiDAR observation.

    Parameters
    ----------
    map_name : str
        One of the keys in ``MAPS``.
    max_steps : int
        Episode length limit.
    reward_mode : {"wall_penalty", "step_cost"}
        ``wall_penalty`` — wall collision yields -0.05, free moves yield 0.
        ``step_cost``    — every step yields -0.01 (including wall collisions).
    """

    obs_dim:     int = 8
    num_actions: int = 4

    def __init__(
        self,
        map_name: str = "9x9_maze",
        max_steps: int = 500,
        reward_mode: str = "wall_penalty",
    ) -> None:
        if map_name not in MAPS:
            raise ValueError(
                f"Unknown map '{map_name}'. Available: {list(MAPS.keys())}"
            )
        self.grid        = self._parse(MAPS[map_name])
        self.max_steps   = max_steps
        self.reward_mode = reward_mode
        self.grid_h, self.grid_w = self.grid.shape

        self.start_pos: tuple[int, int] | None = None
        self.goal_pos:  tuple[int, int] | None = None
        for r in range(self.grid_h):
            for c in range(self.grid_w):
                if self.grid[r, c] == 2:
                    self.start_pos = (r, c)
                elif self.grid[r, c] == 3:
                    self.goal_pos  = (r, c)

        if self.start_pos is None or self.goal_pos is None:
            raise ValueError("Map must contain exactly one 'S' and one 'G'.")

        self.agent_pos: tuple[int, int] = self.start_pos
        self.steps: int = 0

    def reset(self, seed: int | None = None) -> np.ndarray:
        """Reset the episode and return the initial observation."""
        if seed is not None:
            np.random.seed(seed)
        self.agent_pos = self.start_pos
        self.steps     = 0
        return self._lidar()

    def step(self, action: int) -> tuple[np.ndarray, float, bool, dict]:
        """
        Apply *action* and return ``(obs, reward, done, info)``.

        Actions: 0 = up, 1 = down, 2 = left, 3 = right.
        """
        self.steps += 1
        dr, dc = _ACTION_DELTA[action]
        nr, nc  = self.agent_pos[0] + dr, self.agent_pos[1] + dc

        wall_hit = (
            nr < 0 or nr >= self.grid_h or
            nc < 0 or nc >= self.grid_w or
            self.grid[nr, nc] == 1
        )

        reward, done = 0.0, False

        if self.reward_mode == "step_cost":
            reward = -0.01
            if not wall_hit:
                self.agent_pos = (nr, nc)
                if self.agent_pos == self.goal_pos:
                    reward, done = 1.0, True
        else:
            if wall_hit:
                reward = -0.05
            else:
                self.agent_pos = (nr, nc)
                if self.agent_pos == self.goal_pos:
                    reward, done = 1.0, True

        if self.steps >= self.max_steps:
            done = True

        return self._lidar(), reward, done, {}

    def _lidar(self) -> np.ndarray:
        ay, ax   = self.agent_pos
        max_dist = max(self.grid_h, self.grid_w)
        dists    = np.zeros(8, dtype=np.float32)
        for i, (dy, dx) in enumerate(_LIDAR_DIRS):
            dist, cy, cx = 0, ay, ax
            while True:
                cy += dy; cx += dx; dist += 1
                if (
                    cy < 0 or cy >= self.grid_h or
                    cx < 0 or cx >= self.grid_w or
                    self.grid[cy, cx] == 1
                ):
                    break
            dists[i] = dist / max_dist
        return dists

    @staticmethod
    def _parse(lines: list[str]) -> np.ndarray:
        mapping = {'1': 1, '0': 0, ' ': 0, 'S': 2, 'G': 3}
        return np.array(
            [[mapping.get(ch, 0) for ch in line] for line in lines],
            dtype=np.int32,
        )
