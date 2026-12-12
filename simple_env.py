"""Minimal Bomberman environment for the A2C demo.

It keeps the essential mechanics of Pommerman (Resnick et al., 2018):
a grid, destructible blocks, timed bombs with cross-shaped blasts and an
optional shrinking arena. It is deliberately dependency-free (NumPy only).

Actions: 0=up, 1=down, 2=left, 3=right, 4=bomb, 5=stay.
"""

from __future__ import annotations

import numpy as np

UP, DOWN, LEFT, RIGHT, BOMB, STAY = range(6)
ACTIONS = ("up", "down", "left", "right", "bomb", "stay")
N_ACTIONS = len(ACTIONS)
N_CHANNELS = 6
_DIRS = ((-1, 0), (1, 0), (0, -1), (0, 1))


class BombermanEnv:
    def __init__(
        self,
        size: int = 7,
        enemies: int = 1,
        bomb_fuse: int = 4,
        bomb_range: int = 2,
        soft_prob: float = 0.15,
        shrink_every: int = 0,
        max_steps: int = 200,
        seed: int | None = None,
    ):
        if size < 5:
            raise ValueError("size must be >= 5")
        self.size = size
        self.enemies_count = enemies
        self.bomb_fuse = bomb_fuse
        self.bomb_range = bomb_range
        self.soft_prob = soft_prob
        self.shrink_every = shrink_every
        self.max_steps = max_steps
        self.rng = np.random.default_rng(seed)
        self.obs_size = N_CHANNELS * size * size
        self.reset()

    # ---------- setup ----------
    def reset(self):
        n, rng = self.size, self.rng
        self.walls = np.zeros((n, n), dtype=bool)
        self.walls[0, :] = self.walls[-1, :] = True
        self.walls[:, 0] = self.walls[:, -1] = True
        for r in range(2, n - 1, 2):
            for c in range(2, n - 1, 2):
                self.walls[r, c] = True

        self.soft = (rng.random((n, n)) < self.soft_prob) & ~self.walls

        corners = [(1, 1), (n - 2, n - 2), (n - 2, 1), (1, n - 2)]
        spawns = corners[: self.enemies_count + 1]
        for (r, c) in spawns:
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    rr, cc = r + dr, c + dc
                    if 0 <= rr < n and 0 <= cc < n:
                        self.soft[rr, cc] = False

        self.player = spawns[0]
        self.enemies = list(spawns[1:])
        self.total_enemies = len(self.enemies)
        self.bombs = []          # [row, col, remaining_ticks]
        self.flames = {}         # (row, col) -> remaining_ticks
        self.kills = 0
        self.deaths = 0
        self.steps = 0
        self.shrink_level = 1
        self.done = False
        self.prev_dist = self._nearest_enemy_dist()
        return self.observe()

    # ---------- observation ----------
    def observe(self):
        n = self.size
        obs = np.zeros((N_CHANNELS, n, n), dtype=np.float32)
        obs[0] = self.walls
        obs[1] = self.soft
        for r, c, timer in self.bombs:
            obs[2, r, c] = timer / self.bomb_fuse
        for (r, c) in self.flames:
            obs[3, r, c] = 1.0
        for (r, c) in self.enemies:
            obs[4, r, c] = 1.0
        obs[5, self.player] = 1.0
        return obs.ravel().copy()

    # ---------- helpers ----------
    def _nearest_enemy_dist(self):
        if not self.enemies:
            return 0
        pr, pc = self.player
        return min(abs(pr - r) + abs(pc - c) for r, c in self.enemies)

    def _step_pos(self, pos, action):
        r, c = pos
        if action == UP:
            r -= 1
        elif action == DOWN:
            r += 1
        elif action == LEFT:
            c -= 1
        elif action == RIGHT:
            c += 1
        # BOMB and STAY keep the position.
        if not (0 <= r < self.size and 0 <= c < self.size):
            return pos
        if self.walls[r, c] or self.soft[r, c]:
            return pos
        return (r, c)

    def _blast_cells(self, r, c):
        """Cells a bomb at (r, c) would hit (cross shape, stopped by walls)."""
        cells = [(r, c)]
        for dr, dc in _DIRS:
            for d in range(1, self.bomb_range + 1):
                rr, cc = r + dr * d, c + dc * d
                if not (0 <= rr < self.size and 0 <= cc < self.size):
                    break
                if self.walls[rr, cc]:
                    break
                cells.append((rr, cc))
                if self.soft[rr, cc]:
                    break
        return cells

    def _explode(self, r, c):
        """Create a cross-shaped blast; returns the soft-block reward."""
        cells = self._blast_cells(r, c)
        reward = 0.0
        for cell in cells:
            if self.soft[cell]:
                self.soft[cell] = False
                reward += 0.05
            self.flames[cell] = 2
        return reward

    def _shrink(self):
        """Pommerman-like arena shrink; returns the death penalty if any."""
        n, k = self.size, self.shrink_level + 1
        for r in range(n):
            for c in range(n):
                if min(r, c, n - 1 - r, n - 1 - c) < k:
                    self.walls[r, c] = True
                    self.soft[r, c] = False
                    self.flames.pop((r, c), None)
        self.shrink_level = k
        self.bombs = [b for b in self.bombs if not self.walls[b[0], b[1]]]

        penalty = 0.0
        self.enemies = [e for e in self.enemies if not self.walls[e]]
        if self.walls[self.player]:
            penalty -= 1.0
            self.deaths = 1
            self.done = True
        return penalty

    # ---------- dynamics ----------
    def step(self, action):
        if self.done:
            return self.observe(), 0.0, True, {}

        reward = -0.01          # small cost per tick: be efficient
        info = {}
        placed = False

        if action == BOMB:
            if not self.bombs:  # only one active bomb at a time
                self.bombs.append([self.player[0], self.player[1], self.bomb_fuse])
                placed = True
                # Aim reward: bombing when an enemy is already in the blast line.
                if any(e in self._blast_cells(*self.player) for e in self.enemies):
                    reward += 0.5
        else:
            self.player = self._step_pos(self.player, action)

        # Survival shaping: standing in your own blast line is dangerous.
        # The penalty grows as the fuse burns down, pushing the agent to leave.
        for b in self.bombs:
            if self.player in self._blast_cells(b[0], b[1]):
                reward -= 0.25 * (1.0 - b[2] / self.bomb_fuse)

        # Simple enemies: slow random walk, do not plant bombs.
        walkers = []
        for e in self.enemies:
            a = int(self.rng.integers(0, 4))
            if self.rng.random() < 0.5:
                a = STAY
            walkers.append(self._step_pos(e, a))
        self.enemies = walkers

        # Tick bombs and explode the ones whose fuse ran out.
        for b in self.bombs:
            b[2] -= 1
        exploding = [b for b in self.bombs if b[2] <= 0]
        self.bombs = [b for b in self.bombs if b[2] > 0]
        for b in exploding:
            reward += self._explode(b[0], b[1])

        # Reward shaping: bombing near an enemy, and closing the distance.
        if placed and self.enemies:
            reward += 0.3 * float(np.exp(-self._nearest_enemy_dist() / 2.0))
        new_dist = self._nearest_enemy_dist()
        reward += 0.02 * (self.prev_dist - new_dist)
        self.prev_dist = new_dist

        # Resolve flames: survival vs. attack.
        if self.player in self.flames:
            reward -= 1.0
            self.deaths = 1
            self.done = True
            info["death"] = True
        survivors = []
        for e in self.enemies:
            if e in self.flames:
                reward += 1.0
                self.kills += 1
                info["kill"] = True
            else:
                survivors.append(e)
        self.enemies = survivors

        # Flames last one more tick, then disappear.
        for pos in list(self.flames):
            self.flames[pos] -= 1
            if self.flames[pos] <= 0:
                del self.flames[pos]

        if self.shrink_every and self.steps > 0 and self.steps % self.shrink_every == 0:
            reward += self._shrink()

        self.steps += 1
        if not self.deaths and self.total_enemies > 0 and self.kills >= self.total_enemies:
            reward += 1.0
            self.done = True
            info["win"] = True
        if self.steps >= self.max_steps:
            self.done = True

        return self.observe(), float(reward), self.done, info

    # ---------- display ----------
    def render(self):
        n = self.size
        grid = [[" " for _ in range(n)] for _ in range(n)]
        for r in range(n):
            for c in range(n):
                if self.walls[r, c]:
                    grid[r][c] = "#"
                elif self.soft[r, c]:
                    grid[r][c] = "x"
        for b in self.bombs:
            grid[b[0]][b[1]] = "B"
        for pos in self.flames:
            grid[pos[0]][pos[1]] = "*"
        for e in self.enemies:
            grid[e[0]][e[1]] = "E"
        grid[self.player[0]][self.player[1]] = "P"

        print("+" + "-" * (2 * n - 1) + "+")
        for row in grid:
            print("|" + " ".join(row) + "|")
        print("+" + "-" * (2 * n - 1) + "+")
        print(f"step={self.steps} kills={self.kills}/{self.total_enemies} "
              f"shrink={self.shrink_level} legend: # wall  x block  B bomb  * flame  P you  E enemy")
