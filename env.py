"""Thin wrapper around the *real* Pommerman environment.

The underlying game is the official `pommerman` framework (Playground,
Resnick et al., 2018). This wrapper only:

  * exposes a single-agent (agent 0) Gym-like interface for the A2C agent;
  * turns the observation dict into a normalized flat vector;
  * adds reward shaping so the agent learns the presentation's trade-off
    between "instinto de supervivencia" and "momento de atacar".

Environment: `PommeFFACompetitionFast-v0` (11x11, 4 jugadores, mapa que se
encoge por flames/bombas, condiciones de victoria).
"""

from __future__ import annotations

import random

import numpy as np
import pommerman
from pommerman import agents, constants

ACTIONS = ("stop", "up", "down", "left", "right", "bomb")
N_ACTIONS = len(ACTIONS)
ENV_ID = "PommeFFACompetitionFast-v0"
ME = 0

# Board item values (pommerman.constants.Item)
_RIGID = constants.Item.Rigid.value
_WOOD = constants.Item.Wood.value
_BOMB = constants.Item.Bomb.value
_ITEM_MAX = max(item.value for item in constants.Item)
# One-hot channels for everything that can be on a cell.
_CHANNEL_VALUES = (0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 12, 13)
_N_SCALARS = 9  # position(2), ammo, blast, kick, teammate, 3 enemies
_DIRECTIONS = {1: (-1, 0), 2: (1, 0), 3: (0, -1), 4: (0, 1)}


class PommermanEnv:
    def __init__(
        self,
        opponent: str = "simple",   # "simple" | "random"
        seed: int | None = None,
        attack_reward: float = 1.0,
        bomb_reward: float = 0.0,
        danger_penalty: float = 0.05,
        approach_reward: float = 0.05,
        step_penalty: float = 0.005,
        timeout_penalty: float = 0.5,
        win_reward: float = 0.0,
        features: str = "onehot",   # "onehot" | "raw"
    ):
        self.features = features
        self.opponent = opponent
        self.seed_value = seed
        self.attack_reward = attack_reward
        self.bomb_reward = bomb_reward
        self.danger_penalty = danger_penalty
        self.approach_reward = approach_reward
        self.step_penalty = step_penalty
        self.timeout_penalty = timeout_penalty
        self.win_reward = win_reward

        agent_list = [agents.RandomAgent()]           # id 0: our agent (placeholder)
        for i in range(1, 4):
            if opponent == "simple":
                agent_list.append(agents.SimpleAgent())
            elif opponent == "random":
                agent_list.append(agents.RandomAgent())
            else:
                raise ValueError("opponent must be 'simple' or 'random'")

        self.env = pommerman.make(ENV_ID, agent_list)
        self.env.set_training_agent(ME)
        self.size = self.env._board_size
        self.obs_size = (
            (len(_CHANNEL_VALUES) + 2) * self.size ** 2 + _N_SCALARS
            if features == "onehot" else 3 * self.size ** 2 + _N_SCALARS
        )
        self.last_obs = None
        self.last_obs_all = None
        self.my_bombs = {}      # (row, col) -> blast_strength
        self.prev_dist = 0
        self.prev_alive_enemies = 3
        self.steps = 0
        self.reset(seed)

    # ---------- observation ----------
    def featurize(self, obs):
        """Normalized flat vector with one-hot cell channels.

        One-hot is much easier for a small MLP than raw item ids: walls,
        flames, bombs, items and each agent get their own channel.
        """
        s, board = self.size, obs["board"]
        if self.features == "raw":
            return np.concatenate([
                board.reshape(-1).astype(np.float32) / _ITEM_MAX,
                obs["bomb_blast_strength"].reshape(-1).astype(np.float32) / 5.0,
                obs["bomb_life"].reshape(-1).astype(np.float32) / 10.0,
                np.asarray(obs["position"], dtype=np.float32) / s,
                np.array([obs["ammo"] / 5.0, obs["blast_strength"] / 5.0,
                          float(obs["can_kick"])], dtype=np.float32),
                np.array([obs["teammate"].value] +
                         [e.value for e in obs["enemies"]],
                         dtype=np.float32) / _ITEM_MAX,
            ]).astype(np.float32)

        channels = [(board == v).astype(np.float32) for v in _CHANNEL_VALUES]
        channels.append(obs["bomb_blast_strength"].astype(np.float32) / 5.0)
        channels.append(obs["bomb_life"].astype(np.float32) / 10.0)
        spatial = np.stack(channels).reshape(-1)

        position = np.asarray(obs["position"], dtype=np.float32) / s
        me = np.array([obs["ammo"] / 5.0,
                       obs["blast_strength"] / 5.0,
                       float(obs["can_kick"])], dtype=np.float32)
        ids = np.array([obs["teammate"].value] +
                       [e.value for e in obs["enemies"]], dtype=np.float32) / _ITEM_MAX
        return np.concatenate([spatial, position, me, ids]).astype(np.float32)

    def valid_actions(self):
        """Boolean mask: block walking into walls/bombs and bombing w/o ammo."""
        obs = self.last_obs
        board = obs["board"]
        pr, pc = (int(x) for x in obs["position"])
        mask = np.ones(N_ACTIONS, dtype=bool)
        if obs["ammo"] <= 0:
            mask[5] = False
        for a, (dr, dc) in _DIRECTIONS.items():
            r, c = pr + dr, pc + dc
            if (not (0 <= r < self.size and 0 <= c < self.size)
                    or board[r, c] in (_RIGID, _WOOD, _BOMB)):
                mask[a] = False
        return mask

    def _nearest_enemy_dist(self, obs):
        board, (pr, pc) = obs["board"], obs["position"]
        dists = []
        for e in obs["enemies"]:
            where = np.where(board == e.value)
            if len(where[0]):
                dists.append(abs(int(where[0][0]) - int(pr)) +
                             abs(int(where[1][0]) - int(pc)))
        return min(dists) if dists else 0

    def _danger(self, obs):
        """How many of our possible escape cells are covered by a live blast."""
        board = obs["board"]
        life = obs["bomb_life"]
        strength = obs["bomb_blast_strength"]
        pr, pc = int(obs["position"][0]), int(obs["position"][1])
        danger = 0
        for r, c in zip(*np.where(life > 0)):
            rng = int(strength[r, c])
            if rng <= 0 or (r != pr and c != pc):
                continue
            if r == pr:
                steps = range(min(pr, c) + 1, max(pr, c))
                cells = [(pr, x) for x in steps]
            else:
                steps = range(min(pc, c) + 1, max(pc, c))
                cells = [(x, pc) for x in steps]
            for (rr, cc) in cells:
                if board[rr, cc] in (_RIGID, _WOOD):
                    break
                if (rr, cc) == (pr, pc):
                    danger += 1
        return danger

    def _alive_enemies(self):
        return sum(1 for a in self.env._agents
                   if a.is_alive and a.agent_id != ME)

    def _enemy_positions(self, board):
        """Map agent value (11..13) -> position from a board snapshot."""
        pos = {}
        for r, c in zip(*np.where(board >= 11)):
            value = int(board[r, c])
            if 11 <= value <= 13:
                pos[value] = (int(r), int(c))
        return pos

    @staticmethod
    def _blast_cells(board, position, strength, size):
        """Cells a bomb at `position` would hit (walls stop the blast)."""
        cells = {position}
        r, c = position
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            for d in range(1, strength):
                rr, cc = r + dr * d, c + dc * d
                if not (0 <= rr < size and 0 <= cc < size):
                    break
                if board[rr, cc] in (_RIGID, _WOOD):
                    break
                cells.add((rr, cc))
        return cells

    # ---------- Gym-like API ----------
    def reset(self, seed=None):
        if seed is None:
            seed = self.seed_value
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)
            self.env.seed(seed)
        obs = self.env.reset()
        self.last_obs_all = obs
        self.last_obs = obs[ME]
        self.my_bombs = {}
        self.prev_dist = self._nearest_enemy_dist(self.last_obs)
        self.prev_alive_enemies = self._alive_enemies()
        self.steps = 0
        return self.featurize(self.last_obs)

    def step(self, action):
        action = int(np.clip(action, 0, N_ACTIONS - 1))

        # Snapshot the board before the move so we can attribute kills to
        # bombs that *we* placed.
        board_before = self.last_obs["board"].copy()
        enemies_before = self._enemy_positions(board_before)
        life_before = self.last_obs["bomb_life"]
        ammo_before = self.last_obs["ammo"]
        dist_before = self.prev_dist

        # Build the 4-agent action list ourselves: env.act() skips the
        # training agent and would return only 3 actions.
        space = self.env.action_space
        actions = []
        for i, bot in enumerate(self.env._agents):
            if i == ME:
                actions.append(action)
            elif bot.is_alive:
                actions.append(int(bot.act(self.last_obs_all[i], space)))
            else:
                actions.append(0)  # Stop

        obs, rewards, done, info = self.env.step(actions)
        self.last_obs_all = obs
        self.last_obs = obs[ME]
        self.steps += 1

        # Reward shaping: survival vs. attack.
        shaped = float(rewards[ME])
        alive = self.last_obs["alive"]

        # Track our own bombs and credit ourselves only for their kills.
        pos = tuple(int(x) for x in self.last_obs["position"])
        if action == 5 and ammo_before > 0 and life_before[pos] == 0:
            strength = int(self.last_obs["bomb_blast_strength"][pos]) or 2
            self.my_bombs[pos] = strength
            if min(dist_before, 99) <= strength + 2:
                shaped += self.bomb_reward

        our_kills = 0
        for bomb_pos, strength in list(self.my_bombs.items()):
            if self.last_obs["bomb_life"][bomb_pos] == 0:
                blast = self._blast_cells(board_before, bomb_pos, strength, self.size)
                for value, epos in enemies_before.items():
                    if epos in blast and not self.env._agents[value - 10].is_alive:
                        our_kills += 1
                del self.my_bombs[bomb_pos]
        shaped += self.attack_reward * our_kills

        if alive:
            dist = self._nearest_enemy_dist(self.last_obs)
            shaped += self.approach_reward * (dist_before - dist)
            shaped -= self.danger_penalty * self._danger(self.last_obs)
            shaped -= self.step_penalty
            self.prev_dist = dist
        if done:
            if str(info.get("result")) == "Result.Win":
                shaped += self.win_reward
            else:
                shaped -= self.timeout_penalty  # surviving without winning is bad

        info["result"] = info.get("result")
        info["our_kills"] = our_kills
        return self.featurize(self.last_obs), float(shaped), bool(done), info

    # ---------- display ----------
    def render(self):
        board = self.last_obs["board"]
        symbols = {0: " ", 1: "#", 2: "x", 3: "B", 4: "*"}
        for row in board:
            print("|" + "".join(symbols.get(int(v), str(int(v) - 9)) for v in row) + "|")
        print(f"step={self.steps} position={tuple(self.last_obs['position'])} "
              f"alive={self.last_obs['alive']}")

    @property
    def obs_size_(self):
        return self.obs_size
