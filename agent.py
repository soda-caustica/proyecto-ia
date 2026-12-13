"""A small Advantage Actor-Critic (A2C) agent written in NumPy only.

One shared MLP outputs a policy (softmax) and a state value. Learning uses
n-step returns, an advantage baseline, a value loss and an entropy bonus,
with Adam as the optimizer.
"""

from __future__ import annotations

import numpy as np


class A2CAgent:
    def __init__(
        self,
        n_obs: int,
        n_actions: int,
        hidden: int = 128,
        lr: float = 3e-3,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        n_step: int = 0,          # >0 uses classic n-step returns instead of GAE
        feature_id: int = 1,      # 0=raw board ids, 1=one-hot channels
        value_coef: float = 0.5,
        entropy_coef: float = 0.01,
        max_grad_norm: float = 5.0,
        seed: int | None = None,
    ):
        self.n_obs = int(n_obs)
        self.n_actions = int(n_actions)
        self.hidden = int(hidden)
        self.lr = lr
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.n_step = n_step
        self.feature_id = feature_id
        self.value_coef = value_coef
        self.entropy_coef = entropy_coef
        self.max_grad_norm = max_grad_norm
        self.rng = np.random.default_rng(seed)

        s1 = np.sqrt(2.0 / self.n_obs)
        s2 = np.sqrt(2.0 / self.hidden)
        self.params = {
            "W1": self.rng.normal(0, s1, (self.hidden, self.n_obs)),
            "b1": np.zeros(self.hidden),
            "Wp": self.rng.normal(0, s2, (self.n_actions, self.hidden)),
            "bp": np.zeros(self.n_actions),
            "Wv": self.rng.normal(0, s2, (1, self.hidden)),
            "bv": np.zeros(1),
        }
        self.m = {k: np.zeros_like(v) for k, v in self.params.items()}
        self.v = {k: np.zeros_like(v) for k, v in self.params.items()}
        self.t = 0

    # ---------- forward ----------
    def _forward(self, x, mask=None):
        x = np.atleast_2d(x).astype(np.float32)
        p = self.params
        z1 = x @ p["W1"].T + p["b1"]
        h = np.maximum(z1, 0.0)
        logits = h @ p["Wp"].T + p["bp"]
        if mask is not None:
            logits = np.where(np.atleast_2d(mask), logits, -1e9)
        values = (h @ p["Wv"].T + p["bv"]).ravel()
        z = logits - logits.max(axis=1, keepdims=True)
        e = np.exp(z)
        probs = e / e.sum(axis=1, keepdims=True)
        return {"x": x, "z1": z1, "h": h, "logits": logits,
                "probs": probs, "values": values}

    def predict(self, state, mask=None):
        f = self._forward(state, mask)
        return f["probs"][0], float(f["values"][0])

    def act(self, state, mask=None):
        probs, _ = self.predict(state, mask)
        return int(self.rng.choice(self.n_actions, p=probs))

    # ---------- learning ----------
    def learn(self, states, actions, rewards, values, dones, bootstrap, masks=None):
        """Update the network using Generalized Advantage Estimation.

        states:    (T, n_obs)
        actions:   (T,)
        rewards:   (T,)
        values:    (T,) V(s_t) recorded before taking action a_t
        dones:     (T,) bool
        bootstrap: V(s_T) for the state after the last transition
        masks:     (T, n_actions) valid-action masks
        """
        T = len(rewards)
        if self.n_step > 0:
            returns = np.zeros(T, dtype=np.float32)
            for t in range(T):
                total, g, terminated = 0.0, 1.0, False
                for k in range(t, min(t + self.n_step, T)):
                    total += g * rewards[k]
                    g *= self.gamma
                    if dones[k]:
                        terminated = True
                        break
                if not terminated:
                    if t + self.n_step < T:
                        total += (self.gamma ** self.n_step) * values[t + self.n_step]
                    else:
                        total += g * bootstrap
                returns[t] = total
            advantages = returns - values
        else:
            next_values = np.empty(T, dtype=np.float32)
            next_values[:-1] = values[1:]
            next_values[-1] = bootstrap
            not_done = (~dones).astype(np.float32)

            deltas = rewards + self.gamma * next_values * not_done - values
            advantages = np.zeros(T, dtype=np.float32)
            g = 0.0
            for t in range(T - 1, -1, -1):
                g = deltas[t] + self.gamma * self.gae_lambda * not_done[t] * g
                advantages[t] = g
            returns = advantages + values

        # Normalizing advantages reduces gradient variance.
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        f = self._forward(states, masks)
        probs = f["probs"]
        logp = np.log(probs + 1e-8)
        entropy = -(probs * logp).sum(axis=1)

        onehot = np.eye(self.n_actions, dtype=np.float32)[actions]
        dlogits = (probs - onehot) * advantages[:, None] / T
        dlogits += self.entropy_coef * probs * (logp + entropy[:, None]) / T
        dvalues = (2 * self.value_coef * (f["values"] - returns) / T).reshape(-1, 1)

        self._apply_gradients(f, dlogits, dvalues)
        return float(np.mean(returns)), float(np.mean(entropy))

    # ---------- shared optimizer ----------
    def _apply_gradients(self, f, dlogits, dvalues):
        p = self.params
        dh = dlogits @ p["Wp"] + dvalues @ p["Wv"]
        dz1 = dh * (f["z1"] > 0)
        grads = {
            "W1": dz1.T @ f["x"],
            "b1": dz1.sum(axis=0),
            "Wp": dlogits.T @ f["h"],
            "bp": dlogits.sum(axis=0),
            "Wv": dvalues.T @ f["h"],
            "bv": dvalues.sum(axis=0),
        }

        norm = np.sqrt(sum(np.sum(g ** 2) for g in grads.values()))
        if norm > self.max_grad_norm:
            scale = self.max_grad_norm / (norm + 1e-8)
            grads = {k: g * scale for k, g in grads.items()}

        self.t += 1
        b1, b2, eps = 0.9, 0.999, 1e-8
        for k, g in grads.items():
            self.m[k] = b1 * self.m[k] + (1 - b1) * g
            self.v[k] = b2 * self.v[k] + (1 - b2) * g ** 2
            mhat = self.m[k] / (1 - b1 ** self.t)
            vhat = self.v[k] / (1 - b2 ** self.t)
            p[k] -= self.lr * mhat / (np.sqrt(vhat) + eps)

    def imitate(self, states, actions, returns=None, masks=None):
        """One supervised (behavior-cloning) update toward expert actions."""
        B = len(actions)
        f = self._forward(states, masks)
        probs = f["probs"]
        onehot = np.eye(self.n_actions, dtype=np.float32)[actions]
        dlogits = (probs - onehot) / B
        if returns is None:
            dvalues = np.zeros((B, 1), dtype=np.float32)
        else:
            dvalues = (2 * self.value_coef * (f["values"] - returns) / B).reshape(-1, 1)
        self._apply_gradients(f, dlogits, dvalues)
        return float(np.mean(-np.log(probs[np.arange(B), actions] + 1e-8)))

    # ---------- persistence ----------
    def save(self, path):
        meta = np.array([self.n_obs, self.n_actions, self.hidden,
                         self.feature_id], dtype=np.int64)
        np.savez(path, meta=meta, **self.params)

    @classmethod
    def load(cls, path, **kwargs):
        data = np.load(path)
        if "meta" in data:
            meta = [int(x) for x in data["meta"]]
            kwargs.setdefault("n_obs", meta[0])
            kwargs.setdefault("n_actions", meta[1])
            kwargs.setdefault("hidden", meta[2])
            if len(meta) > 3:
                kwargs.setdefault("feature_id", meta[3])
        agent = cls(**kwargs)
        for k in agent.params:
            agent.params[k] = data[k].copy()
        return agent
