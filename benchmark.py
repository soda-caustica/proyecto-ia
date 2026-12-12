"""Benchmark: A2C agent vs. Pommerman baseline bots.

Runs the same number of FFA games for three policies in slot 0 and reports
win rate and average survival, so the trained agent can be contrasted with
existing implementations (SimpleAgent / RandomAgent).

Example:
    python benchmark.py --games 20 --opponent simple
"""

import argparse

import numpy as np
from pommerman import agents, constants

from agent import A2CAgent
from env import N_ACTIONS, PommermanEnv


def make_slot0_bot(name):
    if name == "simple":
        bot = agents.SimpleAgent()
    else:
        bot = agents.RandomAgent()
    bot.init_agent(0, constants.GameType.FFA)
    return bot


def run(policy, games, opponent, model, seed):
    a2c = A2CAgent.load(model) if policy == "a2c" else None
    features = "onehot" if (a2c is not None and a2c.feature_id == 1) else "raw"
    env = PommermanEnv(opponent=opponent, seed=seed, features=features)
    bot = make_slot0_bot(policy) if policy in ("simple", "random") else None

    wins, lengths = 0, []
    for _ in range(games):
        state = env.reset()
        done = False
        info = {}
        while not done:
            if a2c is not None:
                mask = env.valid_actions()
                probs, _ = a2c.predict(state, mask)
                action = int(np.argmax(probs))
            elif policy == "random":
                action = int(np.random.randint(N_ACTIONS))
            else:
                action = int(bot.act(env.last_obs_all[0], env.env.action_space))
            state, _, done, info = env.step(action)
        wins += int(str(info.get("result")) == "Result.Win")
        lengths.append(env.steps)

    return wins / games, float(np.mean(lengths))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--games", type=int, default=20)
    ap.add_argument("--opponent", choices=["simple", "random"], default="simple")
    ap.add_argument("--model", default="agent.npz")
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--seeds", type=str, default="",
                    help="comma-separated seeds; overrides --seed")
    args = ap.parse_args()

    seeds = [int(s) for s in args.seeds.split(",") if s.strip()] or [args.seed]
    print(f"Benchmark | {args.games} games x {len(seeds)} seed(s) | opponents: {args.opponent}")
    print(f"{'policy':10s} {'win rate':>9s} {'avg steps':>10s}  {'per seed':s}")
    for name in ("a2c", "simple", "random"):
        rates, lengths = [], []
        for seed in seeds:
            rate, length = run(name, args.games, args.opponent, args.model, seed)
            rates.append(rate)
            lengths.append(length)
        total = np.mean(rates)
        detail = " ".join(f"{r:.0%}" for r in rates)
        print(f"{name:10s} {total:9.2%} {np.mean(lengths):10.1f}  {detail}")


if __name__ == "__main__":
    main()
