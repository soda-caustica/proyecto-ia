"""Watch the trained A2C agent play against the real Pommerman bots.

Example:
    python play.py --model agent.npz --episodes 3 --render
"""

import argparse

import numpy as np

from agent import A2CAgent
from env import ACTIONS, N_ACTIONS, PommermanEnv


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="agent.npz")
    ap.add_argument("--episodes", type=int, default=3)
    ap.add_argument("--opponent", choices=["simple", "random"], default="simple")
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--render", action="store_true")
    ap.add_argument("--attack-reward", type=float, default=1.0)
    ap.add_argument("--bomb-reward", type=float, default=0.0)
    ap.add_argument("--danger-penalty", type=float, default=0.05)
    ap.add_argument("--approach-reward", type=float, default=0.05)
    ap.add_argument("--step-penalty", type=float, default=0.005)
    ap.add_argument("--timeout-penalty", type=float, default=0.5)
    ap.add_argument("--win-reward", type=float, default=0.0)
    args = ap.parse_args()

    agent = A2CAgent.load(args.model)
    env = PommermanEnv(
        opponent=args.opponent, seed=args.seed,
        attack_reward=args.attack_reward,
        bomb_reward=args.bomb_reward,
        danger_penalty=args.danger_penalty,
        approach_reward=args.approach_reward,
        step_penalty=args.step_penalty,
        timeout_penalty=args.timeout_penalty,
        win_reward=args.win_reward,
        features="onehot" if agent.feature_id == 1 else "raw",
    )

    rewards, wins = [], 0
    for ep in range(1, args.episodes + 1):
        state = env.reset()
        total = 0.0
        done = False
        info = {}
        while not done:
            mask = env.valid_actions()
            probs, _ = agent.predict(state, mask)
            action = int(np.argmax(probs))
            if args.render:
                print(f"action: {ACTIONS[action]}")
                env.render()
            state, reward, done, info = env.step(action)
            total += reward
        rewards.append(total)
        won = str(info.get("result")) == "Result.Win"
        wins += int(won)
        print(f"episode {ep}: reward={total:.3f} steps={env.steps} "
              f"result={info.get('result')}")

    print(f"\nmean reward: {np.mean(rewards):.3f} | wins: {wins}/{args.episodes}")


if __name__ == "__main__":
    main()
