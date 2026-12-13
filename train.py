"""Train the A2C agent against the real Pommerman environment.

Improvements: one-hot observations, invalid-action masking, GAE advantages,
advantage normalization and learning-rate annealing.

Example:
    python train.py --episodes 500 --opponent simple --out agent.npz
"""

import argparse

import numpy as np

from agent import A2CAgent
from env import N_ACTIONS, PommermanEnv


def flush(agent, buffer, bootstrap):
    """Run one update on a chunk of transitions."""
    states = np.stack([t[0] for t in buffer])
    actions = np.array([t[1] for t in buffer])
    rewards = np.array([t[2] for t in buffer], dtype=np.float32)
    values = np.array([t[3] for t in buffer], dtype=np.float32)
    dones = np.array([t[4] for t in buffer], dtype=bool)
    masks = np.stack([t[5] for t in buffer])
    agent.learn(states, actions, rewards, values, dones, bootstrap, masks)


def build_env(args, opponent):
    return PommermanEnv(
        opponent=opponent, seed=args.seed,
        attack_reward=args.attack_reward,
        bomb_reward=args.bomb_reward,
        danger_penalty=args.danger_penalty,
        approach_reward=args.approach_reward,
        step_penalty=args.step_penalty,
        timeout_penalty=args.timeout_penalty,
        win_reward=args.win_reward,
        features=args.features,
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--episodes", type=int, default=500)
    ap.add_argument("--opponent", choices=["simple", "random"], default="simple")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--lr-final", type=float, default=3e-3)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--gae-lambda", type=float, default=0.95)
    ap.add_argument("--n-step", type=int, default=5,
                    help=">0 uses classic n-step returns; 0 uses GAE")
    ap.add_argument("--features", choices=["raw", "onehot"], default="raw")
    ap.add_argument("--mask", action="store_true",
                    help="enable invalid-action masking (experimental)")
    ap.add_argument("--rollout", type=int, default=5)
    ap.add_argument("--entropy-coef", type=float, default=0.02)
    ap.add_argument("--entropy-final", type=float, default=0.002)
    ap.add_argument("--attack-reward", type=float, default=1.0)
    ap.add_argument("--bomb-reward", type=float, default=0.0)
    ap.add_argument("--danger-penalty", type=float, default=0.05)
    ap.add_argument("--approach-reward", type=float, default=0.05)
    ap.add_argument("--step-penalty", type=float, default=0.005)
    ap.add_argument("--timeout-penalty", type=float, default=0.5)
    ap.add_argument("--win-reward", type=float, default=0.0)
    ap.add_argument("--switch-episode", type=int, default=0,
                    help="if >0, switch opponent at this episode")
    ap.add_argument("--curriculum-opponent", choices=["simple", "random"],
                    default="simple")
    ap.add_argument("--init-model", default="",
                    help="start from an existing checkpoint (e.g. behavior cloning)")
    ap.add_argument("--out", default="agent.npz")
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--render-every", type=int, default=0)
    args = ap.parse_args()

    env = build_env(args, args.opponent)
    agent = A2CAgent(
        n_obs=env.obs_size, n_actions=N_ACTIONS, hidden=args.hidden, lr=args.lr,
        gamma=args.gamma, gae_lambda=args.gae_lambda, n_step=args.n_step,
        feature_id=0 if args.features == "raw" else 1,
        entropy_coef=args.entropy_coef, seed=args.seed,
    )
    if args.init_model:
        init = A2CAgent.load(args.init_model)
        for k in agent.params:
            agent.params[k] = init.params[k].copy()
        print(f"Initialized weights from {args.init_model}")

    history = []
    anneal_start = 1
    print(f"Training A2C on real Pommerman | {env.size}x{env.size} "
          f"opponent={args.opponent} episodes={args.episodes} obs={env.obs_size}")
    for ep in range(1, args.episodes + 1):
        if args.switch_episode and ep == args.switch_episode:
            env = build_env(args, args.curriculum_opponent)
            anneal_start = ep  # restart LR/entropy schedule for the new stage
            print(f"ep {ep}: curriculum -> opponent={args.curriculum_opponent}")
        frac = (ep - anneal_start) / max(1, args.episodes - anneal_start)
        # Anneal exploration and learning rate.
        agent.entropy_coef = args.entropy_coef + frac * (args.entropy_final - args.entropy_coef)
        agent.lr = args.lr + frac * (args.lr_final - args.lr)

        state = env.reset()
        buffer = []
        ep_reward = 0.0
        done = False
        wins = 0

        while not done:
            mask = env.valid_actions() if args.mask else np.ones(N_ACTIONS, dtype=bool)
            probs, value = agent.predict(state, mask)
            action = int(agent.rng.choice(N_ACTIONS, p=probs))
            next_state, reward, done, info = env.step(action)
            buffer.append((state, action, reward, value, done, mask))
            state = next_state
            ep_reward += reward

            if len(buffer) >= args.rollout or done:
                _, next_value = agent.predict(state)
                flush(agent, buffer, next_value)
                buffer = []

            if args.render_every and ep % args.render_every == 0:
                env.render()

        wins = int(str(info.get("result")) == "Result.Win")
        history.append((ep_reward, env.steps, wins))
        if ep % args.log_every == 0 or ep == 1:
            w = np.array(history[-args.log_every:])
            print(f"ep {ep:5d} | reward {w[:,0].mean():7.3f} (last {ep_reward:7.3f}) "
                  f"| len {w[:,1].mean():6.1f} | wins {int(w[:,2].sum()):3d}/{len(w)} "
                  f"| entropy {agent.entropy_coef:.4f} lr {agent.lr:.5f}")

    agent.save(args.out)
    w = np.array(history[-min(50, len(history)):])
    print(f"\nSaved '{args.out}'. Last-50 mean reward: {w[:,0].mean():.3f}, "
          f"wins: {int(w[:,2].sum())}/{len(w)}")


if __name__ == "__main__":
    main()
