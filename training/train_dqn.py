import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agent.ablation_agent import AblatedAgent
from agent.dqn_agent import DQNAgent
from common.config import dump_yaml, load_cfg
from common.run import MetricsWriter, new_run
from env.traci_env import TraciEnv

try:
    from torch.utils.tensorboard import SummaryWriter
except ImportError:
    SummaryWriter = None


VARIANTS = {
    "vanilla": {},
    "dueling": {"dueling": True},
    "double": {"double": True},
    "huber": {"huber": True},
    "per": {"per": True},
    "dueling+double": {"dueling": True, "double": True},
}


def train(episodes, seed_base, run_dir, variant="vanilla"):
    sumo_cfg = load_cfg("sumo.yaml")
    reward_cfg = load_cfg("reward.yaml")
    dqn_cfg = load_cfg("dqn.yaml")
    profile = dqn_cfg.training.profile
    if variant not in VARIANTS:
        raise SystemExit(
            f"unknown variant {variant!r}; choose from {sorted(VARIANTS)}"
        )
    # AblatedAgent with no flags is the vanilla agent (pinned by
    # tests/test_ablations.py), so every arm goes through one code path and the
    # vanilla arm is a fair control rather than a separate code path that might
    # have drifted.
    agent = AblatedAgent(dqn_cfg, **VARIANTS[variant])
    env = TraciEnv(sumo_cfg, reward_cfg)
    run_dir.mkdir(parents=True, exist_ok=True)
    writer = MetricsWriter(run_dir / "metrics.csv")
    tb_writer = SummaryWriter(str(run_dir / "tensorboard")) if SummaryWriter is not None else None
    for episode in range(episodes):
        seed = seed_base * 1000 + episode
        state = env.reset(seed=seed, demand_profile=profile)
        done = False
        total_reward = 0.0
        loss_sum = 0.0
        loss_count = 0
        while not done:
            action = agent.select_action(state)
            next_state, reward, done, info = env.step(action)
            transition = (state, action, reward, next_state, done)
            total_reward += reward
            writer.write(
                {
                    "episode": episode,
                    "step": info["episode_step"],
                    "wait_time": info["wait_time"],
                    "queue_length": info["queue_length"],
                    "reward": reward,
                    "seed": seed,
                    "demand_profile": profile,
                    "agent_type": "dqn",
                }
            )
            loss = agent.update(transition, done)
            if loss is not None:
                loss_sum += loss
                loss_count += 1
            state = next_state
        env.close()
        mean_loss = loss_sum / loss_count if loss_count else 0.0
        mean_q = agent.mean_q_value()
        # Raw MSE is not interpretable as a progress signal here. Per-step
        # reward is about -10 and gamma is 0.99, so the discounted horizon is
        # 100 steps and the true Q is around -1000. MSE on targets of that
        # magnitude sits in the hundreds no matter how well the net fits, so
        # loss climbs from ~115 to ~1100 over a run in which return improves
        # 51% and Q converges smoothly toward the analytic value. Dividing by
        # mean(Q^2) gives a scale-free relative error that is flat (~2.9e-3)
        # across the whole run, which is what actually distinguishes healthy
        # scaling from divergence. See architecture.md section 12.
        relative_error = mean_loss / (mean_q * mean_q) if mean_q else 0.0
        if tb_writer is not None:
            # architecture.md section 7 names loss, Q-values and epsilon as the
            # three signals to track during DQN training.
            tb_writer.add_scalar("episode/return", total_reward, episode)
            tb_writer.add_scalar("agent/epsilon", agent.epsilon, episode)
            tb_writer.add_scalar("agent/gradient_steps", agent._gradient_steps, episode)
            tb_writer.add_scalar("agent/loss", mean_loss, episode)
            tb_writer.add_scalar("agent/mean_q", mean_q, episode)
            tb_writer.add_scalar("agent/relative_error", relative_error, episode)
        print(
            f"episode {episode}: return={total_reward:.2f} eps={agent.epsilon:.3f} "
            f"loss={mean_loss:.4f} rel_err={relative_error:.2e} "
            f"buffer={len(agent.replay_buffer)}"
        )
    writer.close()
    if tb_writer is not None:
        tb_writer.close()
    agent.save(run_dir / "model" / "agent.pt")
    # The variant is recorded next to the checkpoint so evaluation can rebuild
    # the same network/buffer class without relying on the directory name.
    (run_dir / "model" / "agent.variant").write_text(variant + "\n", encoding="utf-8")
    dump_yaml(dict(dqn_cfg), run_dir / "cfg_snapshot.yaml")


def main():
    parser = argparse.ArgumentParser(description="Train the DQN agent.")
    parser.add_argument("--episodes", type=int, default=None)
    parser.add_argument(
        "--seed", type=int, default=None,
        help="base seed for the training run; each episode derives its own "
             "demand seed as seed*1000 + episode. Overridable so results can "
             "be shown not to depend on a single training run.",
    )
    parser.add_argument(
        "--variant", default="vanilla", choices=sorted(VARIANTS),
        help="v1.1 architecture ablation (architecture.md section 5.5). "
             "'vanilla' is the unchanged baseline every other arm is compared "
             "against.",
    )
    args = parser.parse_args()
    dqn_cfg = load_cfg("dqn.yaml")
    episodes = args.episodes or int(dqn_cfg.training.episodes)
    seed = int(dqn_cfg.training.seed) if args.seed is None else args.seed
    run_dir = new_run("dqn")
    train(episodes, seed, run_dir, variant=args.variant)
    print(f"dqn agent saved to {run_dir} (training seed {seed}, variant {args.variant})")


if __name__ == "__main__":
    main()