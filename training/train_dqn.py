import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agent.dqn_agent import DQNAgent
from common.config import dump_yaml, load_cfg
from common.run import MetricsWriter, new_run
from env.traci_env import TraciEnv

try:
    from torch.utils.tensorboard import SummaryWriter
except ImportError:
    SummaryWriter = None


def train(episodes, seed_base, run_dir):
    sumo_cfg = load_cfg("sumo.yaml")
    reward_cfg = load_cfg("reward.yaml")
    dqn_cfg = load_cfg("dqn.yaml")
    profile = dqn_cfg.training.profile
    agent = DQNAgent(dqn_cfg)
    env = TraciEnv(sumo_cfg, reward_cfg)
    writer = MetricsWriter(run_dir / "metrics.csv")
    tb = (run_dir / "tensorboard").mkdir(parents=True, exist_ok=True) or None
    tb_writer = SummaryWriter(str(run_dir / "tensorboard")) if SummaryWriter is not None else None
    for episode in range(episodes):
        seed = seed_base * 1000 + episode
        state = env.reset(seed=seed, demand_profile=profile)
        prior = None
        done = False
        total_reward = 0.0
        loss_sum = 0.0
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
            agent.update(transition, done)
            state = next_state
        env.close()
        if tb_writer is not None:
            tb_writer.add_scalar("episode/return", total_reward, episode)
            tb_writer.add_scalar("agent/epsilon", agent.epsilon, episode)
            tb_writer.add_scalar("agent/gradient_steps", agent._gradient_steps, episode)
        print(f"episode {episode}: return={total_reward:.2f} eps={agent.epsilon:.3f} buffer={len(agent.replay_buffer)}")
    writer.close()
    if tb_writer is not None:
        tb_writer.close()
    agent.save(run_dir / "model" / "agent.pt")
    dump_yaml(dict(dqn_cfg), run_dir / "cfg_snapshot.yaml")


def main():
    parser = argparse.ArgumentParser(description="Train the DQN agent.")
    parser.add_argument("--episodes", type=int, default=None)
    args = parser.parse_args()
    dqn_cfg = load_cfg("dqn.yaml")
    episodes = args.episodes or int(dqn_cfg.training.episodes)
    seed = int(dqn_cfg.training.seed)
    run_dir = new_run("dqn")
    train(episodes, seed, run_dir)
    print(f"dqn agent saved to {run_dir}")


if __name__ == "__main__":
    main()