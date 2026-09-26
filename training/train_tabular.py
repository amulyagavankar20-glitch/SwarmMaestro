import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agent.tabular_agent import TabularAgent
from common.config import dump_yaml, load_cfg
from common.run import MetricsWriter, new_run
from env.traci_env import TraciEnv


def train(episodes, seed_base, run_dir):
    sumo_cfg = load_cfg("sumo.yaml")
    reward_cfg = load_cfg("reward.yaml")
    tabular_cfg = load_cfg("tabular.yaml")
    profile = tabular_cfg.training.profile
    agent = TabularAgent(tabular_cfg)
    env = TraciEnv(sumo_cfg, reward_cfg)
    writer = MetricsWriter(run_dir / "metrics.csv")
    for episode in range(episodes):
        seed = seed_base * 1000 + episode
        state = env.reset(seed=seed, demand_profile=profile)
        done = False
        total_reward = 0.0
        while not done:
            action = agent.select_action(state)
            next_state, reward, done, info = env.step(action)
            agent.update((state, action, reward, next_state, done), done)
            state = next_state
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
                    "agent_type": "tabular",
                }
            )
        env.close()
        print(f"episode {episode}: return={total_reward:.2f} eps={agent.epsilon:.3f} states={len(agent.q_table)}")
    writer.close()
    agent.save(run_dir / "model" / "agent.pkl")
    dump_yaml(dict(tabular_cfg), run_dir / "cfg_snapshot.yaml")


def main():
    parser = argparse.ArgumentParser(description="Train the tabular Q-learning agent.")
    parser.add_argument("--episodes", type=int, default=None)
    args = parser.parse_args()
    tabular_cfg = load_cfg("tabular.yaml")
    episodes = args.episodes or int(tabular_cfg.training.episodes)
    seed = int(tabular_cfg.training.seed)
    run_dir = new_run("tabular")
    train(episodes, seed, run_dir)
    print(f"tabular agent saved to {run_dir}")


if __name__ == "__main__":
    main()