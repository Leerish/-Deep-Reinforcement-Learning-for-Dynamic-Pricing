from pathlib import Path

import numpy as np
import pandas as pd
from stable_baselines3 import DQN
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.evaluation import evaluate_policy

from config import MODELS_DIR, RESULTS_DIR, TABLES_DIR, RANDOM_SEED
from environment import DynamicPricingEnv, load_environment_data


def make_env(sample_size: int = 10000, max_steps: int = 20):
    """
    Create monitored DQN environment.
    """
    df = load_environment_data(sample_size=sample_size)
    env = DynamicPricingEnv(df=df, max_steps=max_steps)
    env = Monitor(env)
    return env


def train_dqn_model(
    sample_size: int = 10000,
    max_steps: int = 20,
    total_timesteps: int = 30000,
):
    """
    Train a DQN agent on the dynamic pricing environment.
    """
    env = make_env(sample_size=sample_size, max_steps=max_steps)

    model = DQN(
        policy="MlpPolicy",
        env=env,
        learning_rate=1e-3,
        buffer_size=10000,
        learning_starts=1000,
        batch_size=64,
        tau=1.0,
        gamma=0.99,
        train_freq=4,
        target_update_interval=500,
        exploration_fraction=0.30,
        exploration_initial_eps=1.0,
        exploration_final_eps=0.05,
        verbose=1,
        seed=RANDOM_SEED,
    )

    model.learn(total_timesteps=total_timesteps)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    model_path = MODELS_DIR / "dqn_dynamic_pricing"
    model.save(str(model_path))

    mean_reward, std_reward = evaluate_policy(
        model,
        env,
        n_eval_episodes=20,
        deterministic=True,
    )

    metrics = pd.DataFrame(
        [
            {
                "model": "DQN",
                "sample_size": sample_size,
                "max_steps": max_steps,
                "total_timesteps": total_timesteps,
                "mean_eval_reward": mean_reward,
                "std_eval_reward": std_reward,
            }
        ]
    )

    metrics_path = TABLES_DIR / "dqn_metrics.csv"
    metrics.to_csv(metrics_path, index=False)

    print("\n[INFO] DQN training completed.")
    print(f"[INFO] Model saved to: {model_path}")
    print(f"[INFO] Metrics saved to: {metrics_path}")
    print(f"[INFO] Mean evaluation reward: {mean_reward:.4f}")
    print(f"[INFO] Std evaluation reward: {std_reward:.4f}")

    return model, env, metrics


if __name__ == "__main__":
    train_dqn_model(
        sample_size=10000,
        max_steps=20,
        total_timesteps=30000,
    )