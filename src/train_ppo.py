import pandas as pd
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.evaluation import evaluate_policy

from config import MODELS_DIR, RESULTS_DIR, TABLES_DIR, RANDOM_SEED
from environment import DynamicPricingEnv, load_environment_data


def make_env(sample_size: int = 10000, max_steps: int = 20):
    """
    Create monitored PPO environment.
    """
    df = load_environment_data(sample_size=sample_size)
    env = DynamicPricingEnv(df=df, max_steps=max_steps)
    env = Monitor(env)
    return env


def train_ppo_model(
    sample_size: int = 10000,
    max_steps: int = 20,
    total_timesteps: int = 30000,
):
    """
    Train a PPO agent on the dynamic pricing environment.
    """
    env = make_env(sample_size=sample_size, max_steps=max_steps)

    model = PPO(
        policy="MlpPolicy",
        env=env,
        learning_rate=3e-4,
        n_steps=1024,
        batch_size=64,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.01,
        vf_coef=0.5,
        verbose=1,
        seed=RANDOM_SEED,
    )

    model.learn(total_timesteps=total_timesteps)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    model_path = MODELS_DIR / "ppo_dynamic_pricing"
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
                "model": "PPO",
                "sample_size": sample_size,
                "max_steps": max_steps,
                "total_timesteps": total_timesteps,
                "mean_eval_reward": mean_reward,
                "std_eval_reward": std_reward,
            }
        ]
    )

    metrics_path = TABLES_DIR / "ppo_metrics.csv"
    metrics.to_csv(metrics_path, index=False)

    print("\n[INFO] PPO training completed.")
    print(f"[INFO] Model saved to: {model_path}")
    print(f"[INFO] Metrics saved to: {metrics_path}")
    print(f"[INFO] Mean evaluation reward: {mean_reward:.4f}")
    print(f"[INFO] Std evaluation reward: {std_reward:.4f}")

    return model, env, metrics


if __name__ == "__main__":
    train_ppo_model(
        sample_size=10000,
        max_steps=20,
        total_timesteps=30000,
    )