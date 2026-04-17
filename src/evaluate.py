import pandas as pd
from stable_baselines3 import DQN, PPO

from config import MODELS_DIR, TABLES_DIR
from environment import DynamicPricingEnv, load_environment_data
from baselines import (
    evaluate_policy,
    fixed_price_policy,
    random_policy,
    rule_based_policy,
    summarize_results,
)


def evaluate_rl_model(env, model, model_name: str, n_episodes: int = 20) -> pd.DataFrame:
    """
    Evaluate a trained RL model across multiple episodes.
    """
    results = []

    for ep in range(n_episodes):
        obs, info = env.reset(seed=42 + ep)

        terminated = False
        truncated = False

        total_reward = 0.0
        total_revenue = 0.0
        total_units_sold = 0
        steps = 0
        actions = []

        while not (terminated or truncated):
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, step_info = env.step(int(action))

            total_reward += reward
            total_revenue += step_info["revenue"]
            total_units_sold += step_info["units_sold"]
            steps += 1
            actions.append(int(action))

        avg_action = sum(actions) / len(actions) if actions else 0.0

        results.append(
            {
                "itemid": info["itemid"],
                "steps": steps,
                "total_reward": total_reward,
                "total_revenue": total_revenue,
                "total_units_sold": total_units_sold,
                "avg_action": avg_action,
                "final_inventory": env.inventory,
                "policy": model_name,
            }
        )

    return pd.DataFrame(results)


def main():
    df = load_environment_data(sample_size=5000)
    env = DynamicPricingEnv(df=df, max_steps=20)

    # Baselines
    fixed_results = evaluate_policy(env, fixed_price_policy, "Fixed Price", n_episodes=20)
    random_results = evaluate_policy(env, random_policy, "Random", n_episodes=20)
    rule_results = evaluate_policy(env, rule_based_policy, "Rule-Based", n_episodes=20)

    # RL models
    dqn_model = DQN.load(str(MODELS_DIR / "dqn_dynamic_pricing"))
    ppo_model = PPO.load(str(MODELS_DIR / "ppo_dynamic_pricing"))

    dqn_results = evaluate_rl_model(env, dqn_model, "DQN", n_episodes=20)
    ppo_results = evaluate_rl_model(env, ppo_model, "PPO", n_episodes=20)

    all_results = pd.concat(
        [fixed_results, random_results, rule_results, dqn_results, ppo_results],
        ignore_index=True,
    )

    summary = summarize_results(all_results)

    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    all_results.to_csv(TABLES_DIR / "all_policy_results.csv", index=False)
    summary.to_csv(TABLES_DIR / "policy_comparison_summary.csv", index=False)

    print("\n=== Final Policy Comparison Summary ===")
    print(summary)

    print("\n[INFO] Saved detailed results to:")
    print(TABLES_DIR / "all_policy_results.csv")

    print("\n[INFO] Saved summary table to:")
    print(TABLES_DIR / "policy_comparison_summary.csv")


if __name__ == "__main__":
    main()