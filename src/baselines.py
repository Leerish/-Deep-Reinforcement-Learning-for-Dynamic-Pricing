import numpy as np
import pandas as pd

from environment import DynamicPricingEnv, load_environment_data


def fixed_price_policy(_observation, _env: DynamicPricingEnv) -> int:
    """
    Always keep the same price.
    Action 2 -> 0% price change
    """
    return 2


def random_policy(_observation, env: DynamicPricingEnv) -> int:
    """
    Choose a random pricing action.
    """
    return env.action_space.sample()


def rule_based_policy(observation, _env: DynamicPricingEnv) -> int:
    """
    Simple heuristic:
    - If purchases are strong and conversion is decent, raise price
    - If views are high but purchases are weak, lower price
    - Otherwise keep price unchanged
    """
    views = observation[0]
    carts = observation[1]
    purchases = observation[2]
    conversion_rate = observation[9]

    if purchases >= 3 and conversion_rate > 0.05:
        return 3  # +5%
    elif views >= 5 and purchases == 0:
        return 1  # -5%
    elif carts >= 3 and purchases >= 1:
        return 3  # +5%
    else:
        return 2  # no change


def run_single_episode(env: DynamicPricingEnv, policy_fn, seed: int | None = None) -> dict:
    """
    Run one episode using a given policy.
    """
    observation, info = env.reset(seed=seed)

    terminated = False
    truncated = False

    total_reward = 0.0
    total_revenue = 0.0
    total_units_sold = 0
    steps = 0
    action_history = []

    while not (terminated or truncated):
        action = policy_fn(observation, env)
        observation, reward, terminated, truncated, step_info = env.step(action)

        total_reward += reward
        total_revenue += step_info["revenue"]
        total_units_sold += step_info["units_sold"]
        steps += 1
        action_history.append(action)

    avg_action = float(np.mean(action_history)) if action_history else 0.0

    return {
        "itemid": info["itemid"],
        "steps": steps,
        "total_reward": total_reward,
        "total_revenue": total_revenue,
        "total_units_sold": total_units_sold,
        "avg_action": avg_action,
        "final_inventory": env.inventory,
    }


def evaluate_policy(
    env: DynamicPricingEnv,
    policy_fn,
    policy_name: str,
    n_episodes: int = 20,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Evaluate a policy across multiple episodes.
    """
    results = []

    rng = np.random.default_rng(seed)
    episode_seeds = rng.integers(0, 1_000_000, size=n_episodes)

    for ep_seed in episode_seeds:
        result = run_single_episode(env, policy_fn, seed=int(ep_seed))
        result["policy"] = policy_name
        results.append(result)

    return pd.DataFrame(results)


def summarize_results(results_df: pd.DataFrame) -> pd.DataFrame:
    """
    Produce summary metrics for comparison.
    """
    summary = (
        results_df.groupby("policy", as_index=False)
        .agg(
            episodes=("policy", "count"),
            avg_steps=("steps", "mean"),
            avg_total_reward=("total_reward", "mean"),
            avg_total_revenue=("total_revenue", "mean"),
            avg_units_sold=("total_units_sold", "mean"),
            avg_final_inventory=("final_inventory", "mean"),
        )
        .sort_values("avg_total_revenue", ascending=False)
        .reset_index(drop=True)
    )

    return summary


if __name__ == "__main__":
    df = load_environment_data(sample_size=5000)
    env = DynamicPricingEnv(df=df, max_steps=20)

    fixed_results = evaluate_policy(env, fixed_price_policy, "Fixed Price", n_episodes=20)
    random_results = evaluate_policy(env, random_policy, "Random", n_episodes=20)
    rule_results = evaluate_policy(env, rule_based_policy, "Rule-Based", n_episodes=20)

    all_results = pd.concat([fixed_results, random_results, rule_results], ignore_index=True)
    summary = summarize_results(all_results)

    print("\n=== Baseline Summary ===")
    print(summary)

    print("\n=== Sample Episode Results ===")
    print(all_results.head())