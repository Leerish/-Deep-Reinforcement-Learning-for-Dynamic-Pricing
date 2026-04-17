import numpy as np
import pandas as pd
import gymnasium as gym
from gymnasium import spaces

from config import FINAL_FEATURES_FILE


class DynamicPricingEnv(gym.Env):
    """
    Product-wise dynamic pricing environment.

    Each episode corresponds to one product's time-series trajectory.
    The agent adjusts price over time for that product only.
    """

    metadata = {"render_modes": ["human"]}

    def __init__(self, df: pd.DataFrame, max_steps: int | None = None):
        super().__init__()

        self.df = df.copy()
        self.df["time_bucket"] = pd.to_datetime(self.df["time_bucket"])
        self.df = self.df.sort_values(["itemid", "time_bucket"]).reset_index(drop=True)

        # Group rows by item
        self.item_groups = {
            item_id: group.reset_index(drop=True)
            for item_id, group in self.df.groupby("itemid")
            if len(group) >= 2
        }

        self.item_ids = list(self.item_groups.keys())

        if len(self.item_ids) == 0:
            raise ValueError("No valid item trajectories found. Need at least 2 rows per item.")

        self.max_steps = max_steps

        self.action_map = {
            0: -0.10,
            1: -0.05,
            2: 0.00,
            3: 0.05,
            4: 0.10,
        }

        self.action_space = spaces.Discrete(len(self.action_map))

        self.state_columns = [
            "views",
            "carts",
            "purchases",
            "lag_views",
            "lag_carts",
            "lag_purchases",
            "rolling_views_3",
            "rolling_carts_3",
            "rolling_purchases_3",
            "conversion_rate",
            "base_price",
            "initial_inventory",
            "elasticity",
            "category_id_enc",
            "day_of_week",
            "month",
            "day",
        ]

        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(len(self.state_columns) + 2,),
            dtype=np.float32,
        )

        self.current_item_id = None
        self.current_item_df = None
        self.current_step = 0
        self.episode_length = 0

        self.current_price = None
        self.inventory = None

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        rng = np.random.default_rng(seed)

        if options and "itemid" in options:
            chosen_item = options["itemid"]
            if chosen_item not in self.item_groups:
                raise ValueError(f"Requested itemid {chosen_item} not found in environment.")
            self.current_item_id = chosen_item
        else:
            self.current_item_id = rng.choice(self.item_ids)

        self.current_item_df = self.item_groups[self.current_item_id].copy().reset_index(drop=True)

        self.current_step = 0
        self.episode_length = len(self.current_item_df)
        if self.max_steps is not None:
            self.episode_length = min(self.episode_length, self.max_steps)

        first_row = self.current_item_df.iloc[0]
        self.current_price = float(first_row["base_price"])
        self.inventory = int(first_row["initial_inventory"])

        observation = self._get_observation()
        info = self._get_info(
            revenue=0.0,
            units_sold=0,
            adjusted_demand=0.0,
            price_change_pct=0.0,
        )
        return observation, info

    def _get_row(self):
        return self.current_item_df.iloc[self.current_step]

    def _get_observation(self):
        row = self._get_row()
        base_features = row[self.state_columns].astype(np.float32).values
        extra_features = np.array([self.current_price, self.inventory], dtype=np.float32)
        return np.concatenate([base_features, extra_features]).astype(np.float32)

    def _simulate_demand(self, row, new_price: float) -> float:
        demand_score = float(row["demand_score"])
        base_price = float(row["base_price"])
        elasticity = float(row["elasticity"])

        if new_price <= 0:
            new_price = 1.0

        adjusted_demand = demand_score * ((base_price / new_price) ** elasticity)

        # Demand scaling to avoid mostly-zero sales from tiny raw proxy values
        adjusted_demand *= 5.0

        return max(0.0, adjusted_demand)

    def _calculate_reward(
        self,
        units_sold: int,
        new_price: float,
        adjusted_demand: float,
        price_change_pct: float,
    ):
        revenue = units_sold * new_price
        unmet_demand = max(0.0, adjusted_demand - units_sold)

        stockout_penalty = 0.10 * unmet_demand
        volatility_penalty = 0.05 * abs(price_change_pct)

        reward = revenue - stockout_penalty - volatility_penalty
        return reward, revenue, stockout_penalty, volatility_penalty

    def _get_info(
        self,
        revenue: float,
        units_sold: int,
        adjusted_demand: float,
        price_change_pct: float,
    ):
        return {
            "step": self.current_step,
            "itemid": int(self.current_item_id),
            "current_price": float(self.current_price),
            "inventory": int(self.inventory),
            "revenue": float(revenue),
            "units_sold": int(units_sold),
            "adjusted_demand": float(adjusted_demand),
            "price_change_pct": float(price_change_pct),
        }

    def step(self, action):
        if not self.action_space.contains(action):
            raise ValueError(f"Invalid action: {action}")

        row = self._get_row()
        price_change_pct = self.action_map[action]

        new_price = self.current_price * (1.0 + price_change_pct)
        new_price = max(1.0, new_price)

        adjusted_demand = self._simulate_demand(row, new_price)

        units_sold = int(min(self.inventory, np.floor(adjusted_demand)))

        reward, revenue, stockout_penalty, volatility_penalty = self._calculate_reward(
            units_sold=units_sold,
            new_price=new_price,
            adjusted_demand=adjusted_demand,
            price_change_pct=price_change_pct,
        )

        self.current_price = new_price
        self.inventory -= units_sold
        self.current_step += 1

        terminated = self.inventory <= 0
        truncated = self.current_step >= self.episode_length

        if terminated or truncated:
            observation = np.zeros(self.observation_space.shape, dtype=np.float32)
        else:
            observation = self._get_observation()

        info = self._get_info(
            revenue=revenue,
            units_sold=units_sold,
            adjusted_demand=adjusted_demand,
            price_change_pct=price_change_pct,
        )
        info["stockout_penalty"] = stockout_penalty
        info["volatility_penalty"] = volatility_penalty
        info["reward"] = reward

        return observation, reward, terminated, truncated, info

    def render(self):
        print(
            f"Item: {self.current_item_id} | "
            f"Step: {self.current_step} | "
            f"Price: {self.current_price:.2f} | "
            f"Inventory: {self.inventory}"
        )


def load_environment_data(sample_size: int | None = 50000) -> pd.DataFrame:
    """
    Load processed features for RL environment.
    """
    df = pd.read_csv(FINAL_FEATURES_FILE)
    df["time_bucket"] = pd.to_datetime(df["time_bucket"])
    df = df.sort_values(["itemid", "time_bucket"]).reset_index(drop=True)

    if sample_size is not None and sample_size < len(df):
        sampled_itemids = df["itemid"].drop_duplicates().sample(
            n=min(sample_size, df["itemid"].nunique()),
            random_state=42,
        )
        df = df[df["itemid"].isin(sampled_itemids)].reset_index(drop=True)

    return df


if __name__ == "__main__":
    df = load_environment_data(sample_size=2000)
    env = DynamicPricingEnv(df=df, max_steps=20)

    obs, info = env.reset(seed=42)
    print("[INFO] Initial observation shape:", obs.shape)
    print("[INFO] Initial info:", info)

    done = False
    truncated = False
    total_reward = 0.0

    while not (done or truncated):
        action = env.action_space.sample()
        obs, reward, done, truncated, info = env.step(action)
        total_reward += reward
        env.render()
        print(
            f"Action taken: {action}, "
            f"Reward: {reward:.4f}, "
            f"Revenue: {info['revenue']:.4f}, "
            f"Units sold: {info['units_sold']}"
        )

    print(f"\n[INFO] Episode finished. Total reward: {total_reward:.4f}")