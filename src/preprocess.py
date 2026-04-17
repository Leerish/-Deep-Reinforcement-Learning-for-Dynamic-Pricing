import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder

from config import (
    AGGREGATED_DEMAND_FILE,
    CATEGORY_TREE_FILE,
    CLEAN_EVENTS_FILE,
    EVENTS_FILE,
    FINAL_FEATURES_FILE,
    ITEM_PROPERTIES_PART1_FILE,
    ITEM_PROPERTIES_PART2_FILE,
    PROCESSED_DATA_DIR,
    RANDOM_SEED,
    TIME_FREQUENCY,
    DEFAULT_BASE_PRICE_MIN,
    DEFAULT_BASE_PRICE_MAX,
    DEFAULT_INVENTORY_MIN,
    DEFAULT_INVENTORY_MAX,
    DEFAULT_ELASTICITY_MIN,
    DEFAULT_ELASTICITY_MAX,
    create_directories,
)


warnings.filterwarnings("ignore")


def load_events(events_file: Path) -> pd.DataFrame:
    """
    Load the RetailRocket events.csv file.
    Expected columns usually include:
    - timestamp
    - visitorid
    - event
    - itemid
    - transactionid (optional / sparse)
    """
    if not events_file.exists():
        raise FileNotFoundError(
            f"Could not find events file at: {events_file}\n"
            f"Please place events.csv inside data/raw/"
        )

    df = pd.read_csv(events_file)
    print(f"[INFO] Loaded events data: {df.shape}")
    return df


def clean_events(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean and standardize events data.
    """
    required_cols = {"timestamp", "visitorid", "event", "itemid"}
    missing_cols = required_cols - set(df.columns)

    if missing_cols:
        raise ValueError(f"Missing required columns in events data: {missing_cols}")

    df = df.copy()

    # Convert timestamp from milliseconds to datetime
    df["datetime"] = pd.to_datetime(df["timestamp"], unit="ms", errors="coerce")

    # Drop invalid rows
    df = df.dropna(subset=["datetime", "visitorid", "event", "itemid"])

    # Standardize types
    df["visitorid"] = df["visitorid"].astype("int64")
    df["itemid"] = df["itemid"].astype("int64")
    df["event"] = df["event"].astype(str).str.strip().str.lower()

    # Keep only known event types if present
    valid_events = {"view", "addtocart", "transaction"}
    df = df[df["event"].isin(valid_events)]

    # Sort chronologically
    df = df.sort_values("datetime").reset_index(drop=True)

    print(f"[INFO] Cleaned events data: {df.shape}")
    print(f"[INFO] Event type distribution:\n{df['event'].value_counts()}")
    return df


def add_time_features(df: pd.DataFrame, time_frequency: str = TIME_FREQUENCY) -> pd.DataFrame:
    """
    Add time-based aggregation buckets and calendar features.
    """
    df = df.copy()

    df["time_bucket"] = df["datetime"].dt.floor(time_frequency)
    df["day_of_week"] = df["datetime"].dt.dayofweek
    df["hour"] = df["datetime"].dt.hour
    df["date"] = df["datetime"].dt.date

    return df


def aggregate_demand_signals(df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate interaction events into demand-related signals per item and time bucket.
    Output features:
    - views
    - carts
    - purchases
    """
    df = df.copy()

    grouped = (
        df.groupby(["itemid", "time_bucket", "day_of_week"], as_index=False)["event"]
        .value_counts()
        .pivot_table(
            index=["itemid", "time_bucket", "day_of_week"],
            columns="event",
            values="count",
            fill_value=0
        )
        .reset_index()
    )

    grouped.columns.name = None

    for col in ["view", "addtocart", "transaction"]:
        if col not in grouped.columns:
            grouped[col] = 0

    grouped = grouped.rename(
        columns={
            "view": "views",
            "addtocart": "carts",
            "transaction": "purchases",
        }
    )

    grouped = grouped.sort_values(["itemid", "time_bucket"]).reset_index(drop=True)

    print(f"[INFO] Aggregated demand data: {grouped.shape}")
    return grouped


def create_demand_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create lag, rolling, and demand proxy features.
    """
    df = df.copy()

    # Lag features
    df["lag_views"] = df.groupby("itemid")["views"].shift(1).fillna(0)
    df["lag_carts"] = df.groupby("itemid")["carts"].shift(1).fillna(0)
    df["lag_purchases"] = df.groupby("itemid")["purchases"].shift(1).fillna(0)

    # Rolling features
    df["rolling_views_3"] = (
        df.groupby("itemid")["views"]
        .transform(lambda x: x.rolling(window=3, min_periods=1).mean())
    )
    df["rolling_carts_3"] = (
        df.groupby("itemid")["carts"]
        .transform(lambda x: x.rolling(window=3, min_periods=1).mean())
    )
    df["rolling_purchases_3"] = (
        df.groupby("itemid")["purchases"]
        .transform(lambda x: x.rolling(window=3, min_periods=1).mean())
    )

    # Conversion rate
    df["conversion_rate"] = df["purchases"] / df["views"].replace(0, np.nan)
    df["conversion_rate"] = df["conversion_rate"].fillna(0.0)

    # Demand proxy score
    df["demand_score"] = (
        0.2 * df["views"]
        + 0.5 * df["carts"]
        + 1.0 * df["purchases"]
    )

    return df


def load_category_tree(category_tree_file: Path) -> pd.DataFrame | None:
    """
    Load category tree if available.
    """
    if not category_tree_file.exists():
        print("[WARN] category_tree.csv not found. Continuing without category data.")
        return None

    category_df = pd.read_csv(category_tree_file)
    print(f"[INFO] Loaded category tree: {category_df.shape}")
    return category_df


def load_item_properties(part1_file: Path, part2_file: Path) -> pd.DataFrame | None:
    """
    Load and combine item properties if available.
    Useful later if we want category/property-based enrichment.
    """
    parts = []

    if part1_file.exists():
        parts.append(pd.read_csv(part1_file))
    if part2_file.exists():
        parts.append(pd.read_csv(part2_file))

    if not parts:
        print("[WARN] Item properties files not found. Continuing without item metadata.")
        return None

    props = pd.concat(parts, ignore_index=True)
    print(f"[INFO] Loaded item properties: {props.shape}")
    return props


def assign_synthetic_pricing_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Since RetailRocket does not provide explicit item prices for dynamic pricing,
    assign synthetic base price, starting inventory, and elasticity per item.
    """
    df = df.copy()
    rng = np.random.default_rng(RANDOM_SEED)

    unique_items = df["itemid"].unique()

    item_feature_map = pd.DataFrame({
        "itemid": unique_items,
        "base_price": rng.uniform(
            DEFAULT_BASE_PRICE_MIN,
            DEFAULT_BASE_PRICE_MAX,
            size=len(unique_items)
        ),
        "initial_inventory": rng.integers(
            DEFAULT_INVENTORY_MIN,
            DEFAULT_INVENTORY_MAX + 1,
            size=len(unique_items)
        ),
        "elasticity": rng.uniform(
            DEFAULT_ELASTICITY_MIN,
            DEFAULT_ELASTICITY_MAX,
            size=len(unique_items)
        ),
    })

    df = df.merge(item_feature_map, on="itemid", how="left")
    return df


def add_category_placeholder(df: pd.DataFrame) -> pd.DataFrame:
    """
    Since mapping item -> category may require extra work from item properties,
    start with a placeholder category for stable pipeline execution.
    Later we can replace this with real item-category mapping.
    """
    df = df.copy()

    # Placeholder category based on item buckets for now
    df["category_id"] = (df["itemid"] % 20).astype(int)

    encoder = LabelEncoder()
    df["category_id_enc"] = encoder.fit_transform(df["category_id"])

    return df


def finalize_feature_table(df: pd.DataFrame) -> pd.DataFrame:
    """
    Final cleanup before saving processed features.
    """
    df = df.copy()

    # Convert time bucket into additional numeric signals
    df["month"] = pd.to_datetime(df["time_bucket"]).dt.month
    df["day"] = pd.to_datetime(df["time_bucket"]).dt.day

    # Reorder important columns
    preferred_cols = [
        "itemid",
        "time_bucket",
        "day_of_week",
        "month",
        "day",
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
        "demand_score",
        "base_price",
        "initial_inventory",
        "elasticity",
        "category_id",
        "category_id_enc",
    ]

    existing_cols = [col for col in preferred_cols if col in df.columns]
    remaining_cols = [col for col in df.columns if col not in existing_cols]

    df = df[existing_cols + remaining_cols]
    return df


def save_dataframe(df: pd.DataFrame, output_file: Path) -> None:
    """
    Save dataframe to CSV.
    """
    output_file.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_file, index=False)
    print(f"[INFO] Saved file to: {output_file}")


def run_preprocessing_pipeline() -> None:
    """
    Execute full preprocessing pipeline.
    """
    create_directories()

    # Load
    events_df = load_events(EVENTS_FILE)

    # Clean
    clean_df = clean_events(events_df)
    clean_df = add_time_features(clean_df)

    # Save clean events
    save_dataframe(clean_df, CLEAN_EVENTS_FILE)

    # Aggregate demand
    agg_df = aggregate_demand_signals(clean_df)
    save_dataframe(agg_df, AGGREGATED_DEMAND_FILE)

    # Optional loads for future use
    _ = load_category_tree(CATEGORY_TREE_FILE)
    _ = load_item_properties(ITEM_PROPERTIES_PART1_FILE, ITEM_PROPERTIES_PART2_FILE)

    # Feature engineering
    features_df = create_demand_features(agg_df)
    features_df = assign_synthetic_pricing_features(features_df)
    features_df = add_category_placeholder(features_df)
    features_df = finalize_feature_table(features_df)

    # Save final features
    save_dataframe(features_df, FINAL_FEATURES_FILE)

    print("\n[INFO] Preprocessing pipeline completed successfully.")
    print("[INFO] Final dataset preview:")
    print(features_df.head())
    print("\n[INFO] Final dataset shape:", features_df.shape)


if __name__ == "__main__":
    run_preprocessing_pipeline()