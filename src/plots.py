import pandas as pd
import matplotlib.pyplot as plt

from config import TABLES_DIR, PLOTS_DIR


def plot_bar(df, metric, title, filename):
    plt.figure()
    plt.bar(df["policy"], df[metric])
    plt.title(title)
    plt.xlabel("Policy")
    plt.ylabel(metric)
    plt.xticks(rotation=30)
    plt.tight_layout()

    path = PLOTS_DIR / filename
    plt.savefig(path)
    print(f"[INFO] Saved plot: {path}")


def main():
    df = pd.read_csv(TABLES_DIR / "policy_comparison_summary.csv")

    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    plot_bar(df, "avg_total_revenue", "Revenue Comparison", "revenue.png")
    plot_bar(df, "avg_total_reward", "Reward Comparison", "reward.png")
    plot_bar(df, "avg_units_sold", "Units Sold Comparison", "units.png")
    plot_bar(df, "avg_final_inventory", "Remaining Inventory", "inventory.png")


if __name__ == "__main__":
    main()