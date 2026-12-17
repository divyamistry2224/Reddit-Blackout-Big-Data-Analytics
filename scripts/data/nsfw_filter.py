from pathlib import Path
import pandas as pd


def get_nsfw_communities():
    files = sorted(
        Path("data/divya_features").glob(
            "nsfw_stats_*.parquet"
        )
    )

    if not files:
        raise RuntimeError("NSFW statistics unavailable.")

    stats = pd.concat(
        [pd.read_parquet(f) for f in files],
        ignore_index=True
    )

    stats = stats.groupby("subreddit").agg(
        n_posts=("n_posts", "sum"),
        n_nsfw=("n_nsfw", "sum")
    )

    stats["nsfw_share"] = (
        stats["n_nsfw"] / stats["n_posts"]
    )

    excluded = set(
        stats.index[stats["nsfw_share"] >= 0.5]
    )

    print("NSFW classification months:", len(files))
    print("Predominantly NSFW communities:", len(excluded))

    return excluded
