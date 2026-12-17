from pathlib import Path
import argparse

setup = Path("scripts/data/01_aggregate_reddit.py").read_text()
exec(setup.split("parser = argparse.ArgumentParser()")[0])

OUT = Path("data/divya_features")
OUT.mkdir(parents=True, exist_ok=True)

AI_RE = (
    r"(?i)\b(chatgpt|gpt[- ]?4|openai|"
    r"midjourney|dall[- ]?e|generative ai|"
    r"stable diffusion|copilot)\b"
)

parser = argparse.ArgumentParser()
parser.add_argument("--month", required=True)
parser.add_argument(
    "--task",
    choices=["q9", "q10", "q15"],
    required=True
)
args = parser.parse_args()

year, month = map(int, args.month.split("-"))
key = args.month


def load_data(table, columns):
    path = (
        f"{DATA_ROOT}/{table}/"
        f"yyyy={year}/mm={month:02d}"
    )

    return (
        spark.read.parquet(path)
        .select(*columns)
        .withColumn(
            "subreddit",
            F.lower(F.trim("subreddit"))
        )
        .withColumn(
            "date",
            F.to_date(
                F.timestamp_seconds(
                    F.col("created_utc").cast("long")
                )
            )
        )
        .filter(
            F.col("author").isNotNull()
            & (F.trim("author") != "")
            & (F.lower("author") != "[deleted]")
            & (
                F.lit(args.task == "q15")
                | ~F.col("author").rlike(BOT_RE)
            )
            & F.col("subreddit").isNotNull()
            & ~F.col("subreddit").startswith("u_")
            & F.col("distinguished").isNull()
            & ~F.coalesce(
                F.col("stickied"), F.lit(False)
            )
            & (F.year("date") == year)
            & (F.month("date") == month)
        )
    )


base_columns = [
    "id", "author", "subreddit", "created_utc",
    "distinguished", "stickied"
]

try:
    if args.task == "q9":

        comments = load_data(
            "comments", base_columns + ["body"]
        )

        communities = [
            "chatgpt", "openai", "artificial",
            "machinelearning", "technology",
            "programming", "teachers",
            "professors", "education",
            "writing", "writers", "art",
            "artistlounge", "careerguidance",
            "jobs", "cscareerquestions"
        ]

        comments = (
            comments
            .filter(F.col("subreddit").isin(communities))
            .filter(
                F.col("body").isNotNull()
                & ~F.col("body").isin(
                    "[deleted]", "[removed]"
                )
            )
            .withColumn(
                "ai_mention",
                F.col("body").rlike(AI_RE)
            )
        )

        from pyspark import StorageLevel

        comments = comments.persist(StorageLevel.DISK_ONLY)

        counts = comments.groupBy("subreddit").agg(
            F.count("*").alias("total_comments"),
            F.sum(
                F.col("ai_mention").cast("long")
            ).alias("ai_mentions")
        )

        counts.toPandas().to_csv(
            OUT / f"q9_counts_{key}.csv",
            index=False
        )

        window = (
            Window.partitionBy("subreddit")
            .orderBy(F.xxhash64("id"), F.asc("id"))
        )

        sample = (
            comments.filter("ai_mention")
            .withColumn(
                "rn", F.row_number().over(window)
            )
            .filter(F.col("rn") <= 1000)
            .select(
                "subreddit", "date",
                F.substring("body", 1, 4000).alias("body")
            )
        )

        sample.toPandas().to_parquet(
            OUT / f"q9_text_{key}.parquet",
            index=False
        )

    elif args.task == "q10":

        posts = load_data(
            "submissions",
            base_columns + [
                "title", "score",
                "num_comments", "over_18"
            ]
        )

        nsfw_stats = (
            posts.groupBy("subreddit")
            .agg(
                F.count("*").alias("n_posts"),
                F.sum(
                    F.when(F.col("over_18"), 1)
                    .otherwise(0)
                ).alias("n_nsfw")
            )
        )

        nsfw_stats.toPandas().to_parquet(
            OUT / f"nsfw_stats_{key}.parquet",
            index=False
        )

        sample = (
            posts
            .filter(
                F.col("title").isNotNull()
                & (F.length(F.trim("title")) > 0)
                & ~F.coalesce(
                    F.col("over_18"), F.lit(False)
                )
                & F.col("num_comments").isNotNull()
                & (F.col("num_comments") >= 0)
            )
            .filter(
                F.pmod(F.xxhash64("id"), F.lit(200))
                == 0
            )
            .select(
                "subreddit", "date", "title",
                "score", "num_comments"
            )
        )

        sample.toPandas().to_parquet(
            OUT / f"q10_titles_{key}.parquet",
            index=False
        )

    elif args.task == "q15":

        frames = []

        for table in ["comments", "submissions"]:

            records = load_data(
                table, base_columns
            )

            sampled = records.filter(
                F.pmod(
                    F.xxhash64("author"),
                    F.lit(200)
                ) == 0
            )

            frames.append(
                sampled.select(
                    "author", "subreddit", "date"
                ).withColumn(
                    "record_type", F.lit(table)
                )
            )

        activity = frames[0].unionByName(frames[1])

        features = activity.groupBy("author").agg(
            F.sum(
                F.when(
                    F.col("record_type") == "comments", 1
                ).otherwise(0)
            ).alias("comments"),
            F.sum(
                F.when(
                    F.col("record_type") == "submissions", 1
                ).otherwise(0)
            ).alias("submissions"),
            F.countDistinct("date").alias("active_days"),
            F.countDistinct("subreddit").alias(
                "distinct_communities"
            )
        )

        features = (
            features
            .withColumn("author_id", F.sha2("author", 256))
            .drop("author")
        )

        features.toPandas().to_parquet(
            OUT / f"q15_users_{key}.parquet",
            index=False
        )

    print(f"Saved {args.task}: {key}", flush=True)

finally:
    spark.stop()
