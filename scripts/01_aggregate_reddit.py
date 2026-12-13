
import argparse
import time
from pathlib import Path
import pyspark
from pyspark.sql import SparkSession, Window
from pyspark.sql import functions as F


BUCKET = "g41923931-datsbd-s2026"
DATA_ROOT = "s3a://adg-reddit-data/parquet"

MONTHS = (
    [(2023, month) for month in range(6, 13)]
    + [(2024, month) for month in range(1, 8)]
)

RESULT_DIR = Path("outputs/divya")
FIG_DIR = Path("figures/divya")
SPARK_TMP = Path.home() / "spark_tmp_divya"

for folder in [RESULT_DIR, FIG_DIR, SPARK_TMP]:
    folder.mkdir(parents=True, exist_ok=True)

CACHE_ROOT = f"s3a://{BUCKET}/reddit/eda_cache/divya_final"
BOT_RE = r"(?i)(bot|b0t)$|^automoderator$"

print("Data:", DATA_ROOT)
print("Number of months:", len(MONTHS))

spark_jars = Path(pyspark.__file__).parent / "jars"
hadoop_jars = list(spark_jars.glob("hadoop-client-runtime-*.jar"))

if len(hadoop_jars) != 1:
    raise RuntimeError("Could not identify the bundled Hadoop version.")

HADOOP_VERSION = (
    hadoop_jars[0].name
    .removeprefix("hadoop-client-runtime-")
    .removesuffix(".jar")
)

if tuple(map(int, HADOOP_VERSION.split(".")[:2])) >= (3, 4):
    CRED_PROVIDER = (
        "software.amazon.awssdk.auth.credentials."
        "DefaultCredentialsProvider"
    )
else:
    CRED_PROVIDER = (
        "com.amazonaws.auth.DefaultAWSCredentialsProviderChain"
    )

spark = (
    SparkSession.builder
    .appName("Group8-Divya-Q3-Q4")
    .master("local[2]")
    .config(
        "spark.jars.packages",
        f"org.apache.hadoop:hadoop-aws:{HADOOP_VERSION}",
    )
    .config(
        "spark.hadoop.fs.s3a.aws.credentials.provider",
        CRED_PROVIDER,
    )
    .config("spark.hadoop.fs.s3a.endpoint.region", "us-east-1")
    .config("spark.sql.session.timeZone", "UTC")
    .config("spark.driver.memory", "4g")
    .config("spark.sql.shuffle.partitions", "64")
    .config("spark.sql.adaptive.enabled", "true")
    .config("spark.local.dir", str(SPARK_TMP))
    .config("spark.hadoop.fs.s3a.requester.pays.enabled", "true")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")

print("Spark:", spark.version)
print("Hadoop:", HADOOP_VERSION)
print("Timezone:", spark.conf.get("spark.sql.session.timeZone"))

def read_month(table, year, month):
    path = (
        f"{DATA_ROOT}/{table}/"
        f"yyyy={year}/mm={month:02d}"
    )

    return (
        spark.read.parquet(path)
        .select(
            "author",
            "subreddit",
            "created_utc",
            "distinguished",
            "stickied",
        )
        .withColumn(
            "subreddit",
            F.lower(F.trim(F.col("subreddit"))),
        )
        .withColumn(
            "created",
            F.timestamp_seconds(
                F.col("created_utc").cast("long")
            ),
        )
        .withColumn("date", F.to_date("created"))
        .withColumn(
            "is_bot",
            F.coalesce(
                F.col("author").rlike(BOT_RE),
                F.lit(False),
            ),
        )
        .withColumn(
            "is_mod_post",
            F.col("distinguished").isNotNull()
            | F.coalesce(F.col("stickied"), F.lit(False)),
        )
        .filter(
            F.col("subreddit").isNotNull()
            & (F.col("subreddit") != "")
            & F.col("created").isNotNull()
            & (F.year("created") == year)
            & (F.month("created") == month)
        )
    )

def build_q3_month(year, month):
    source = read_month("comments", year, month)

    eligible = source.filter(
        F.col("author").isNotNull()
        & (F.trim(F.col("author")) != "")
        & (F.lower(F.col("author")) != "[deleted]")
        & ~F.col("is_bot")
        & ~F.col("is_mod_post")
    )

    author_counts = (
        eligible
        .groupBy("subreddit", "author")
        .agg(F.count("*").alias("author_comments"))
    )

    subreddit_window = Window.partitionBy("subreddit")

    ranking_window = (
        Window.partitionBy("subreddit")
        .orderBy(
            F.desc("author_comments"),
            F.asc("author"),
        )
    )

    ranked = (
        author_counts
        .withColumn(
            "active_authors",
            F.count("*").over(subreddit_window),
        )
        .withColumn(
            "author_rank",
            F.row_number().over(ranking_window),
        )
        .withColumn(
            "top_author_count",
            F.ceil(F.col("active_authors") * 0.01).cast("long"),
        )
    )

    summary = (
        ranked
        .groupBy("subreddit")
        .agg(
            F.first("active_authors").alias("active_authors"),
            F.first("top_author_count").alias("top_author_count"),
            F.sum("author_comments").alias("total_comments"),
            F.sum(
                F.when(
                    F.col("author_rank") <= F.col("top_author_count"),
                    F.col("author_comments"),
                ).otherwise(0)
            ).alias("top_author_comments"),
        )
        .withColumn(
            "top_1pct_share",
            100.0
            * F.col("top_author_comments")
            / F.col("total_comments"),
        )
        .withColumn(
            "selected_author_share",
            100.0
            * F.col("top_author_count")
            / F.col("active_authors"),
        )
        .withColumn(
            "month",
            F.lit(f"{year}-{month:02d}-01").cast("date"),
        )
    )

    destination = (
        f"{CACHE_ROOT}/q3_monthly/"
        f"month_key={year}-{month:02d}"
    )

    summary.write.mode("overwrite").parquet(destination)

    print(f"Saved Q3 results for {year}-{month:02d}", flush=True)

def q4_cache_exists(path):
    marker = spark._jvm.org.apache.hadoop.fs.Path(
        path + "/_SUCCESS"
    )
    filesystem = marker.getFileSystem(
        spark._jsc.hadoopConfiguration()
    )
    return filesystem.exists(marker)

def build_q4_daily(year, month):
    frames = []

    for table in ["comments", "submissions"]:
        source = read_month(table, year, month)

        eligible = source.filter(
            F.col("author").isNotNull()
            & (F.trim(F.col("author")) != "")
            & (F.lower(F.col("author")) != "[deleted]")
            & ~F.col("is_bot")
            & ~F.col("is_mod_post")
        )

        counts = (
            eligible
            .groupBy("subreddit", "date")
            .agg(F.count("*").alias("n"))
            .withColumn("record_type", F.lit(table))
        )

        frames.append(counts)

    daily = (
        frames[0]
        .unionByName(frames[1])
        .groupBy("subreddit", "date")
        .agg(
            F.sum(
                F.when(
                    F.col("record_type") == "comments",
                    F.col("n"),
                ).otherwise(0)
            ).alias("comments"),

            F.sum(
                F.when(
                    F.col("record_type") == "submissions",
                    F.col("n"),
                ).otherwise(0)
            ).alias("submissions"),
        )
        .withColumn(
            "activity",
            F.col("comments") + F.col("submissions"),
        )
    )

    destination = (
        f"{CACHE_ROOT}/q4_daily/"
        f"month_key={year}-{month:02d}"
    )

    daily.write.mode("overwrite").parquet(destination)


parser = argparse.ArgumentParser()
parser.add_argument("--test", action="store_true")
parser.add_argument("--month", type=str, default=None)
parser.add_argument(
    "--task",
    choices=["q3", "q4", "both"],
    default="both"
)

args = parser.parse_args()

if args.month:
    year, month = map(int, args.month.split("-"))
    if (year, month) not in MONTHS:
        parser.error("Month is outside the dataset period.")
    MONTHS = [(year, month)]

try:
    if args.test:
        for table in ["comments", "submissions"]:
            print(f"Testing {table}", flush=True)
            read_month(table, 2023, 6).show(5)
        print("S3 and Spark test successful.", flush=True)

    else:
        for year, month in MONTHS:
            key = f"{year}-{month:02d}"
            print(f"Processing {key}", flush=True)

            jobs = [
                ("q3_monthly", build_q3_month),
                ("q4_daily", build_q4_daily),
            ]

            if args.task == "q3":
                jobs = jobs[:1]
            elif args.task == "q4":
                jobs = jobs[1:]

            for name, function in jobs:
                destination = (
                    f"{CACHE_ROOT}/{name}/month_key={key}"
                )

                if q4_cache_exists(destination):
                    print(f"Skipping completed {name}: {key}",
                          flush=True)
                    continue

                started = time.perf_counter()
                function(year, month)

                elapsed = (time.perf_counter() - started) / 60
                print(f"Completed {name}: {key} "
                      f"({elapsed:.2f} minutes)", flush=True)

        print("All monthly aggregates completed.", flush=True)

finally:
    spark.stop()
