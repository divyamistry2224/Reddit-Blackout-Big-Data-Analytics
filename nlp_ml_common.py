"""Shared setup for the NLP and modeling notebooks (Q11, Q12, Q17, Q18).

Same data paths, Spark settings and cleaning rules as the Milestone 2 EDA.
"""
import os
import sys
from datetime import date
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import pyspark
from pyspark.sql import SparkSession, functions as F
from pyspark.errors import AnalysisException

# ---- Configuration -------------------------------------------------------
BUCKET = "chinaza.belolisa-dats6450-fall2026"
READ_FROM_SOURCE = True          # read s3://adg-reddit-data directly (requester-pays, no copy needed)
DATA_ROOT = ("s3a://adg-reddit-data/parquet" if READ_FROM_SOURCE
             else f"s3a://{BUCKET}/reddit/parquet")
OUT_DIR = "nlp_ml_cache"         # intermediate tables, reused on reruns (not committed)
FIG_DIR = Path("figures")
REBUILD = False                  # True = recompute cached tables
LOCAL_TZ = "America/New_York"
BLACKOUT_START = date(2023, 6, 12)
ALL_MONTHS = [(2023, m) for m in range(6, 13)] + [(2024, m) for m in range(1, 8)]

BOT_RE = r"(?i)(bot|b0t)$|^automoderator$"

SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
GREY = "#8a8985"

FIG_DIR.mkdir(exist_ok=True)
pd.set_option("display.max_columns", 50)
pd.set_option("display.width", 200)
pd.set_option("display.max_colwidth", 120)
plt.rcParams.update({
    "figure.figsize": (10, 4.5), "figure.dpi": 110, "axes.prop_cycle": plt.cycler(color=SERIES),
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": "#e4e3df", "grid.linewidth": 0.6, "lines.linewidth": 1.6,
    "axes.titleweight": "bold", "axes.titlesize": 12, "legend.frameon": False,
})

_spark = None


def start_spark(app="group8-nlp-ml", driver_memory="4g"):
    global _spark
    os.environ["PYSPARK_PYTHON"] = sys.executable   # workers use the notebook's environment
    hadoop_aws = "3.4.1" if pyspark.__version__.startswith("4") else "3.3.4"
    cred = ("software.amazon.awssdk.auth.credentials.DefaultCredentialsProvider"
            if hadoop_aws == "3.4.1" else "com.amazonaws.auth.DefaultAWSCredentialsProviderChain")
    builder = SparkSession.builder.appName(app)
    if DATA_ROOT.startswith("s3a://"):
        builder = builder.config("spark.jars.packages", f"org.apache.hadoop:hadoop-aws:{hadoop_aws}")
    _spark = (builder
        .config("spark.hadoop.fs.s3a.aws.credentials.provider", cred)
        .config("spark.hadoop.fs.s3a.requester.pays.enabled", "true")
        .config("spark.hadoop.fs.s3a.path.style.access", "true")
        .config("spark.hadoop.fs.s3a.endpoint.region", "us-east-1")
        .config("spark.sql.session.timeZone", LOCAL_TZ)
        .config("spark.ui.showConsoleProgress", "false")
        .config("spark.sql.shuffle.partitions", "32")
        .config("spark.driver.memory", driver_memory)
        .getOrCreate())
    _spark.sparkContext.setLogLevel("ERROR")
    global HUMAN
    HUMAN = ~(F.col("is_deleted_author") | F.col("is_bot_name") | F.col("is_mod_post"))
    return _spark


def to_ts(c):
    return F.timestamp_seconds(F.col(c).cast("long"))


def flag(expr):
    return F.coalesce(expr, F.lit(False))


def in_months(df, months):
    return df.filter((F.col("yyyy") * 100 + F.col("mm")).isin([y * 100 + m for y, m in months]))


def clean_text(col):
    """Same normalisation as the EDA: decode entities, drop links and Markdown symbols."""
    return F.trim(F.regexp_replace(F.regexp_replace(F.regexp_replace(F.regexp_replace(
        F.regexp_replace(F.regexp_replace(F.regexp_replace(col,
        "&amp;", "&"), "&gt;", ">"), "&lt;", "<"),
        r"\[([^\]]*)\]\([^)]*\)", "$1"),
        r"https?://\S+|www\.\S+", ""),
        r"[*_~`#>]+", ""),
        r"\s+", " "))


def prep(df):
    """Add the EDA flags. `human` rows exclude deleted authors, bots and moderator items."""
    return (df
        .withColumn("subreddit", F.lower("subreddit"))
        .withColumn("created", to_ts("created_utc"))
        .withColumn("date", F.to_date("created"))
        .withColumn("is_deleted_author", flag(F.col("author") == "[deleted]"))
        .withColumn("is_bot_name", flag(F.col("author").rlike(BOT_RE)))
        .withColumn("is_mod_post", flag(F.col("distinguished").isNotNull() | F.col("stickied"))))


HUMAN = None   # set by start_spark(): rows that are not deleted authors, bots or moderator items


def comments(spark=None, files=None):
    """Comments with EDA flags. `files` = optional list of Parquet files (for file sampling)."""
    spark = spark or _spark
    raw = (spark.read.option("basePath", f"{DATA_ROOT}/comments").parquet(*files) if files
           else spark.read.parquet(f"{DATA_ROOT}/comments"))
    return (prep(raw)
        .withColumn("is_top_level", flag(F.col("parent_id").startswith("t3_")))
        .withColumn("is_removed", flag(F.col("body") == "[removed]"))
        .withColumn("is_deleted", flag(F.col("body") == "[deleted]")))


def submissions(spark=None):
    spark = spark or _spark
    return (prep(spark.read.parquet(f"{DATA_ROOT}/submissions"))
        .withColumn("is_removed", flag(F.col("selftext") == "[removed]"))
        .withColumn("is_deleted", flag(F.col("selftext") == "[deleted]")))


def list_parquet(table, months, spark=None):
    """List the Parquet files of a table for the given months (sorted, so they are in file order)."""
    spark = spark or _spark
    jvm, conf = spark._jvm, spark._jsc.hadoopConfiguration()
    out = []
    for y, m in months:
        p = jvm.org.apache.hadoop.fs.Path(f"{DATA_ROOT}/{table}/yyyy={y}/mm={m:02d}")
        fs = p.getFileSystem(conf)
        if not fs.exists(p):
            continue
        it = fs.listFiles(p, True)
        while it.hasNext():
            name = it.next().getPath().toString()
            if name.endswith(".parquet") and "/parts/" not in name:
                out.append(name)
    return sorted(out)


def cached(name, build, spark=None):
    """Compute a table once, store it as Parquet in OUT_DIR, and reuse it afterwards."""
    spark = spark or _spark
    path = f"{OUT_DIR}/{name}"
    if not REBUILD:
        try:
            return spark.read.parquet(path)
        except AnalysisException:
            pass
    build().write.mode("overwrite").parquet(path)
    return spark.read.parquet(path)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG_DIR / name.split("_")[0] / f"{name}.png", dpi=150, bbox_inches="tight")
    plt.show()


def legend_below(ax, ncol=2):
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=ncol)
