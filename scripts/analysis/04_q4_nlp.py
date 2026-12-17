from pathlib import Path
import pandas as pd

from pyspark.ml.feature import (
    RegexTokenizer,
    StopWordsRemover,
    CountVectorizer,
    IDF,
    NGram
)

setup = Path("scripts/data/01_aggregate_reddit.py").read_text()
exec(setup.split("parser = argparse.ArgumentParser()")[0])

RESULT_DIR = Path("outputs/tables/q04")

candidates = pd.read_csv(
    RESULT_DIR / "q4_candidate_dates.csv",
    parse_dates=["date"]
)

spikes = pd.read_csv(
    RESULT_DIR / "q4_individual_spikes.csv",
    parse_dates=["date"]
)

cutoff = candidates.iloc[
    min(4, len(candidates) - 1)
]["spiking_communities"]

top_dates = candidates.loc[
    candidates["spiking_communities"] >= cutoff,
    "date"
]

targets = spikes[
    spikes["date"].isin(top_dates)
][["date", "subreddit"]].drop_duplicates()

targets["date"] = targets["date"].dt.strftime("%Y-%m-%d")

assert not targets.empty, "No candidate spikes found."

print("Selected dates:")
print(top_dates.to_string(index=False))

pairs = spark.createDataFrame(
    list(targets.itertuples(index=False, name=None)),
    ["date", "subreddit"]
).withColumn("date", F.to_date("date"))

months = sorted({
    (d.year, d.month) for d in top_dates
})

frames = []

try:
    for year, month in months:
        print(f"Reading titles: {year}-{month:02d}", flush=True)

        path = (
            f"{DATA_ROOT}/submissions/"
            f"yyyy={year}/mm={month:02d}"
        )

        posts = (
            spark.read.parquet(path)
            .select(
                "title",
                "author",
                "subreddit",
                "created_utc",
                "distinguished",
                "stickied"
            )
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
                F.col("title").isNotNull()
                & (F.length(F.trim("title")) > 0)
                & F.col("author").isNotNull()
                & (F.trim("author") != "")
                & (F.lower("author") != "[deleted]")
                & ~F.col("author").rlike(BOT_RE)
                & F.col("distinguished").isNull()
                & ~F.coalesce(
                    F.col("stickied"), F.lit(False)
                )
            )
            .join(
                F.broadcast(pairs),
                ["date", "subreddit"]
            )
            .select("date", "subreddit", "title")
            .dropDuplicates()
        )

        frames.append(posts)

    titles = frames[0]

    for frame in frames[1:]:
        titles = titles.unionByName(frame)

    titles = titles.cache()

    counts = (
        titles.groupBy("date", "subreddit")
        .count()
    )

    counts.toPandas().to_csv(
        RESULT_DIR / "q4_nlp_title_counts.csv",
        index=False
    )

    # Keep a manageable number of titles per community-day.
    title_window = (
        Window.partitionBy("date", "subreddit")
        .orderBy(F.xxhash64("title"), F.asc("title"))
    )

    sample = (
        titles
        .withColumn(
            "row_num",
            F.row_number().over(title_window)
        )
        .filter(F.col("row_num") <= 500)
        .drop("row_num")
    )

    tokenizer = RegexTokenizer(
        inputCol="title",
        outputCol="tokens",
        pattern=r"[^a-zA-Z]+",
        minTokenLength=3
    )

    tokens = tokenizer.transform(sample)

    remover = StopWordsRemover(
        inputCol="tokens",
        outputCol="words"
    )

    remover.setStopWords(
        remover.getStopWords() + [
            "reddit", "post", "today", "really",
            "just", "like", "anyone", "someone",
            "thing", "things", "does"
        ]
    )

    clean = remover.transform(tokens)

    bigrams = NGram(
        n=2,
        inputCol="words",
        outputCol="bigrams"
    ).transform(clean)

    clean = bigrams.withColumn(
        "terms",
        F.concat("words", "bigrams")
    ).filter(F.size("terms") > 0)

    vectorizer = CountVectorizer(
        inputCol="terms",
        outputCol="term_counts",
        vocabSize=5000,
        minDF=2.0
    )

    cv_model = vectorizer.fit(clean)
    vectors = cv_model.transform(clean)

    idf = IDF(
        inputCol="term_counts",
        outputCol="tfidf"
    )

    features = idf.fit(vectors).transform(vectors)

    vocabulary = cv_model.vocabulary

    from pyspark.ml.functions import vector_to_array
    from pyspark.sql.types import (
        ArrayType, StructType, StructField,
        StringType, DoubleType
    )

    schema = ArrayType(
        StructType([
            StructField("term", StringType()),
            StructField("weight", DoubleType())
        ])
    )

    @F.udf(schema)
    def top_terms(vector):
        values = [
            (vocabulary[i], float(vector[int(i)]))
            for i in vector.indices
            if vector[int(i)] > 0
        ]

        return sorted(
            values,
            key=lambda x: x[1],
            reverse=True
        )[:10]

    terms = (
        features
        .withColumn("keywords", top_terms("tfidf"))
        .select(
            "date",
            "subreddit",
            F.explode("keywords").alias("keyword")
        )
        .select(
            "date",
            "subreddit",
            F.col("keyword.term").alias("term"),
            F.col("keyword.weight").alias("weight")
        )
    )

    keywords = (
        terms.groupBy("date", "subreddit", "term")
        .agg(
            F.sum("weight").alias("tfidf_score"),
            F.count("*").alias("title_count")
        )
        .filter(F.col("title_count") >= 2)
    )

    keyword_window = (
        Window.partitionBy("date", "subreddit")
        .orderBy(
            F.desc("tfidf_score"),
            F.asc("term")
        )
    )

    keywords = (
        keywords
        .withColumn(
            "rank",
            F.row_number().over(keyword_window)
        )
        .filter(F.col("rank") <= 10)
        .orderBy("date", "subreddit", "rank")
    )

    keyword_df = keywords.toPandas()

    keyword_df.to_csv(
        RESULT_DIR / "q4_nlp_keywords.csv",
        index=False
    )

    # Save example titles for manual interpretation.
    examples = (
        titles
        .withColumn(
            "rank",
            F.row_number().over(title_window)
        )
        .filter(F.col("rank") <= 10)
        .orderBy("date", "subreddit", "rank")
    )

    examples.toPandas().to_csv(
        RESULT_DIR / "q4_nlp_example_titles.csv",
        index=False
    )

    print("\nTop keywords:")
    print(keyword_df.head(40).to_string(index=False))

    titles.unpersist()

    print("\nNLP results saved.")

finally:
    spark.stop()
