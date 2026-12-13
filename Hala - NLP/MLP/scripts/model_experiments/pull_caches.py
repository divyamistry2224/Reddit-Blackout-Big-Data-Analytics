import os, sys
from pathlib import Path
import pyspark
from pyspark.sql import SparkSession
out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
jar = next((Path(pyspark.__file__).parent / "jars").glob("hadoop-client-runtime-*.jar"))
hv = jar.name.removeprefix("hadoop-client-runtime-").removesuffix(".jar")
spark = (SparkSession.builder.master("local[2]").appName("pull")
         .config("spark.driver.memory", "4g")
         .config("spark.jars.packages", f"org.apache.hadoop:hadoop-aws:{hv}")
         .config("spark.hadoop.fs.s3a.aws.credentials.provider", "software.amazon.awssdk.auth.credentials.DefaultCredentialsProvider")
         .config("spark.hadoop.fs.s3a.endpoint.region", "us-east-1")
         .config("spark.sql.execution.arrow.pyspark.enabled", "true").getOrCreate())
spark.sparkContext.setLogLevel("ERROR")
root = "s3a://hala-bucket-2/reddit-nlp-ml/cache"
for name in ["q13_table", "q14_table", "q14_author_month"]:
    df = spark.read.parquet(f"{root}/{name}" if name != "q14_author_month" else f"{root}/{name}/*")
    print(name, df.count(), df.columns, flush=True)
    df.toPandas().to_parquet(out / f"{name}.parquet", index=False)
spark.stop()
