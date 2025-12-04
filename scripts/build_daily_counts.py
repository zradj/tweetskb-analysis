from pyspark.sql import SparkSession, functions as F
import sys

spark = (
    SparkSession.builder
    .appName("TweetsKB_DailyCounts_Simple")
    .getOrCreate()
)

path = sys.argv[1]

# Load as text
lines = spark.read.text(path).toDF("line")

# --------------------------------------
# 1) Get only lines with dc:created
#    Example line:
#    <tweet_uri> dc:created "2023-06-01T12:34:56"^^xsd:dateTime .
# --------------------------------------
created_lines = lines.filter(F.col("line").contains("dc:created"))

# Extract tweet URI and timestamp literal
created = created_lines.select(
    # subject between first < and >
    F.regexp_extract("line", r'^<([^>]*)>', 1).alias("tweet_uri"),
    # timestamp inside the first pair of quotes
    F.regexp_extract("line", r'"([^"]+)"', 1).alias("created_raw")
).withColumn(
    "created_ts",
    F.to_timestamp("created_raw")  # Spark will try ISO8601
).withColumn(
    "date",
    F.to_date("created_ts")
)

# --------------------------------------
# 2) Group by date and count tweets
# --------------------------------------
daily_counts = (
    created
    .groupBy("date")
    .agg(F.countDistinct("tweet_uri").alias("tweet_count"))
    .orderBy("date")
)

daily_counts.show(40, truncate=False)

# --------------------------------------
# 3) Save result to CSV
# --------------------------------------
(
    daily_counts
    .coalesce(1)
    .write
    .option("header", "true")
    .mode("overwrite")
    .csv(f"output/daily_counts_{path.removeprefix('datasets/month_').removesuffix('.n3')}")
)

spark.stop()