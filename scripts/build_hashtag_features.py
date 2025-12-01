from pyspark.sql import SparkSession, functions as F

spark = (
    SparkSession.builder
    .appName("TweetsKB_HashtagCounts")
    # you can tweak this a bit if you want
    .config("spark.driver.memory", "2g")
    .getOrCreate()
)

# Adjust path if needed
path = "datasets/month_2023-06.n3"
lines = spark.read.text(path).toDF("line")

# -------------------------------------------------
# 1) TWEETS: tweet_bnode + date
# -------------------------------------------------
tweet_pattern = (
    r'^(_:\S+).*dc:created\s+"([^"]+)"\^\^xsd:dateTime.*'
    r'onyx:hasEmotionSet\s+(_:\S+);\s*schema:interactionStatistic\s+(_:\S+),\s+(_:\S+)\s*\.'
)

tweets = (
    lines
    .filter(F.col("line").contains("rdf:type sioc:Post"))
    .select(
        F.regexp_extract("line", tweet_pattern, 1).alias("tweet_bnode"),
        F.regexp_extract("line", tweet_pattern, 2).alias("created_raw"),
    )
    .filter(F.col("tweet_bnode") != "")
    .withColumn("created_ts", F.to_timestamp("created_raw"))
    .withColumn("date", F.to_date("created_ts"))
    .select("tweet_bnode", "date")
)

# -------------------------------------------------
# 2) HASHTAGS via schema:mentions + sioc_t:Tag + rdfs:label
# -------------------------------------------------
mention_lines = lines.filter(F.col("line").contains("schema:mentions"))

tweet_tag = (
    mention_lines
    .select(
        F.regexp_extract("line", r'^(_:\S+)\s+schema:mentions\s+(_:\S+)\s*\.', 1).alias("tweet_bnode"),
        F.regexp_extract("line", r'^(_:\S+)\s+schema:mentions\s+(_:\S+)\s*\.', 2).alias("tag_bnode"),
    )
    .filter(F.col("tweet_bnode") != "")
)

tag_lines = lines.filter(F.col("line").contains("rdf:type sioc_t:Tag"))

tags = (
    tag_lines
    .select(
        F.regexp_extract("line", r'^(_:\S+)\s+rdf:type\s+sioc_t:Tag\s*;\s*rdfs:label\s+"([^"]+)"', 1).alias("tag_bnode"),
        F.regexp_extract("line", r'^(_:\S+)\s+rdf:type\s+sioc_t:Tag\s*;\s*rdfs:label\s+"([^"]+)"', 2).alias("hashtag"),
    )
    .filter(F.col("tag_bnode") != "")
)

tweet_hashtags = (
    tweet_tag
    .join(tags, on="tag_bnode", how="inner")
    .select("tweet_bnode", "hashtag")
)

# -------------------------------------------------
# 3) Join: tweet_bnode -> (date, hashtag)
# -------------------------------------------------
full = (
    tweets
    .join(tweet_hashtags, on="tweet_bnode", how="inner")
    .select("tweet_bnode", "date", "hashtag")
)

# -------------------------------------------------
# 4) Aggregate per (date, hashtag)
# -------------------------------------------------
daily_hashtag = (
    full
    .groupBy("date", "hashtag")
    .agg(
        F.countDistinct("tweet_bnode").alias("tweet_count")
    )
    .orderBy("date", "hashtag")
)

# Don't .show() big result; just write it
(
    daily_hashtag
    .coalesce(1)
    .write
    .option("header", "true")
    .mode("overwrite")
    .csv("output/daily_hashtag_counts_2023-06")
)

spark.stop()
print("Saved: output/daily_hashtag_counts_2023-06")