from pyspark.sql import SparkSession, functions as F
import os
import sys

path = sys.argv[1]

if os.path.exists(f'output/daily_features_ensemble_{path.removeprefix('datasets/month_').removesuffix('.n3')}'):
    print(f'{path} is already done')
    sys.exit(0)

spark = (
    SparkSession.builder
    .appName("TweetsKB_DailyFeatures")
    .master("local[2]")
    .config("spark.driver.memory", "2g")
    .config("spark.executor.memory", "2g")
    .config("spark.sql.shuffle.partitions", "4")
    .getOrCreate()
)

lines = spark.read.text(path).toDF("line")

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
        F.regexp_extract("line", tweet_pattern, 3).alias("emotion_set_bnode"),
        F.regexp_extract("line", tweet_pattern, 4).alias("stat1_bnode"),
        F.regexp_extract("line", tweet_pattern, 5).alias("stat2_bnode"),
    )
    .filter(F.col("tweet_bnode") != "")
    .withColumn("created_ts", F.to_timestamp("created_raw"))
    .withColumn("date", F.to_date("created_ts"))
)

es_pattern = (
    r'^(_:\S+)\s+rdf:type\s+onyx:EmotionSet\s*;'
    r'\s*onyx:hasEmotion\s+(_:\S+),\s+(_:\S+)\s*\.'
)

emotion_sets = (
    lines
    .filter(F.col("line").contains("rdf:type onyx:EmotionSet"))
    .select(
        F.regexp_extract("line", es_pattern, 1).alias("emotion_set_bnode"),
        F.regexp_extract("line", es_pattern, 2).alias("em_pos_bnode"),
        F.regexp_extract("line", es_pattern, 3).alias("em_neg_bnode"),
    )
    .filter(F.col("emotion_set_bnode") != "")
)


em_pattern = (
    r'^(_:\S+)\s+onyx:hasEmotionCategory\s+wna:(\S+)\s*;'
    r'\s*onyx:hasEmotionIntensity\s+"([^"]+)"\^\^xsd:double\s*\.'
)

emotions = (
    lines
    .filter(F.col("line").contains("onyx:hasEmotionCategory"))
    .select(
        F.regexp_extract("line", em_pattern, 1).alias("emotion_bnode"),
        F.regexp_extract("line", em_pattern, 2).alias("emotion_type"),
        F.regexp_extract("line", em_pattern, 3).alias("intensity_str"),
    )
    .filter(F.col("emotion_bnode") != "")
    .withColumn("intensity", F.col("intensity_str").cast("double"))
)

pos_emotions = (
    emotions
    .filter(F.col("emotion_type") == "positive-emotion")
    .select(
        F.col("emotion_bnode").alias("em_pos_bnode"),
        F.col("intensity").alias("pos_intensity")
    )
)

neg_emotions = (
    emotions
    .filter(F.col("emotion_type") == "negative-emotion")
    .select(
        F.col("emotion_bnode").alias("em_neg_bnode"),
        F.col("intensity").alias("neg_intensity")
    )
)

tweets_with_es = (
    tweets
    .join(emotion_sets, on="emotion_set_bnode", how="left")
)

tweets_with_sentiment = (
    tweets_with_es
    .join(pos_emotions, on="em_pos_bnode", how="left")
    .join(neg_emotions, on="em_neg_bnode", how="left")
)

stat_pattern = (
    r'^(_:\S+)\s+rdf:type\s+schema:InteractionCounter\s*;'
    r'\s*schema:interactionType\s+schema:(\S+)\s*;'
    r'\s*schema:userInteractionCount\s+"([^"]+)"\^\^xsd:integer\s*\.'
)

stats = (
    lines
    .filter(F.col("line").contains("rdf:type schema:InteractionCounter"))
    .select(
        F.regexp_extract("line", stat_pattern, 1).alias("stat_bnode"),
        F.regexp_extract("line", stat_pattern, 2).alias("interaction_type"),
        F.regexp_extract("line", stat_pattern, 3).alias("count_str"),
    )
    .filter(F.col("stat_bnode") != "")
    .withColumn("count", F.col("count_str").cast("int"))
)

like_stats = (
    stats
    .filter(F.col("interaction_type") == "LikeAction")
    .select(
        F.col("stat_bnode").alias("like_stat_bnode"),
        F.col("count").alias("like_count")
    )
)

share_stats = (
    stats
    .filter(F.col("interaction_type") == "ShareAction")
    .select(
        F.col("stat_bnode").alias("share_stat_bnode"),
        F.col("count").alias("share_count")
    )
)

tweets_with_likes = (
    tweets_with_sentiment
    .join(like_stats, tweets_with_sentiment.stat1_bnode == like_stats.like_stat_bnode, how="left")
    .drop("like_stat_bnode")
)

tweets_with_all_stats = (
    tweets_with_likes
    .join(share_stats, tweets_with_likes.stat2_bnode == share_stats.share_stat_bnode, how="left")
    .drop("share_stat_bnode")
)

daily_features = (
    tweets_with_all_stats
    .groupBy("date")
    .agg(
        F.countDistinct("tweet_bnode").alias("tweet_count"),
        F.avg("pos_intensity").alias("avg_pos_intensity"),
        F.avg("neg_intensity").alias("avg_neg_intensity"),
        F.avg("like_count").alias("avg_likes_per_tweet"),
        F.avg("share_count").alias("avg_shares_per_tweet"),
        F.sum("like_count").alias("total_likes"),
        F.sum("share_count").alias("total_shares"),
    )
    .orderBy("date")
)

out_dir = f"output/daily_features_ensemble_{path.removeprefix('datasets/month_').removesuffix('.n3')}"
(
    daily_features
    .coalesce(1)
    .write
    .option("header", "true")
    .mode("overwrite")
    .csv(out_dir)
)

spark.stop()
