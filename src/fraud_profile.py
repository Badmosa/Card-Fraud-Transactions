import os
os.environ["HADOOP_HOME"] = r"C:\hadoop"
os.environ["PATH"] += r";C:\hadoop\bin"
os.environ["SPARK_LOCAL_HOSTNAME"] = "localhost"

from pyspark.sql import SparkSession, functions as F
from pyspark.sql.window import Window

spark = (
    SparkSession.builder
    .appName("card-fraud-profile")
    .master("local[4]")
    .config("spark.driver.host", "127.0.0.1")
    .config("spark.driver.bindAddress", "127.0.0.1")
    .config("spark.driver.memory", "4g")
    .config("spark.sql.shuffle.partitions", "16")
    .getOrCreate()
)

df = spark.read.parquet("output/clean_txns").select(
    "trans_num", "cc_num", "txn_time", "unix_time", "amt", "category", "merchant",
    "merch_lat", "merch_long", "is_fraud", "split", "txn_hour", "is_night", "age", "distance_km",
)


def haversine_km(lat1, lon1, lat2, lon2):
    dlat = F.radians(lat2 - lat1)
    dlon = F.radians(lon2 - lon1)
    a = F.sin(dlat / 2) ** 2 + F.cos(F.radians(lat1)) * F.cos(F.radians(lat2)) * F.sin(dlon / 2) ** 2
    return 2 * 6371 * F.asin(F.sqrt(F.least(F.lit(1.0), a)))


# Windows are per card and only look at PRIOR transactions (never the current one or the future),
# so features for a test row use history from train, as a live system would.
w_card = Window.partitionBy("cc_num").orderBy("txn_time", "trans_num")
w_prior = w_card.rowsBetween(Window.unboundedPreceding, -1)
w_1h = Window.partitionBy("cc_num").orderBy("unix_time").rangeBetween(-3600, -1)
w_24h = Window.partitionBy("cc_num").orderBy("unix_time").rangeBetween(-86400, -1)

feat = (
    df
    .withColumn("card_txn_number", F.row_number().over(w_card))
    .withColumn("secs_since_prev", F.col("unix_time") - F.lag("unix_time").over(w_card))
    .withColumn("prev_merch_lat", F.lag("merch_lat").over(w_card))
    .withColumn("prev_merch_long", F.lag("merch_long").over(w_card))
    .withColumn(
        "travel_km",
        F.when(F.col("prev_merch_lat").isNotNull(),
               haversine_km(F.col("prev_merch_lat"), F.col("prev_merch_long"),
                            F.col("merch_lat"), F.col("merch_long"))),
    )
    .withColumn("speed_kmh", F.try_divide(F.col("travel_km"), F.col("secs_since_prev") / 3600))
    .withColumn("txn_count_1h", F.count("*").over(w_1h))
    .withColumn("txn_count_24h", F.count("*").over(w_24h))
    .withColumn("amt_sum_24h", F.coalesce(F.sum("amt").over(w_24h), F.lit(0.0)))
    .withColumn("card_avg_amt", F.avg("amt").over(w_prior))
    .withColumn("card_std_amt", F.stddev("amt").over(w_prior))
    .withColumn("amt_ratio", F.try_divide(F.col("amt"), F.col("card_avg_amt")))
    .withColumn("amt_zscore", F.try_divide(F.col("amt") - F.col("card_avg_amt"), F.col("card_std_amt")))
    .drop("prev_merch_lat", "prev_merch_long")
)

feat.write.mode("overwrite").partitionBy("split").parquet("output/txn_features")

# ---------- Profile on TRAIN only ----------
f = spark.read.parquet("output/txn_features")
train = f.filter(F.col("split") == "train")


def fraud_rate_by(frame, key, by_rate=True):
    out = frame.groupBy(key).agg(
        F.count("*").alias("txns"),
        F.sum("is_fraud").alias("fraud_txns"),
        F.round(F.avg("is_fraud") * 100, 2).alias("fraud_pct"),
    )
    return out.orderBy(F.desc("fraud_pct")) if by_rate else out.orderBy(key)


band = (
    F.when(F.col("amt") < 10, "1) under 10")
    .when(F.col("amt") < 50, "2) 10 to 50")
    .when(F.col("amt") < 100, "3) 50 to 100")
    .when(F.col("amt") < 250, "4) 100 to 250")
    .when(F.col("amt") < 500, "5) 250 to 500")
    .when(F.col("amt") < 1000, "6) 500 to 1000")
    .otherwise("7) 1000 and over")
)

print("\n=== FRAUD RATE BY CATEGORY (train) ===")
fraud_rate_by(train, "category").show(20, truncate=False)

print("=== FRAUD RATE BY HOUR (train, highest first) ===")
fraud_rate_by(train, "txn_hour").show(24)

print("=== FRAUD RATE BY AMOUNT BAND (train) ===")
fraud_rate_by(train.withColumn("amt_band", band), "amt_band", by_rate=False).show(truncate=False)

print("=== MEDIAN OF EACH FEATURE: FRAUD (1) vs NORMAL (0), cards with 10+ transactions (train) ===")
cols = ["amt", "secs_since_prev", "txn_count_1h", "txn_count_24h", "amt_sum_24h",
        "amt_ratio", "amt_zscore", "speed_kmh", "distance_km", "age"]
(
    train.filter(F.col("card_txn_number") >= 10)
    .groupBy("is_fraud")
    .agg(F.count("*").alias("txns"),
         *[F.round(F.percentile_approx(c, 0.5), 2).alias(f"median_{c}") for c in cols])
    .orderBy("is_fraud")
    .show(truncate=False, vertical=True)
)

spark.stop()