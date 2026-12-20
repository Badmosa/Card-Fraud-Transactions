import os
os.environ["HADOOP_HOME"] = r"C:\hadoop"
os.environ["PATH"] += r";C:\hadoop\bin"
os.environ["SPARK_LOCAL_HOSTNAME"] = "localhost"

from pyspark.sql import SparkSession, functions as F

spark = (
    SparkSession.builder
    .appName("card-check")
    .master("local[4]")
    .config("spark.driver.host", "127.0.0.1")
    .config("spark.driver.bindAddress", "127.0.0.1")
    .config("spark.driver.memory", "4g")
    .config("spark.sql.shuffle.partitions", "16")
    .getOrCreate()
)

df = spark.read.parquet("output/clean_txns").select("cc_num", "txn_time", "amt", "is_fraud", "split")

cards = (
    df.groupBy("cc_num")
    .agg(
        F.count("*").alias("txns"),
        F.sum("is_fraud").alias("fraud_txns"),
        F.countDistinct("split").alias("splits"),
        F.min("txn_time").alias("first_txn"),
        F.max("txn_time").alias("last_txn"),
        F.countDistinct(F.to_date("txn_time")).alias("active_days"),
        F.round(F.avg("amt"), 2).alias("avg_amt"),
    )
    .withColumn("fraud_share", F.col("fraud_txns") / F.col("txns"))
)

bucket = (
    F.when(F.col("fraud_share") == 0, "1) no fraud")
    .when(F.col("fraud_share") < 0.01, "2) under 1%")
    .when(F.col("fraud_share") < 0.05, "3) 1% to 5%")
    .when(F.col("fraud_share") < 1, "4) 5% to 99%")
    .otherwise("5) 100% fraud")
)

print("\n=== CARDS BY SHARE OF THEIR TRANSACTIONS THAT ARE FRAUD ===")
(
    cards.withColumn("bucket", bucket)
    .groupBy("bucket")
    .agg(
        F.count("*").alias("cards"),
        F.sum("txns").alias("txns"),
        F.sum("fraud_txns").alias("fraud_txns"),
        F.percentile_approx("txns", 0.5).alias("median_txns_per_card"),
    )
    .orderBy("bucket")
    .show(truncate=False)
)

only_fraud = cards.filter(F.col("fraud_share") == 1)
total_fraud = cards.agg(F.sum("fraud_txns")).first()[0]

print("=== THE 100%-FRAUD CARDS ===")
stats = only_fraud.agg(
    F.count("*").alias("cards"),
    F.sum("txns").alias("txns"),
    F.min("txns").alias("min_txns"),
    F.percentile_approx("txns", 0.5).alias("median_txns"),
    F.max("txns").alias("max_txns"),
    F.min("active_days").alias("min_active_days"),
    F.max("active_days").alias("max_active_days"),
    F.min("first_txn").alias("earliest_txn"),
    F.max("last_txn").alias("latest_txn"),
)
stats.show(truncate=False)
fraud_on_them = only_fraud.agg(F.sum("fraud_txns")).first()[0] or 0
print(f"Share of ALL fraud transactions that sit on these cards: {fraud_on_them / total_fraud:.1%}\n")

print("=== FIVE EXAMPLES ===")
only_fraud.orderBy(F.desc("txns")).select(
    "cc_num", "txns", "active_days", "first_txn", "last_txn", "avg_amt", "splits"
).show(5, truncate=False)

spark.stop()