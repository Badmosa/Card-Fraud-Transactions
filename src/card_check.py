from pyspark.sql import functions as F

from common import OUTPUT, get_spark, report

spark = get_spark("card-check")

df = spark.read.parquet(str(OUTPUT / "clean_txns")).select("cc_num", "txn_time", "amt", "is_fraud", "split")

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

report(
    "CARDS BY SHARE OF THEIR TRANSACTIONS THAT ARE FRAUD", "cards_by_fraud_share",
    cards.withColumn("bucket", bucket)
    .groupBy("bucket")
    .agg(
        F.count("*").alias("cards"),
        F.sum("txns").alias("txns"),
        F.sum("fraud_txns").alias("fraud_txns"),
        F.percentile_approx("txns", 0.5).alias("median_txns_per_card"),
    )
    .orderBy("bucket"),
)

only_fraud = cards.filter(F.col("fraud_share") == 1)
total_fraud = cards.agg(F.sum("fraud_txns")).first()[0]

stats = only_fraud.agg(
    F.count("*").alias("cards"),
    F.sum("txns").alias("txns"),
    F.min("txns").alias("min_txns"),
    F.percentile_approx("txns", 0.5).alias("median_txns"),
    F.max("txns").alias("max_txns"),
    F.min("active_days").alias("min_active_days"),
    F.max("active_days").alias("max_active_days"),
    F.min("first_txn").cast("string").alias("earliest_txn"),
    F.max("last_txn").cast("string").alias("latest_txn"),
    F.round(F.sum("fraud_txns") / total_fraud * 100, 1).alias("share_of_all_fraud_pct"),
)
report("THE 100%-FRAUD CARDS", "burst_cards", stats)

print("\n=== FIVE EXAMPLES ===")
only_fraud.orderBy(F.desc("txns")).select(
    "cc_num", "txns", "active_days", "first_txn", "last_txn", "avg_amt", "splits"
).show(5, truncate=False)

spark.stop()
