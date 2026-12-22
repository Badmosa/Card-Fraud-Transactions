import os
os.environ["HADOOP_HOME"] = r"C:\hadoop"
os.environ["PATH"] += r";C:\hadoop\bin"
os.environ["SPARK_LOCAL_HOSTNAME"] = "localhost"

from pyspark.sql import SparkSession, functions as F

spark = (
    SparkSession.builder
    .appName("card-fraud-activity")
    .master("local[4]")
    .config("spark.driver.host", "127.0.0.1")
    .config("spark.driver.bindAddress", "127.0.0.1")
    .config("spark.driver.memory", "4g")
    .config("spark.sql.shuffle.partitions", "16")
    .getOrCreate()
)

txns = spark.read.parquet("output/clean_txns").select("cc_num", "txn_month", "amt", "is_fraud")
seg = spark.read.parquet("output/customer_segments").select("cc_num", "segment")

labels = [f"segment {i}" for i in range(5)] + ["burst cards"]
j = (
    txns.join(seg, "cc_num", "left")
    .withColumn(
        "grp",
        F.when(F.col("segment").isNull(), F.lit("burst cards"))
        .otherwise(F.concat(F.lit("segment "), F.col("segment").cast("string"))),
    )
)

# 1. Cohorts: regular cards by the month of their first transaction
print("\n=== REGULAR CARDS BY MONTH OF FIRST TRANSACTION ===")
(
    j.filter(F.col("segment").isNotNull())
    .groupBy("cc_num")
    .agg(F.min("txn_month").alias("first_month"), F.max("txn_month").alias("last_month"))
    .groupBy("first_month")
    .agg(
        F.count("*").alias("cards"),
        F.round(F.avg((F.col("last_month") == "2020-12").cast("int")) * 100, 1).alias("active_in_dec_2020_pct"),
    )
    .orderBy("first_month")
    .show(30)
)

# 2. Active cards per month by group
print("=== ACTIVE CARDS PER MONTH ===")
(
    j.groupBy("txn_month").pivot("grp", labels)
    .agg(F.countDistinct("cc_num"))
    .orderBy("txn_month")
    .show(24, truncate=False)
)

# 3. Average money spend per active card per month
print("=== AVERAGE SPEND PER ACTIVE CARD PER MONTH ($) ===")
(
    j.groupBy("txn_month").pivot("grp", labels)
    .agg(F.round(F.sum("amt") / F.countDistinct("cc_num"), 0))
    .orderBy("txn_month")
    .show(24, truncate=False)
)

# 4. Fraud by month, and how much of it comes from burst cards
print("=== FRAUD BY MONTH ===")
(
    j.groupBy("txn_month")
    .agg(
        F.count("*").alias("txns"),
        F.sum("is_fraud").alias("fraud_txns"),
        F.round(F.avg("is_fraud") * 100, 2).alias("fraud_pct"),
        F.sum(F.when(F.col("grp") == "burst cards", F.col("is_fraud")).otherwise(0)).alias("burst_card_fraud"),
    )
    .withColumn("burst_share_pct", F.round(F.col("burst_card_fraud") / F.col("fraud_txns") * 100, 1))
    .orderBy("txn_month")
    .show(24)
)

spark.stop()