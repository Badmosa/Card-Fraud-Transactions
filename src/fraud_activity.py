from pyspark.sql import functions as F

from common import OUTPUT, get_spark, report

spark = get_spark("card-fraud-activity")

txns = spark.read.parquet(str(OUTPUT / "clean_txns")).select("cc_num", "txn_month", "amt", "is_fraud")
seg = spark.read.parquet(str(OUTPUT / "customer_segments")).select("cc_num", "segment")

# Read the segments from the data, so a different k never drops a group from the tables
segments = [r["segment"] for r in seg.select("segment").distinct().orderBy("segment").collect()]
labels = [f"segment {i}" for i in segments] + ["burst cards"]
j = (
    txns.join(seg, "cc_num", "left")
    .withColumn(
        "grp",
        F.when(F.col("segment").isNull(), F.lit("burst cards"))
        .otherwise(F.concat(F.lit("segment "), F.col("segment").cast("string"))),
    )
)

# 1. Cohorts: regular cards by the month of their first transaction
report(
    "REGULAR CARDS BY MONTH OF FIRST TRANSACTION", "activity_cohorts",
    j.filter(F.col("segment").isNotNull())
    .groupBy("cc_num")
    .agg(F.min("txn_month").alias("first_month"), F.max("txn_month").alias("last_month"))
    .groupBy("first_month")
    .agg(
        F.count("*").alias("cards"),
        F.round(F.avg((F.col("last_month") == "2020-12").cast("int")) * 100, 1).alias("active_in_dec_2020_pct"),
    )
    .orderBy("first_month"),
)

# 2. Active cards per month by group
report(
    "ACTIVE CARDS PER MONTH", "activity_active",
    j.groupBy("txn_month").pivot("grp", labels)
    .agg(F.countDistinct("cc_num"))
    .orderBy("txn_month"),
)

# 3. Average spend per active card per month ($)
report(
    "AVERAGE SPEND PER ACTIVE CARD PER MONTH ($)", "activity_spend",
    j.groupBy("txn_month").pivot("grp", labels)
    .agg(F.round(F.sum("amt") / F.countDistinct("cc_num"), 0))
    .orderBy("txn_month"),
)

# 4. Fraud by month, and how much of it comes from burst cards
report(
    "FRAUD BY MONTH", "activity_fraud",
    j.groupBy("txn_month")
    .agg(
        F.count("*").alias("txns"),
        F.sum("is_fraud").alias("fraud_txns"),
        F.round(F.avg("is_fraud") * 100, 2).alias("fraud_pct"),
        F.sum(F.when(F.col("grp") == "burst cards", F.col("is_fraud")).otherwise(0)).alias("burst_card_fraud"),
    )
    .withColumn("burst_share_pct", F.round(F.col("burst_card_fraud") / F.col("fraud_txns") * 100, 1))
    .orderBy("txn_month"),
)

spark.stop()
