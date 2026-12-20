import os
os.environ["HADOOP_HOME"] = r"C:\hadoop"
os.environ["PATH"] += r";C:\hadoop\bin"
os.environ["SPARK_LOCAL_HOSTNAME"] = "localhost"

from pyspark.sql import SparkSession, functions as F

spark = (
    SparkSession.builder
    .appName("card-fraud-rules")
    .master("local[4]")
    .config("spark.driver.host", "127.0.0.1")
    .config("spark.driver.bindAddress", "127.0.0.1")
    .config("spark.driver.memory", "4g")
    .config("spark.sql.shuffle.partitions", "16")
    .getOrCreate()
)

# Features were built with per-card windows over all transactions, so a test row
# uses only that card's earlier history, as a live system would.
f = spark.read.parquet("output/txn_features")


def has(expr):
    """A null (e.g. no history yet) counts as 'rule not triggered'."""
    return F.coalesce(expr, F.lit(False))


night = has(F.col("txn_hour").isin(22, 23, 0, 1, 2, 3))
amt_high = has(F.col("amt") >= 250)
amt_spike = has(F.col("amt_ratio") >= 4)
online_cat = has(F.col("category").isin("shopping_net", "misc_net", "grocery_pos"))
spend_24h = has(F.col("amt_sum_24h") >= 1000)

score = (night.cast("int") + amt_high.cast("int") + amt_spike.cast("int")
         + online_cat.cast("int") + spend_24h.cast("int"))

rules = {
    "R1 amount >= 250":               amt_high,
    "R2 night (22:00 to 03:59)":      night,
    "R3 amount >= 4x card average":   amt_spike,
    "R4 online/grocery-pos category": online_cat,
    "R5 prior 24h spend >= 1000":     spend_24h,
    "R1 and R2 (high amount, night)": amt_high & night,
    "(R1 or R3) and R2":              (amt_high | amt_spike) & night,
    "score >= 2 (of R1 to R5)":       score >= 2,
    "score >= 3 (of R1 to R5)":       score >= 3,
}

aggs = [F.count("*").alias("txns"), F.sum("is_fraud").alias("fraud")]
for i, cond in enumerate(rules.values()):
    aggs.append(F.sum(cond.cast("int")).alias(f"flagged_{i}"))
    aggs.append(F.sum((cond & (F.col("is_fraud") == 1)).cast("int")).alias(f"caught_{i}"))

by_split = {r["split"]: r for r in f.groupBy("split").agg(*aggs).collect()}

for split in ("train", "test"):
    r = by_split[split]
    print(f"\n=== {split.upper()}: {r['txns']:,} transactions, {r['fraud']:,} fraud ===")
    print(f"{'rule':34s} {'flagged':>9s} {'caught':>7s} {'precision':>10s} {'recall':>8s} {'alert rate':>11s}")
    for i, name in enumerate(rules):
        flagged, caught = r[f"flagged_{i}"], r[f"caught_{i}"]
        precision = caught / flagged * 100 if flagged else 0
        recall = caught / r["fraud"] * 100
        alert = flagged / r["txns"] * 100
        print(f"{name:34s} {flagged:>9,} {caught:>7,} {precision:>9.1f}% {recall:>7.1f}% {alert:>10.2f}%")

spark.stop()