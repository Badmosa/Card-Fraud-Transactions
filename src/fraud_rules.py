from pyspark.sql import functions as F

from common import OUTPUT, get_spark, report_rows

spark = get_spark("card-fraud-rules")

# Features were built with per-card windows over all transactions, so a test row
# uses only that card's earlier history, as a live system would.
f = spark.read.parquet(str(OUTPUT / "txn_features"))


def has(expr):
    """A null (e.g. no history yet) counts as 'rule not triggered'."""
    return F.coalesce(expr, F.lit(False))


night = has(F.col("is_night") == 1)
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

aggs = [F.count("*").alias("txns"), F.sum("is_fraud").alias("fraud"),
        F.sum(F.col("amt") * F.col("is_fraud")).alias("fraud_value")]
for i, cond in enumerate(rules.values()):
    aggs.append(F.sum(cond.cast("int")).alias(f"flagged_{i}"))
    aggs.append(F.sum((cond & (F.col("is_fraud") == 1)).cast("int")).alias(f"caught_{i}"))
    aggs.append(F.sum(F.when(cond, F.col("amt") * F.col("is_fraud")).otherwise(0)).alias(f"value_{i}"))

by_split = {r["split"]: r for r in f.groupBy("split").agg(*aggs).collect()}

for split in ("train", "test"):
    r = by_split[split]
    rows = []
    for i, name in enumerate(rules):
        flagged, caught = r[f"flagged_{i}"], r[f"caught_{i}"]
        precision = caught / flagged if flagged else 0
        recall = caught / r["fraud"]
        f1 = 2 * precision * recall / (precision + recall) if caught else 0
        rows.append((name, flagged, caught, f"{precision * 100:.1f}", f"{recall * 100:.1f}", f"{f1:.3f}",
                     f"{r[f'value_{i}'] / r['fraud_value'] * 100:.1f}", f"{flagged / r['txns'] * 100:.2f}"))
    report_rows(
        f"{split.upper()}: {r['txns']:,} transactions, {r['fraud']:,} fraud", f"rules_{split}",
        ["rule", "flagged", "caught", "precision_pct", "recall_pct", "f1", "fraud_value_caught_pct", "alert_rate_pct"],
        rows,
    )

spark.stop()
