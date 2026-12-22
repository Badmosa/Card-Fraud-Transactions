import numpy as np
from pyspark.sql import functions as F
from pyspark.ml.feature import VectorAssembler, StandardScaler
from pyspark.ml.clustering import KMeans
from pyspark.ml.evaluation import ClusteringEvaluator

from common import OUTPUT, get_spark, report, report_rows

spark = get_spark("card-fraud-segmentation")

df = spark.read.parquet(str(OUTPUT / "clean_txns")).select(
    "cc_num", "txn_time", "txn_month", "amt", "category", "txn_dow",
    "is_night", "is_fraud", "age", "city_pop",
)

# One row per card
cust = (
    df.groupBy("cc_num")
    .agg(
        F.count("*").alias("txns"),
        F.countDistinct("txn_month").alias("active_months"),
        F.countDistinct(F.to_date("txn_time")).alias("active_days"),
        F.sum("amt").alias("total_spend"),
        F.avg("amt").alias("avg_ticket"),
        F.avg(F.col("category").endswith("_net").cast("int")).alias("online_share"),
        F.avg("is_night").alias("night_share"),
        F.avg(F.col("txn_dow").isin(1, 7).cast("int")).alias("weekend_share"),
        F.avg((F.col("amt") >= 250).cast("int")).alias("big_ticket_share"),
        F.max("age").alias("age"),
        F.first("city_pop").alias("city_pop"),
        F.sum("is_fraud").alias("fraud_txns"),
    )
    .withColumn("txns_per_month", F.col("txns") / F.col("active_months"))
    .withColumn("spend_per_month", F.col("total_spend") / F.col("active_months"))
    .withColumn("log_avg_ticket", F.log1p("avg_ticket"))
    .withColumn("log_city_pop", F.log1p("city_pop"))
)

# Cards that exist for 2 days or fewer are not customers (no fraud label used here)
regular = cust.filter(F.col("active_days") > 2)

report("SHORT-LIVED (active on 2 days or fewer) VS REGULAR CARDS", "short_lived_vs_regular", (
    cust.withColumn("group", F.when(F.col("active_days") <= 2, "short-lived").otherwise("regular"))
    .groupBy("group")
    .agg(
        F.count("*").alias("cards"),
        F.sum("txns").alias("txns"),
        F.sum("fraud_txns").alias("fraud_txns"),
        F.sum((F.col("fraud_txns") == F.col("txns")).cast("int")).alias("fraud_only_cards"),
        F.min("active_days").alias("min_active_days"),
        F.max("active_days").alias("max_active_days"),
    )
    .orderBy(F.desc("group"))
))

features = ["txns_per_month", "log_avg_ticket", "online_share", "night_share",
            "weekend_share", "big_ticket_share", "age", "log_city_pop"]

assembled = VectorAssembler(inputCols=features, outputCol="raw").transform(regular)
scaled = (
    StandardScaler(inputCol="raw", outputCol="features", withMean=True, withStd=True)
    .fit(assembled).transform(assembled)
    .coalesce(1).sortWithinPartitions("cc_num").cache()    # fixed row order, so a seed always gives the same result
)

points = np.array([r["features"].toArray() for r in scaled.select("features").collect()])
distances = np.sqrt(((points[:, None, :] - points[None, :, :]) ** 2).sum(axis=2))


def silhouette(labels):
    """Standard silhouette. Spark's evaluator uses squared distances, which gives higher scores."""
    ids = np.unique(labels)
    sizes = np.array([(labels == c).sum() for c in ids])
    sums = np.stack([distances[:, labels == c].sum(axis=1) for c in ids], axis=1)
    rows, own = np.arange(len(labels)), np.searchsorted(ids, labels)
    a = sums[rows, own] / np.maximum(sizes[own] - 1, 1)
    means = sums / sizes
    means[rows, own] = np.inf
    b = means.min(axis=1)
    return float(np.where(sizes[own] > 1, (b - a) / np.maximum(a, b), 0).mean())


# K-means can stop at a poor solution that depends on its random start, so fit each k from many
# starts and keep the one with the lowest cost (sum of squared distances to the segment centres).
N_STARTS = 20
evaluator = ClusteringEvaluator(featuresCol="features", predictionCol="segment", metricName="silhouette")
models, scores, table = {}, {}, []
for k in range(2, 9):
    fits = [KMeans(k=k, seed=s, featuresCol="features", predictionCol="segment").fit(scaled) for s in range(N_STARTS)]
    costs = [m.summary.trainingCost for m in fits]
    models[k] = fits[int(np.argmin(costs))]
    pred = models[k].transform(scaled).cache()
    scores[k] = silhouette(np.array([r["segment"] for r in pred.select("segment").collect()]))
    near_best = sum(c <= min(costs) * 1.01 for c in costs)
    table.append((k, f"{scores[k]:.3f}", f"{evaluator.evaluate(pred):.3f}", f"{min(costs):.0f}", near_best, N_STARTS))
    pred.unpersist()

# k = 2 is reported, but the choice is among 3 to 8 so we get usable segments
best_k = max((k for k in scores if k >= 3), key=scores.get)
report_rows("SILHOUETTE SCORE BY NUMBER OF SEGMENTS (higher is better)", "silhouette",
            ["k", "silhouette", "silhouette_squared_distance", "cost", "starts_within_1pct_of_best", "starts", "chosen"],
            [(*row, "yes" if row[0] == best_k else "") for row in table])

# Number the segments from largest to smallest
raw = models[best_k].transform(scaled)
by_size = [r["segment"] for r in raw.groupBy("segment").count().orderBy(F.desc("count"), "segment").collect()]
renumber = F.create_map(*[F.lit(v) for old_new in ((old, new) for new, old in enumerate(by_size)) for v in old_new])
final = raw.withColumn("segment", renumber[F.col("segment")])
final.drop("raw", "features").write.mode("overwrite").parquet(str(OUTPUT / "customer_segments"))

# Describe each segment by the two features where its centre is furthest from the average card.
# Average ticket and big-ticket share say nearly the same thing, so only one of them is used per segment.
words = {
    "txns_per_month": ("few transactions", "many transactions"), "log_avg_ticket": ("small tickets", "large tickets"),
    "online_share": ("less online", "more online"), "night_share": ("less at night", "more at night"),
    "weekend_share": ("fewer weekends", "more weekends"), "big_ticket_share": ("few big tickets", "many big tickets"),
    "age": ("younger", "older"), "log_city_pop": ("small towns", "large cities"),
}
centres = models[best_k].clusterCenters()
descriptions = []
for new, old in enumerate(by_size):
    order = [features[i] for i in np.argsort(-np.abs(centres[old]))]
    ticket = [f for f in order if f in ("log_avg_ticket", "big_ticket_share")]
    top = [features.index(f) for f in order if f != ticket[1]][:2]
    descriptions.append((new, ", ".join(words[features[i]][int(centres[old][i] > 0)] for i in top)))
report_rows("SEGMENT DESCRIPTIONS", "segment_descriptions", ["segment", "description"], descriptions)

report(
    "SEGMENT PROFILES (regular cards)", "segment_profiles",
    final.groupBy("segment")
    .agg(
        F.count("*").alias("cards"),
        F.round(F.avg("txns_per_month"), 1).alias("txns_per_month"),
        F.round(F.avg("avg_ticket"), 2).alias("avg_ticket"),
        F.round(F.avg("spend_per_month"), 0).alias("spend_per_month"),
        F.round(F.avg("online_share") * 100, 1).alias("online_pct"),
        F.round(F.avg("night_share") * 100, 1).alias("night_pct"),
        F.round(F.avg("weekend_share") * 100, 1).alias("weekend_pct"),
        F.round(F.avg("big_ticket_share") * 100, 2).alias("big_ticket_pct"),
        F.round(F.avg("age"), 0).alias("avg_age"),
        F.round(F.avg("city_pop"), 0).alias("avg_city_pop"),
        F.round(F.sum("fraud_txns") / F.sum("txns") * 100, 2).alias("fraud_pct"),
    )
    .orderBy("segment"),
)

spark.stop()
