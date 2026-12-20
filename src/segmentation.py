import os
os.environ["HADOOP_HOME"] = r"C:\hadoop"
os.environ["PATH"] += r";C:\hadoop\bin"
os.environ["SPARK_LOCAL_HOSTNAME"] = "localhost"

from pyspark.sql import SparkSession, functions as F
from pyspark.ml.feature import VectorAssembler, StandardScaler
from pyspark.ml.clustering import KMeans
from pyspark.ml.evaluation import ClusteringEvaluator

spark = (
    SparkSession.builder
    .appName("card-fraud-segmentation")
    .master("local[4]")
    .config("spark.driver.host", "127.0.0.1")
    .config("spark.driver.bindAddress", "127.0.0.1")
    .config("spark.driver.memory", "4g")
    .config("spark.sql.shuffle.partitions", "16")
    .getOrCreate()
)

df = spark.read.parquet("output/clean_txns").select(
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
short_lived = cust.filter(F.col("active_days") <= 2)
regular = cust.filter(F.col("active_days") > 2)

print("\n=== SHORT-LIVED CARDS (active on 2 days or fewer) ===")
short_lived.agg(
    F.count("*").alias("cards"),
    F.sum("txns").alias("txns"),
    F.sum("fraud_txns").alias("fraud_txns"),
    F.sum((F.col("fraud_txns") == F.col("txns")).cast("int")).alias("fraud_only_cards"),
).show()

print("=== REGULAR CARDS ===")
regular.agg(
    F.count("*").alias("cards"),
    F.sum("txns").alias("txns"),
    F.sum("fraud_txns").alias("fraud_txns"),
    F.round(F.min("active_days"), 0).alias("min_active_days"),
).show()

features = ["txns_per_month", "log_avg_ticket", "online_share", "night_share",
            "weekend_share", "big_ticket_share", "age", "log_city_pop"]

assembled = VectorAssembler(inputCols=features, outputCol="raw").transform(regular)
scaled = (
    StandardScaler(inputCol="raw", outputCol="features", withMean=True, withStd=True)
    .fit(assembled).transform(assembled).cache()
)

# Report silhouette for k = 2 to 6, but choose among k = 3 to 6 so we get usable segments
evaluator = ClusteringEvaluator(featuresCol="features", predictionCol="segment", metricName="silhouette")
scores = {}
print("=== SILHOUETTE SCORE BY NUMBER OF SEGMENTS (higher is better) ===")
for k in range(2, 7):
    model = KMeans(k=k, seed=42, featuresCol="features", predictionCol="segment").fit(scaled)
    scores[k] = evaluator.evaluate(model.transform(scaled))
    print(f"k = {k}: {scores[k]:.3f}")

best_k = max((k for k in scores if k >= 3), key=scores.get)
print(f"\nChosen k (best silhouette among 3 to 6): {best_k}")

final = KMeans(k=best_k, seed=42, featuresCol="features", predictionCol="segment").fit(scaled).transform(scaled)
final.drop("raw", "features").write.mode("overwrite").parquet("output/customer_segments")

print("\n=== SEGMENT PROFILES (regular cards) ===")
(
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
    .orderBy("segment")
    .show(truncate=False)
)

spark.stop()