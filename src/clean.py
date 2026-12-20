import os
os.environ["HADOOP_HOME"] = r"C:\hadoop"
os.environ["PATH"] += r";C:\hadoop\bin"
os.environ["SPARK_LOCAL_HOSTNAME"] = "localhost"

from pyspark.sql import SparkSession, functions as F
from pyspark.sql.types import (
    StructType, StructField, IntegerType, LongType, DoubleType,
    StringType, TimestampType, DateType,
)

spark = (
    SparkSession.builder
    .appName("card-fraud-clean")
    .master("local[*]")
    .config("spark.driver.host", "127.0.0.1")
    .config("spark.driver.bindAddress", "127.0.0.1")
    .config("spark.driver.memory", "4g")
    .config("spark.sql.shuffle.partitions", "16")
    .getOrCreate()
)

# Explicit schema: faster than inferSchema (no second pass) and no surprises
schema = StructType([
    StructField("_c0", IntegerType()),
    StructField("trans_date_trans_time", TimestampType()),
    StructField("cc_num", LongType()),
    StructField("merchant", StringType()),
    StructField("category", StringType()),
    StructField("amt", DoubleType()),
    StructField("first", StringType()),
    StructField("last", StringType()),
    StructField("gender", StringType()),
    StructField("street", StringType()),
    StructField("city", StringType()),
    StructField("state", StringType()),
    StructField("zip", IntegerType()),
    StructField("lat", DoubleType()),
    StructField("long", DoubleType()),
    StructField("city_pop", IntegerType()),
    StructField("job", StringType()),
    StructField("dob", DateType()),
    StructField("trans_num", StringType()),
    StructField("unix_time", LongType()),
    StructField("merch_lat", DoubleType()),
    StructField("merch_long", DoubleType()),
    StructField("is_fraud", IntegerType()),
])


def read(path, split):
    return (
        spark.read.csv(path, header=True, schema=schema, timestampFormat="yyyy-MM-dd HH:mm:ss")
        .withColumn("split", F.lit(split))
    )


raw = read("data/fraudTrain.csv", "train").unionByName(read("data/fraudTest.csv", "test"))

# 1. Tidy columns
df = (
    raw.drop("_c0")
    .withColumnRenamed("trans_date_trans_time", "txn_time")
    .withColumn("merchant", F.regexp_replace("merchant", "^fraud_", ""))
)

# 2. Count how many rows fail each rule BEFORE removing anything
rules = {
    "txn_time is missing":        F.col("txn_time").isNotNull(),
    "cc_num is missing":          F.col("cc_num").isNotNull(),
    "amt missing or <= 0":        F.col("amt") > 0,
    "is_fraud not 0 or 1":        F.col("is_fraud").isin(0, 1),
    "customer lat/long invalid":  F.col("lat").between(-90, 90) & F.col("long").between(-180, 180),
    "merchant lat/long invalid":  F.col("merch_lat").between(-90, 90) & F.col("merch_long").between(-180, 180),
}
fails = [F.sum((~F.coalesce(cond, F.lit(False))).cast("int")).alias(name) for name, cond in rules.items()]
total = df.count()
row = df.agg(*fails).collect()[0]
dup_rows = total - df.dropDuplicates(["trans_num"]).count()

print(f"\nTotal rows: {total:,}\n")
for name in rules:
    print(f"{name:28s} fails: {row[name]:>8,}")
print(f"{'duplicate trans_num':28s} fails: {dup_rows:>8,}\n")

# 3. Remove failing rows and duplicates
clean = df.dropDuplicates(["trans_num"])
for cond in rules.values():
    clean = clean.filter(F.coalesce(cond, F.lit(False)))


# 4. Features
def haversine_km(lat1, lon1, lat2, lon2):
    dlat = F.radians(lat2 - lat1)
    dlon = F.radians(lon2 - lon1)
    a = F.sin(dlat / 2) ** 2 + F.cos(F.radians(lat1)) * F.cos(F.radians(lat2)) * F.sin(dlon / 2) ** 2
    return 2 * 6371 * F.asin(F.sqrt(F.least(F.lit(1.0), a)))


clean = (
    clean
    .withColumn("txn_date", F.to_date("txn_time"))
    .withColumn("txn_hour", F.hour("txn_time"))
    .withColumn("txn_dow", F.dayofweek("txn_time"))          # 1 = Sunday
    .withColumn("txn_month", F.date_format("txn_time", "yyyy-MM"))
    .withColumn("is_night", ((F.col("txn_hour") >= 22) | (F.col("txn_hour") <= 3)).cast("int"))
    .withColumn("age", F.floor(F.months_between("txn_time", "dob") / 12).cast("int"))
    .withColumn("distance_km", F.round(haversine_km(F.col("lat"), F.col("long"),
                                                    F.col("merch_lat"), F.col("merch_long")), 2))
)

# 5. Save (partitioned by split so that I can either read train or test alone)
clean.write.mode("overwrite").partitionBy("split").parquet("output/clean_txns")

# 6. Quick summary
kept = spark.read.parquet("output/clean_txns")
print("Rows kept, fraud rate and time range by split:")
kept.groupBy("split").agg(
    F.count("*").alias("rows"),
    F.sum("is_fraud").alias("fraud_rows"),
    F.round(F.avg("is_fraud") * 100, 3).alias("fraud_pct"),
    F.min("txn_time").alias("first_txn"),
    F.max("txn_time").alias("last_txn"),
).show(truncate=False)

print("New features:")
kept.select("amt", "age", "distance_km").summary("min", "25%", "50%", "75%", "max").show()

spark.stop()