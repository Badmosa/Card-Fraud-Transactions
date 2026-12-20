import os
os.environ["HADOOP_HOME"] = r"C:\hadoop"
os.environ["PATH"] += r";C:\hadoop\bin"
os.environ["SPARK_LOCAL_HOSTNAME"] = "localhost"

from pyspark.sql import SparkSession, functions as F

spark = (
    SparkSession.builder
    .appName("card-fraud")
    .master("local[*]")
    .config("spark.driver.host", "127.0.0.1")
    .config("spark.driver.bindAddress", "127.0.0.1")
    .config("spark.driver.memory", "4g")
    .config("spark.sql.shuffle.partitions", "16")
    .getOrCreate()
)

train = spark.read.csv("data/fraudTrain.csv", header=True, inferSchema=True).withColumn("split", F.lit("train"))
test = spark.read.csv("data/fraudTest.csv", header=True, inferSchema=True).withColumn("split", F.lit("test"))
df = train.unionByName(test)

df.printSchema()
df.show(5, truncate=False, vertical=True)

print("Rows by split:")
df.groupBy("split").count().show()

print("Fraud rate by split:")
df.groupBy("split").agg(
    F.count("*").alias("rows"),
    F.sum("is_fraud").alias("fraud_rows"),
    F.round(F.avg("is_fraud") * 100, 3).alias("fraud_pct"),
).show()

print("Cards, merchants and date range:")
df.agg(
    F.countDistinct("cc_num").alias("cards"),
    F.countDistinct("merchant").alias("merchants"),
    F.min("trans_date_trans_time").alias("first_txn"),
    F.max("trans_date_trans_time").alias("last_txn"),
).show(truncate=False)

spark.stop()