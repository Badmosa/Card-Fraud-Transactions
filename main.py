from pyspark.sql import functions as F

from src.common import DATA, get_spark, report

spark = get_spark("card-fraud")

train = spark.read.csv(str(DATA / "fraudTrain.csv"), header=True, inferSchema=True).withColumn("split", F.lit("train"))
test = spark.read.csv(str(DATA / "fraudTest.csv"), header=True, inferSchema=True).withColumn("split", F.lit("test"))
df = train.unionByName(test)

df.printSchema()
df.show(5, truncate=False, vertical=True)

report("ROWS AND FRAUD RATE BY SPLIT", "main_splits", df.groupBy("split").agg(
    F.count("*").alias("rows"),
    F.sum("is_fraud").alias("fraud_rows"),
    F.round(F.avg("is_fraud") * 100, 3).alias("fraud_pct"),
).orderBy(F.desc("split")))

report("CARDS, MERCHANTS AND DATE RANGE", "main_overview", df.agg(
    F.countDistinct("cc_num").alias("cards"),
    F.countDistinct("merchant").alias("merchants"),
    F.min("trans_date_trans_time").cast("string").alias("first_txn"),
    F.max("trans_date_trans_time").cast("string").alias("last_txn"),
))

spark.stop()
