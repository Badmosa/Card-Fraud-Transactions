from pyspark.sql import functions as F
from pyspark.sql.window import Window

from common import OUTPUT, get_spark, haversine_km, report

spark = get_spark("card-fraud-profile")

df = spark.read.parquet(str(OUTPUT / "clean_txns")).select(
    "trans_num", "cc_num", "txn_time", "unix_time", "amt", "category", "merchant",
    "merch_lat", "merch_long", "is_fraud", "split", "txn_hour", "is_night", "age", "distance_km",
)

# Windows are per card and only look at PRIOR transactions (never the current one or the future),
# so features for a test row use history from train, as a live system would.
#
# Everything here runs on unix_time. txn_time is the same clock moved forward about seven years, and
# because leap days do not line up, 2019-02-28 holds two original days mixed together. Ordering by
# txn_time while measuring gaps in unix_time gave negative gaps. txn_time is only used for calendar
# features (hour, weekday, month).
MAX_SPEED_KMH = 1000    # about airliner speed; gaps of a few seconds otherwise give absurd values

w_card = Window.partitionBy("cc_num").orderBy("unix_time", "trans_num")
w_prior = w_card.rowsBetween(Window.unboundedPreceding, -1)
w_1h = Window.partitionBy("cc_num").orderBy("unix_time").rangeBetween(-3600, -1)
w_24h = Window.partitionBy("cc_num").orderBy("unix_time").rangeBetween(-86400, -1)

feat = (
    df
    .withColumn("card_txn_number", F.row_number().over(w_card))
    .withColumn("secs_since_prev", F.col("unix_time") - F.lag("unix_time").over(w_card))
    .withColumn("prev_merch_lat", F.lag("merch_lat").over(w_card))
    .withColumn("prev_merch_long", F.lag("merch_long").over(w_card))
    .withColumn(
        "travel_km",
        F.when(F.col("prev_merch_lat").isNotNull(),
               haversine_km(F.col("prev_merch_lat"), F.col("prev_merch_long"),
                            F.col("merch_lat"), F.col("merch_long"))),
    )
    # null when there is no previous transaction or it was in the same second
    .withColumn("speed_kmh", F.try_divide(F.col("travel_km"), F.col("secs_since_prev") / 3600))
    .withColumn("speed_kmh", F.when(F.col("speed_kmh").isNotNull(),
                                    F.least(F.col("speed_kmh"), F.lit(float(MAX_SPEED_KMH)))))
    .withColumn("txn_count_1h", F.count("*").over(w_1h))
    .withColumn("txn_count_24h", F.count("*").over(w_24h))
    .withColumn("amt_sum_24h", F.coalesce(F.sum("amt").over(w_24h), F.lit(0.0)))
    .withColumn("card_avg_amt", F.avg("amt").over(w_prior))
    .withColumn("card_std_amt", F.stddev("amt").over(w_prior))
    .withColumn("amt_ratio", F.try_divide(F.col("amt"), F.col("card_avg_amt")))
    .withColumn("amt_zscore", F.try_divide(F.col("amt") - F.col("card_avg_amt"), F.col("card_std_amt")))
    .drop("prev_merch_lat", "prev_merch_long")
)

feat.write.mode("overwrite").partitionBy("split").parquet(str(OUTPUT / "txn_features"))

negative_gaps = spark.read.parquet(str(OUTPUT / "txn_features")).filter(F.col("secs_since_prev") < 0).count()
if negative_gaps:
    raise ValueError(f"{negative_gaps} rows have a negative secs_since_prev: ordering and gaps use different clocks")

# ---------- Profile on TRAIN only ----------
f = spark.read.parquet(str(OUTPUT / "txn_features"))
train = f.filter(F.col("split") == "train")


def fraud_rate_by(frame, key, by_rate=True):
    out = frame.groupBy(key).agg(
        F.count("*").alias("txns"),
        F.sum("is_fraud").alias("fraud_txns"),
        F.round(F.avg("is_fraud") * 100, 2).alias("fraud_pct"),
    )
    return out.orderBy(F.desc("fraud_pct")) if by_rate else out.orderBy(key)


band = (
    F.when(F.col("amt") < 10, "1) under 10")
    .when(F.col("amt") < 50, "2) 10 to 50")
    .when(F.col("amt") < 100, "3) 50 to 100")
    .when(F.col("amt") < 250, "4) 100 to 250")
    .when(F.col("amt") < 500, "5) 250 to 500")
    .when(F.col("amt") < 1000, "6) 500 to 1000")
    .otherwise("7) 1000 and over")
)

report("FRAUD RATE BY CATEGORY (train)", "profile_category", fraud_rate_by(train, "category"))
report("FRAUD RATE BY HOUR (train)", "profile_hour", fraud_rate_by(train, "txn_hour", by_rate=False))
report("FRAUD RATE BY AMOUNT BAND (train)", "profile_amount",
       fraud_rate_by(train.withColumn("amt_band", band), "amt_band", by_rate=False))

cols = ["amt", "secs_since_prev", "txn_count_1h", "txn_count_24h", "amt_sum_24h",
        "amt_ratio", "amt_zscore", "speed_kmh", "distance_km", "age"]
report(
    "MEDIAN OF EACH FEATURE: FRAUD (1) vs NORMAL (0), from each card's 10th transaction on (train)",
    "profile_medians",
    train.filter(F.col("card_txn_number") >= 10)
    .groupBy("is_fraud")
    .agg(F.count("*").alias("txns"), *[F.round(F.percentile_approx(c, 0.5), 2).alias(c) for c in cols])
    .orderBy("is_fraud"),
)

spark.stop()
