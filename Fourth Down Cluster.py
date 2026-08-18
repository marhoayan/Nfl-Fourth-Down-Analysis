#!/usr/bin/env python
# coding: utf-8

# In[1]:


import time
import sys

from pyspark.sql import SparkSession
from pyspark.sql.functions import (
    col, when, coalesce, lit,
    count, avg
)
from pyspark.sql.types import (
    StructType, StructField, StringType, IntegerType, FloatType, BooleanType
)
from pyspark import StorageLevel

from pyspark.ml.feature import VectorAssembler
from pyspark.ml.classification import LogisticRegression
from pyspark.ml.evaluation import MulticlassClassificationEvaluator

# NOTE: don't hardcode local master for cluster runs
spark = SparkSession.builder.appName("NFL_4thDown_Project").getOrCreate()


# In[3]:


csv_files = [
    "/storage/home/cxl6082/work/Project/play_by_play_2020.csv",
    "/storage/home/cxl6082/work/Project/play_by_play_2021.csv",
    "/storage/home/cxl6082/work/Project/play_by_play_2022.csv",
    "/storage/home/cxl6082/work/Project/play_by_play_2023.csv",
    "/storage/home/cxl6082/work/Project/play_by_play_2024.csv"
]

pbp_raw = spark.read.csv(csv_files, header=True, inferSchema=True)


# In[5]:


df_raw = (spark.read
    .option("header", True)
    .option("inferSchema", True)  
    .csv(csv_files))


# In[7]:


print("Full CSV loaded")
# df_raw.select("game_id","play_id").show(10, truncate=False)


# In[8]:


target_schema = StructType([
    StructField("game_id",            StringType(),  True),
    StructField("play_id",            IntegerType(), True),
    StructField("posteam",            StringType(),  True),
    StructField("defteam",            StringType(),  True),
    StructField("quarter",            IntegerType(), True),
    StructField("down",               IntegerType(), True),
    StructField("ydstogo",            IntegerType(), True),
    StructField("yardline_100",       FloatType(),   True),
    StructField("score_differential", IntegerType(), True),
    StructField("play_type",          StringType(),  True),
    StructField("yards_gained",       FloatType(),   True),
    StructField("epa",                FloatType(),   True),
    StructField("wp",                 FloatType(),   True),
    StructField("wpa",                FloatType(),   True),
    StructField("penalty",            BooleanType(), True),
    StructField("no_play",            BooleanType(), True),
    StructField("field_goal_result",  StringType(),  True),
    StructField("punt_inside_twenty", BooleanType(), True),
    StructField("qb_kneel",           BooleanType(), True),
    StructField("qb_spike",           BooleanType(), True),
])


# In[9]:


def cast_or_null(df, name, dtype):
    return (col(name).cast(dtype).alias(name)) if (name in df.columns) else (lit(None).cast(dtype).alias(name))


# In[10]:


trimmed_cols = [cast_or_null(df_raw, f.name, f.dataType) for f in target_schema.fields]
# Include qtr column if it exists, so we can use it later to populate quarter
if "qtr" in df_raw.columns:
    trimmed_cols.append(col("qtr").alias("qtr"))
pbp = df_raw.select(*trimmed_cols)


# In[11]:


from pyspark.sql.types import IntegerType

# overwrite the null quarter with the real qtr column
if "qtr" in pbp.columns:
    pbp = pbp.withColumn("quarter", col("qtr").cast(IntegerType()))
    pbp = pbp.drop("qtr")


# In[12]:


print("Trimmed & cast to target schema")
pbp.printSchema()
# pbp.show(5)


# In[13]:


pbp_4th = (
    pbp
    .filter(col("down") == 4)
    .filter(~coalesce(col("penalty"),  lit(False)))
    .filter(~coalesce(col("no_play"),  lit(False)))
    .filter(~coalesce(col("qb_kneel"), lit(False)))
    .filter(~coalesce(col("qb_spike"), lit(False)))
    .filter(col("play_type").isin("run","pass","punt","field_goal"))
)


# In[14]:


pbp_4th = pbp_4th.withColumn(
    "decision",
    when(col("play_type").isin("run","pass"), lit("go"))
    .when(col("play_type") == "punt", lit("punt"))
    .when(col("play_type") == "field_goal", lit("fg"))
    .otherwise(lit("other"))
)


# In[15]:


pbp_4th = pbp_4th.withColumn(
    "success",
    when(
        (col("decision") == "go") & (col("yards_gained") >= col("ydstogo")), 1.0
    ).when(
        (col("decision") == "fg") & (col("field_goal_result") == "made"), 1.0
    ).when(
        (col("decision") == "punt") & (col("punt_inside_twenty") == True), 1.0
    ).otherwise(0.0)
)


# In[16]:


keep = [
    "game_id","play_id","quarter","down","ydstogo","yardline_100",
    "posteam","defteam","score_differential",
    "play_type","yards_gained","epa","wp","wpa","decision",
    "field_goal_result","punt_inside_twenty","success"
]


# In[17]:


pbp_4th = pbp_4th.select(*keep)


# In[18]:


out_path = "/storage/home/cxl6082/work/Project/PBP_2020_2024_4th.parquet"
pbp_4th.write.mode("overwrite").parquet(out_path)


# In[19]:


print("Saved:", out_path)
print("Total 4th-down plays:", pbp_4th.count())
# pbp_4th.groupBy("decision").count().orderBy("count", ascending=False).show()


# In[20]:


# 1) Drop rows missing critical analytics fields
pbp_4th = pbp_4th.dropna(
    subset=["ydstogo", "yardline_100", "epa", "wp", "wpa"]
)


# In[21]:


# 2) Standardize play_type (lowercase)
pbp_4th = pbp_4th.withColumn("play_type", col("play_type").cast(StringType()))
pbp_4th = pbp_4th.withColumn("play_type", col("play_type").alias("play_type"))


# In[22]:


# 3) Remove invalid or impossible values
pbp_4th = pbp_4th.filter(col("ydstogo") > 0)
pbp_4th = pbp_4th.filter(col("yardline_100") >= 0)
pbp_4th = pbp_4th.filter(col("yardline_100") <= 100)


# In[23]:


pbp_4th = pbp_4th.fillna({"decision": "other"})


# In[24]:


pbp_4th = pbp_4th.dropna(subset=["play_id"])


# In[25]:


print("Additional Week 2 cleaning completed.")
print("Rows remaining:", pbp_4th.count())


# In[26]:


pbp_4th = pbp_4th.withColumn(
    "distance_bucket",
    when(col("ydstogo") <= 2, "0-2")
    .when(col("ydstogo") <= 5, "3-5")
    .when(col("ydstogo") <= 10, "6-10")
    .otherwise("11+")
)


# In[27]:


# Field position bucket based on yardline_100
pbp_4th = pbp_4th.withColumn(
    "field_position_bucket",
    when(col("yardline_100") <= 40, "own_territory")      # far from opponent endzone
    .when(col("yardline_100") <= 60, "midfield")          # around midfield
    .when(col("yardline_100") <= 80, "long_fg_range")     # possible but long FG
    .otherwise("red_zone")                                # close to endzone
)


# In[28]:


# Score differential bucket
pbp_4th = pbp_4th.withColumn(
    "score_bucket",
    when(col("score_differential") <= -8, "trailing_big")
    .when(col("score_differential") < 0, "trailing_close")
    .when(col("score_differential") == 0, "tied")
    .when(col("score_differential") <= 7, "ahead_close")
    .otherwise("ahead_big")
)


# In[29]:


# Persist because we reuse pbp_4th a lot
pbp_4th = pbp_4th.persist(StorageLevel.MEMORY_AND_DISK)


# In[30]:


print("\n=== Decision Counts (4th down) ===")
# pbp_4th.groupBy("decision").count().orderBy("count", ascending=False).show(truncate=False)


# In[31]:


print("\n=== Success rate & WPA/EPA by decision ===")
'''pbp_4th.groupBy("decision").agg(
    count("*").alias("n"),
    avg("success").alias("success_rate"),
    avg("wpa").alias("avg_wpa"),
    avg("epa").alias("avg_epa")
).orderBy("decision").show(truncate=False)
'''


# In[32]:


print("\n=== Go vs Punt vs FG by distance bucket ===")
'''
pbp_4th.groupBy("distance_bucket", "decision").agg(
    count("*").alias("n"),
    avg("success").alias("success_rate")
).orderBy("distance_bucket", "decision").show(truncate=False)
'''


# In[33]:


print("\n=== Decisions by field position bucket ===")
'''
pbp_4th.groupBy("field_position_bucket", "decision").agg(
    count("*").alias("n"),
    avg("success").alias("success_rate")
).orderBy("field_position_bucket", "decision").show(truncate=False)
'''


# In[34]:


print("\n=== Decisions by score bucket ===")
pbp_4th.groupBy("score_bucket", "decision").agg(
    count("*").alias("n"),
    avg("success").alias("success_rate")
).orderBy("score_bucket", "decision").show(truncate=False)


# In[35]:


# Label: 1.0 if decision == 'go', else 0.0
pbp_ml = pbp_4th.withColumn(
    "label",
    when(col("decision") == "go", 1.0).otherwise(0.0)
)


# In[36]:


# Features for the model
feature_cols = ["yardline_100", "ydstogo", "score_differential", "quarter"]

assembler = VectorAssembler(
    inputCols=feature_cols,
    outputCol="features"
)


# In[37]:


pbp_ml = assembler.transform(pbp_ml).select("features", "label")


# In[38]:


# Drop rows missing features or label (should be rare after cleaning)
pbp_ml = pbp_ml.dropna(subset=["features", "label"])


# In[39]:


# Train/test split
train_df, test_df = pbp_ml.randomSplit([0.7, 0.3], seed=42)


# In[40]:


# Logistic Regression
lr = LogisticRegression(
    featuresCol="features",
    labelCol="label",
    maxIter=50,
    regParam=0.0,
    elasticNetParam=0.0
)


# In[41]:


lr_model = lr.fit(train_df)
predictions = lr_model.transform(test_df)


# In[42]:


# Evaluate accuracy
evaluator = MulticlassClassificationEvaluator(
    labelCol="label",
    predictionCol="prediction",
    metricName="accuracy"
)


# In[43]:


accuracy = evaluator.evaluate(predictions)
print(f"Test Accuracy (GO vs not-GO): {accuracy:.3f}")


# In[45]:


# Safe extraction of numPartitions whether running in Jupyter or spark-submit
num_parts = 32  # default

if len(sys.argv) > 1:
    try:
        # Try converting the argument to an integer
        num_parts = int(sys.argv[1])
    except ValueError:
        # Jupyter passes things like "-f <path>" → ignore and keep default
        num_parts = 32

print(f"\n=== Scaling Experiment for numPartitions={num_parts} ===")

# --- Scaling experiment: one partition setting per run ---

t0 = time.time()
scaled_pbp = pbp_4th.repartition(num_parts).persist(StorageLevel.MEMORY_AND_DISK)

# Force materialization so repartitioning actually happens
row_count = scaled_pbp.count()
t1 = time.time()

# Recreate label + features on this repartitioned DataFrame
scaled_ml = scaled_pbp.withColumn(
    "label",
    when(col("decision") == "go", 1.0).otherwise(0.0)
)

scaled_ml = assembler.transform(scaled_ml).select("features", "label")

train_s, test_s = scaled_ml.randomSplit([0.7, 0.3], seed=42)

# Train Logistic Regression
t2 = time.time()
model_s = lr.fit(train_s)
t3 = time.time()

# Evaluate
preds_s = model_s.transform(test_s)
acc_s = evaluator.evaluate(preds_s)
t4 = time.time()

print(
    f"rows={row_count} | numPartitions={num_parts} | "
    f"count_time={t1 - t0:.2f}s | train_time={t3 - t2:.2f}s | "
    f"eval_time={t4 - t3:.2f}s | accuracy={acc_s:.4f}"
)

scaled_pbp.unpersist()

# --- End scaling experiment ---

# Optional: print baseline model coefficients for interpretation
print("Logistic Regression coefficients (yardline_100, ydstogo, score_differential, quarter):")
print(list(lr_model.coefficients))
print("Intercept:", lr_model.intercept)


# In[46]:


# Optional: print model coefficients for interpretation
print("Logistic Regression coefficients (yardline_100, ydstogo, score_differential, quarter):")
print(list(lr_model.coefficients))
print("Intercept:", lr_model.intercept)


# In[48]:


# Save cleaned 4th-down dataframe
out_pbp_path = "/storage/home/cxl6082/work/Project/PBP_2020_2024_4th_clean.parquet"
pbp_4th.write.mode("overwrite").parquet(out_pbp_path)
print("Saved cleaned 4th-down data to:", out_pbp_path)


# In[49]:


# Save ML predictions (optional, can be large)
out_pred_path = "/storage/home/cxl6082/work/Project/GO_model_predictions.parquet"
predictions.write.mode("overwrite").parquet(out_pred_path)
print("Saved model predictions to:", out_pred_path)


# In[50]:


pbp_4th.unpersist()


# In[51]:


spark.stop()
print("Spark session stopped. Project pipeline complete.")


# In[ ]:




