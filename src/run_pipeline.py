import json
import os
import platform
import time
from pathlib import Path

import pandas as pd
from pyspark.ml import Pipeline
from pyspark.ml.classification import (
    DecisionTreeClassifier,
    GBTClassifier,
    LogisticRegression,
    RandomForestClassifier,
)
from pyspark.ml.evaluation import (
    BinaryClassificationEvaluator,
    MulticlassClassificationEvaluator,
)
from pyspark.ml.feature import (
    HashingTF,
    IDF,
    OneHotEncoder,
    StandardScaler,
    StopWordsRemover,
    StringIndexer,
    Tokenizer,
    VectorAssembler,
)
from pyspark.ml.tuning import CrossValidator, ParamGridBuilder
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import DoubleType, IntegerType, StringType, StructField, StructType


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_CANDIDATES = [
    BASE_DIR / "data" / "raw" / "Hotel_Reviews.csv",
    Path("/tmp/hotel_data/Hotel_Reviews.csv"),
]
PROCESSED_DIR = BASE_DIR / "data" / "processed"
RESULTS_DIR = BASE_DIR / "results"
EXPORTS_DIR = BASE_DIR / "tableau" / "tableau_exports"


def resolve_dataset_path() -> Path:
    for p in DATA_CANDIDATES:
        if p.exists():
            return p
    raise FileNotFoundError(
        "Hotel_Reviews.csv not found. Download from "
        "https://www.kaggle.com/datasets/jiashenliu/515k-hotel-reviews-data-in-europe "
        "and place it in data/raw/Hotel_Reviews.csv."
    )


def build_spark() -> SparkSession:
    return (
        SparkSession.builder.appName("STW7082CEM_Hospitality_Review_Classification_Tripti_Malla")
        .master("local[*]")
        .config("spark.driver.memory", "4g")
        .config("spark.sql.shuffle.partitions", "8")
        .config("spark.sql.adaptive.enabled", "true")
        .config("spark.ui.showConsoleProgress", "false")
        .getOrCreate()
    )


def save_df_csv(df, out_path: Path):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pdf = df.toPandas()
    pdf.to_csv(out_path, index=False)
    print(f"  [EXPORT] {out_path.name}: {len(pdf):,} rows x {len(pdf.columns)} cols", flush=True)
    return pdf


def compute_roc_points(pred_df, model_name: str, bins: int = 40):
    prob_col = pred_df.select("probability", "high_satisfaction").rdd.map(
        lambda r: (float(r[0][1]), int(r[1]))
    ).collect()
    total_pos = sum(y for _, y in prob_col)
    total_neg = len(prob_col) - total_pos
    out = []
    for i in range(bins + 1):
        thr = i / bins
        tp = sum(1 for p, y in prob_col if p >= thr and y == 1)
        fp = sum(1 for p, y in prob_col if p >= thr and y == 0)
        out.append(
            {
                "model": model_name,
                "threshold": round(thr, 3),
                "fpr": round(fp / total_neg if total_neg else 0.0, 5),
                "tpr": round(tp / total_pos if total_pos else 0.0, 5),
            }
        )
    return out


def main():
    t0 = time.time()
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    EXPORTS_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 78)
    print("STW7082CEM BIG DATA PIPELINE - TRIPTI MALLA")
    print("Title: Large-Scale Hospitality Review Analytics and Guest Satisfaction Classification")
    print("=" * 78)
    print(f"Python: {platform.python_version()} | Platform: {platform.platform()}")

    spark = build_spark()
    spark.sparkContext.setLogLevel("ERROR")
    print(f"Spark Version: {spark.version} | Master: {spark.sparkContext.master}")

    csv_path = resolve_dataset_path()
    file_size_mb = csv_path.stat().st_size / (1024 * 1024)
    print(f"Dataset Path: {csv_path} ({file_size_mb:.2f} MB)")

    schema = StructType(
        [
            StructField("Hotel_Address", StringType(), True),
            StructField("Additional_Number_of_Scoring", IntegerType(), True),
            StructField("Review_Date", StringType(), True),
            StructField("Average_Score", DoubleType(), True),
            StructField("Hotel_Name", StringType(), True),
            StructField("Reviewer_Nationality", StringType(), True),
            StructField("Negative_Review", StringType(), True),
            StructField("Review_Total_Negative_Word_Counts", IntegerType(), True),
            StructField("Total_Number_of_Reviews", IntegerType(), True),
            StructField("Positive_Review", StringType(), True),
            StructField("Review_Total_Positive_Word_Counts", IntegerType(), True),
            StructField("Total_Number_of_Reviews_Reviewer_Has_Given", IntegerType(), True),
            StructField("Reviewer_Score", DoubleType(), True),
            StructField("Tags", StringType(), True),
            StructField("days_since_review", StringType(), True),
            StructField("lat", DoubleType(), True),
            StructField("lng", DoubleType(), True),
        ]
    )

    print("\n--- STAGE 1: INGESTION & DATA QUALITY AUDIT ---", flush=True)
    raw_df = spark.read.csv(str(csv_path), header=True, schema=schema, escape='"')
    raw_rows = raw_df.count()
    raw_cols = len(raw_df.columns)
    print(f"Raw Rows: {raw_rows:,} | Raw Columns: {raw_cols}")

    null_counts = {}
    null_row = raw_df.select(
        [F.sum(F.when(F.col(c).isNull(), 1).otherwise(0)).alias(c) for c in raw_df.columns]
    ).collect()[0]
    for c in raw_df.columns:
        null_counts[c] = int(null_row[c])
    print("Non-zero null columns:", {k: v for k, v in null_counts.items() if v > 0})

    dedup_df = raw_df.dropDuplicates()
    clean_rows = dedup_df.count()
    dup_removed = raw_rows - clean_rows
    print(f"Exact Duplicates Removed: {dup_removed:,} | Retained Unique Rows: {clean_rows:,}")

    print("\n--- STAGE 2: CLEANING, PARSING & FEATURE ENGINEERING ---", flush=True)
    df = (
        dedup_df.withColumn("review_dt", F.to_date(F.col("Review_Date"), "M/d/yyyy"))
        .withColumn("review_year", F.year("review_dt"))
        .withColumn("review_month", F.month("review_dt"))
        .withColumn("review_year_month", F.date_format("review_dt", "yyyy-MM"))
        .withColumn("review_quarter", F.quarter("review_dt"))
        .withColumn("review_dow", F.dayofweek("review_dt"))
        .withColumn("is_weekend_review", F.when(F.col("review_dow").isin(1, 7), 1).otherwise(0))
        .withColumn(
            "hotel_city",
            F.when(F.col("Hotel_Address").contains("United Kingdom"), "London")
            .when(F.col("Hotel_Address").contains("Spain"), "Barcelona")
            .when(F.col("Hotel_Address").contains("France"), "Paris")
            .when(F.col("Hotel_Address").contains("Netherlands"), "Amsterdam")
            .when(F.col("Hotel_Address").contains("Austria"), "Vienna")
            .when(F.col("Hotel_Address").contains("Italy"), "Milan")
            .otherwise("Other"),
        )
        .withColumn(
            "hotel_country",
            F.when(F.col("Hotel_Address").contains("United Kingdom"), "United Kingdom")
            .when(F.col("Hotel_Address").contains("Spain"), "Spain")
            .when(F.col("Hotel_Address").contains("France"), "France")
            .when(F.col("Hotel_Address").contains("Netherlands"), "Netherlands")
            .when(F.col("Hotel_Address").contains("Austria"), "Austria")
            .when(F.col("Hotel_Address").contains("Italy"), "Italy")
            .otherwise("Other"),
        )
        .withColumn("reviewer_nationality_clean", F.trim(F.col("Reviewer_Nationality")))
        .withColumn(
            "trip_type",
            F.when(F.col("Tags").contains("Leisure trip"), "Leisure")
            .when(F.col("Tags").contains("Business trip"), "Business")
            .otherwise("Unspecified"),
        )
        .withColumn(
            "traveler_type",
            F.when(F.col("Tags").contains("Couple"), "Couple")
            .when(F.col("Tags").contains("Solo traveler"), "Solo")
            .when(F.col("Tags").contains("Family with young children"), "Family (Young)")
            .when(F.col("Tags").contains("Family with older children"), "Family (Older)")
            .when(F.col("Tags").contains("Group"), "Group")
            .when(F.col("Tags").contains("Travelers with friends"), "Friends")
            .otherwise("Other"),
        )
        .withColumn(
            "stay_nights_raw",
            F.regexp_extract(F.col("Tags"), r"Stayed\s+(\d+)\s+night", 1).cast(IntegerType()),
        )
        .withColumn(
            "stay_nights",
            F.when(F.col("stay_nights_raw").isNull(), F.lit(2))
            .when(F.col("stay_nights_raw") > 14, F.lit(14))
            .otherwise(F.col("stay_nights_raw")),
        )
        .withColumn(
            "is_mobile_submission",
            F.when(F.col("Tags").contains("Submitted from a mobile device"), 1).otherwise(0),
        )
        .withColumn(
            "has_negative_review",
            F.when(
                F.lower(F.trim(F.col("Negative_Review"))).isin("no negative", "", "nothing", "none"),
                0,
            ).otherwise(1),
        )
        .withColumn(
            "has_positive_review",
            F.when(
                F.lower(F.trim(F.col("Positive_Review"))).isin("no positive", "", "nothing", "none"),
                0,
            ).otherwise(1),
        )
        .withColumn(
            "total_review_words",
            F.col("Review_Total_Positive_Word_Counts") + F.col("Review_Total_Negative_Word_Counts"),
        )
        .withColumn(
            "positive_word_share",
            F.when(
                (F.col("Review_Total_Positive_Word_Counts") + F.col("Review_Total_Negative_Word_Counts")) > 0,
                F.col("Review_Total_Positive_Word_Counts")
                / (F.col("Review_Total_Positive_Word_Counts") + F.col("Review_Total_Negative_Word_Counts")),
            ).otherwise(0.5),
        )
        .withColumn(
            "net_word_balance",
            F.col("Review_Total_Positive_Word_Counts") - F.col("Review_Total_Negative_Word_Counts"),
        )
        .withColumn(
            "combined_review_text",
            F.concat_ws(
                " ",
                F.when(F.col("has_positive_review") == 1, F.col("Positive_Review")).otherwise(F.lit("")),
                F.when(F.col("has_negative_review") == 1, F.col("Negative_Review")).otherwise(F.lit("")),
            ),
        )
        .withColumn(
            "high_satisfaction",
            F.when(F.col("Reviewer_Score") >= 9.0, 1).otherwise(0),
        )
    )

    city_coords = df.groupBy("hotel_city").agg(
        F.avg("lat").alias("city_lat"), F.avg("lng").alias("city_lng")
    )
    df = (
        df.join(city_coords, on="hotel_city", how="left")
        .withColumn("lat_clean", F.coalesce(F.col("lat"), F.col("city_lat")))
        .withColumn("lng_clean", F.coalesce(F.col("lng"), F.col("city_lng")))
        .drop("city_lat", "city_lng", "stay_nights_raw")
    )

    top_nats = [
        r[0]
        for r in df.groupBy("reviewer_nationality_clean")
        .count()
        .orderBy(F.desc("count"))
        .limit(15)
        .collect()
    ]
    df = df.withColumn(
        "nationality_group",
        F.when(F.col("reviewer_nationality_clean").isin(top_nats), F.col("reviewer_nationality_clean")).otherwise(
            "Other"
        ),
    )

    df.cache()
    final_rows = df.count()
    pos_count = df.filter(F.col("high_satisfaction") == 1).count()
    neg_count = final_rows - pos_count
    pos_rate = pos_count / final_rows * 100.0
    print(f"Cleaned & Engineered Rows: {final_rows:,}")
    print(
        f"Target Balance (high_satisfaction >= 9.0): Positive={pos_count:,} ({pos_rate:.2f}%) | "
        f"Standard/Low={neg_count:,} ({100 - pos_rate:.2f}%)"
    )
    print("Column Retention: 15 of 17 original columns retained in modelling (88.24%); 17/17 profiled in EDA.")
    print("Excluded columns (2): Hotel_Address (city/country extracted; raw street dropped), days_since_review (redundant with Review_Date).")
    print("Leakage Control: Reviewer_Score used strictly to define binary label high_satisfaction and excluded from feature vector.")

    audit = {
        "dataset_name": "515K Hotel Reviews Data in Europe (Booking.com)",
        "kaggle_url": "https://www.kaggle.com/datasets/jiashenliu/515k-hotel-reviews-data-in-europe",
        "source_file": "Hotel_Reviews.csv",
        "file_size_mb": round(file_size_mb, 2),
        "raw_rows": raw_rows,
        "raw_columns": raw_cols,
        "exact_duplicates_removed": dup_removed,
        "cleaned_rows": final_rows,
        "retained_original_columns": 15,
        "column_retention_pct": round(15 / 17 * 100, 2),
        "distinct_data_types": ["date", "float", "integer", "string/text"],
        "null_counts_raw": null_counts,
        "target_definition": "high_satisfaction = 1 if Reviewer_Score >= 9.0 else 0",
        "positive_class_count": pos_count,
        "negative_class_count": neg_count,
        "positive_class_pct": round(pos_rate, 2),
        "unique_hotels": df.select("Hotel_Name").distinct().count(),
        "unique_nationalities": df.select("reviewer_nationality_clean").distinct().count(),
        "date_min": str(df.agg(F.min("review_dt")).collect()[0][0]),
        "date_max": str(df.agg(F.max("review_dt")).collect()[0][0]),
    }
    with open(PROCESSED_DIR / "data_quality_audit.json", "w") as f:
        json.dump(audit, f, indent=2)
    print(f"Saved audit JSON -> {PROCESSED_DIR / 'data_quality_audit.json'}")

    print("\n--- STAGE 3: DISTRIBUTED SPARK SQL ANALYTICS & TABLEAU EXPORTS (1-11) ---", flush=True)
    df.createOrReplaceTempView("hotel_reviews")

    q01 = spark.sql(
        """
        SELECT review_year_month, review_year, review_month,
               COUNT(*) AS total_reviews,
               ROUND(AVG(Reviewer_Score), 3) AS avg_score,
               ROUND(AVG(high_satisfaction) * 100, 2) AS high_sat_rate_pct,
               ROUND(AVG(Review_Total_Positive_Word_Counts), 2) AS avg_pos_words,
               ROUND(AVG(Review_Total_Negative_Word_Counts), 2) AS avg_neg_words
        FROM hotel_reviews
        GROUP BY review_year_month, review_year, review_month
        ORDER BY review_year_month
        """
    )
    save_df_csv(q01, EXPORTS_DIR / "01_monthly_review_satisfaction_trend.csv")

    q02 = spark.sql(
        """
        SELECT hotel_city, hotel_country,
               COUNT(*) AS total_reviews,
               COUNT(DISTINCT Hotel_Name) AS unique_hotels,
               ROUND(AVG(Reviewer_Score), 3) AS avg_score,
               ROUND(AVG(Average_Score), 3) AS avg_hotel_baseline,
               ROUND(AVG(high_satisfaction) * 100, 2) AS high_sat_rate_pct,
               ROUND(AVG(stay_nights), 2) AS avg_stay_nights
        FROM hotel_reviews
        GROUP BY hotel_city, hotel_country
        ORDER BY total_reviews DESC
        """
    )
    save_df_csv(q02, EXPORTS_DIR / "02_city_hotel_performance.csv")

    q03 = spark.sql(
        """
        SELECT reviewer_nationality_clean AS reviewer_nationality,
               COUNT(*) AS total_reviews,
               ROUND(AVG(Reviewer_Score), 3) AS avg_score,
               ROUND(AVG(high_satisfaction) * 100, 2) AS high_sat_rate_pct,
               ROUND(AVG(Review_Total_Positive_Word_Counts), 2) AS avg_pos_words,
               ROUND(AVG(Review_Total_Negative_Word_Counts), 2) AS avg_neg_words
        FROM hotel_reviews
        WHERE reviewer_nationality_clean <> ''
        GROUP BY reviewer_nationality_clean
        HAVING COUNT(*) >= 500
        ORDER BY total_reviews DESC
        LIMIT 30
        """
    )
    save_df_csv(q03, EXPORTS_DIR / "03_top_reviewer_nationalities.csv")

    q04 = spark.sql(
        """
        SELECT trip_type,
               COUNT(*) AS total_reviews,
               ROUND(COUNT(*) * 100.0 / (SELECT COUNT(*) FROM hotel_reviews), 2) AS share_pct,
               ROUND(AVG(Reviewer_Score), 3) AS avg_score,
               ROUND(AVG(high_satisfaction) * 100, 2) AS high_sat_rate_pct,
               ROUND(AVG(stay_nights), 2) AS avg_stay_nights
        FROM hotel_reviews
        GROUP BY trip_type
        ORDER BY total_reviews DESC
        """
    )
    save_df_csv(q04, EXPORTS_DIR / "04_trip_type_satisfaction.csv")

    q05 = spark.sql(
        """
        SELECT traveler_type,
               COUNT(*) AS total_reviews,
               ROUND(COUNT(*) * 100.0 / (SELECT COUNT(*) FROM hotel_reviews), 2) AS share_pct,
               ROUND(AVG(Reviewer_Score), 3) AS avg_score,
               ROUND(AVG(high_satisfaction) * 100, 2) AS high_sat_rate_pct,
               ROUND(AVG(stay_nights), 2) AS avg_stay_nights
        FROM hotel_reviews
        GROUP BY traveler_type
        ORDER BY total_reviews DESC
        """
    )
    save_df_csv(q05, EXPORTS_DIR / "05_traveler_segment_profile.csv")

    q06 = spark.sql(
        """
        SELECT stay_nights,
               COUNT(*) AS total_reviews,
               ROUND(AVG(Reviewer_Score), 3) AS avg_score,
               ROUND(AVG(high_satisfaction) * 100, 2) AS high_sat_rate_pct
        FROM hotel_reviews
        WHERE stay_nights BETWEEN 1 AND 10
        GROUP BY stay_nights
        ORDER BY stay_nights
        """
    )
    save_df_csv(q06, EXPORTS_DIR / "06_stay_duration_satisfaction.csv")

    q07 = spark.sql(
        """
        SELECT CASE
                 WHEN Reviewer_Score < 5.0 THEN '1. Poor (<5.0)'
                 WHEN Reviewer_Score < 7.0 THEN '2. Fair (5.0-6.9)'
                 WHEN Reviewer_Score < 8.0 THEN '3. Good (7.0-7.9)'
                 WHEN Reviewer_Score < 9.0 THEN '4. Very Good (8.0-8.9)'
                 ELSE '5. Exceptional (9.0-10.0)'
               END AS score_band,
               COUNT(*) AS total_reviews,
               ROUND(COUNT(*) * 100.0 / (SELECT COUNT(*) FROM hotel_reviews), 2) AS share_pct,
               ROUND(AVG(Reviewer_Score), 3) AS avg_score,
               ROUND(AVG(Review_Total_Positive_Word_Counts), 2) AS avg_pos_words,
               ROUND(AVG(Review_Total_Negative_Word_Counts), 2) AS avg_neg_words
        FROM hotel_reviews
        GROUP BY 1
        ORDER BY 1
        """
    )
    save_df_csv(q07, EXPORTS_DIR / "07_score_band_distribution.csv")

    q08 = spark.sql(
        """
        SELECT CASE
                 WHEN Review_Total_Negative_Word_Counts = 0 THEN '0 words (No Negative)'
                 WHEN Review_Total_Negative_Word_Counts <= 10 THEN '1-10 words'
                 WHEN Review_Total_Negative_Word_Counts <= 25 THEN '11-25 words'
                 WHEN Review_Total_Negative_Word_Counts <= 50 THEN '26-50 words'
                 WHEN Review_Total_Negative_Word_Counts <= 100 THEN '51-100 words'
                 ELSE '100+ words'
               END AS negative_word_bin,
               CASE
                 WHEN Review_Total_Negative_Word_Counts = 0 THEN 1
                 WHEN Review_Total_Negative_Word_Counts <= 10 THEN 2
                 WHEN Review_Total_Negative_Word_Counts <= 25 THEN 3
                 WHEN Review_Total_Negative_Word_Counts <= 50 THEN 4
                 WHEN Review_Total_Negative_Word_Counts <= 100 THEN 5
                 ELSE 6
               END AS bin_order,
               COUNT(*) AS total_reviews,
               ROUND(AVG(Reviewer_Score), 3) AS avg_score,
               ROUND(AVG(high_satisfaction) * 100, 2) AS high_sat_rate_pct
        FROM hotel_reviews
        GROUP BY 1, 2
        ORDER BY 2
        """
    )
    save_df_csv(q08, EXPORTS_DIR / "08_word_count_sentiment_profile.csv")

    q09 = spark.sql(
        """
        SELECT CASE WHEN is_mobile_submission = 1 THEN 'Mobile Device' ELSE 'Desktop / Web' END AS submission_channel,
               hotel_city,
               COUNT(*) AS total_reviews,
               ROUND(AVG(Reviewer_Score), 3) AS avg_score,
               ROUND(AVG(high_satisfaction) * 100, 2) AS high_sat_rate_pct,
               ROUND(AVG(total_review_words), 2) AS avg_total_words
        FROM hotel_reviews
        GROUP BY 1, 2
        ORDER BY hotel_city, submission_channel
        """
    )
    save_df_csv(q09, EXPORTS_DIR / "09_mobile_vs_desktop_submissions.csv")

    q10 = spark.sql(
        """
        SELECT Hotel_Name, hotel_city, hotel_country,
               ROUND(AVG(lat_clean), 5) AS lat,
               ROUND(AVG(lng_clean), 5) AS lng,
               COUNT(*) AS total_reviews,
               ROUND(AVG(Reviewer_Score), 3) AS avg_score,
               ROUND(AVG(Average_Score), 3) AS hotel_baseline_score,
               ROUND(AVG(high_satisfaction) * 100, 2) AS high_sat_rate_pct
        FROM hotel_reviews
        GROUP BY Hotel_Name, hotel_city, hotel_country
        ORDER BY total_reviews DESC
        """
    )
    save_df_csv(q10, EXPORTS_DIR / "10_hotel_geospatial_summary.csv")

    corr_cols = [
        "Reviewer_Score",
        "high_satisfaction",
        "Average_Score",
        "Review_Total_Positive_Word_Counts",
        "Review_Total_Negative_Word_Counts",
        "positive_word_share",
        "net_word_balance",
        "Total_Number_of_Reviews",
        "Additional_Number_of_Scoring",
        "Total_Number_of_Reviews_Reviewer_Has_Given",
        "stay_nights",
        "is_mobile_submission",
    ]
    corr_rows = []
    for c1 in corr_cols:
        for c2 in corr_cols:
            val = 1.0 if c1 == c2 else df.stat.corr(c1, c2)
            corr_rows.append({"feature_x": c1, "feature_y": c2, "correlation": round(float(val), 4)})
    corr_pdf = pd.DataFrame(corr_rows)
    corr_pdf.to_csv(EXPORTS_DIR / "11_feature_correlation_matrix.csv", index=False)
    print(f"  [EXPORT] 11_feature_correlation_matrix.csv: {len(corr_pdf):,} rows x {len(corr_pdf.columns)} cols", flush=True)

    print("\n--- STAGE 4: PYSPARK MLLIB CLASSIFICATION PIPELINE (4 MODELS + CV) ---", flush=True)
    pos_df = df.filter(F.col("high_satisfaction") == 1)
    neg_df = df.filter(F.col("high_satisfaction") == 0)
    pos_train, pos_test = pos_df.randomSplit([0.8, 0.2], seed=42)
    neg_train, neg_test = neg_df.randomSplit([0.8, 0.2], seed=42)
    train_df = pos_train.unionByName(neg_train).repartition(8).cache()
    test_df = pos_test.unionByName(neg_test).repartition(8).cache()

    train_n = train_df.count()
    test_n = test_df.count()
    print(
        f"Stratified 80:20 Split -> Train: {train_n:,} ({train_n/final_rows*100:.2f}%) | "
        f"Test: {test_n:,} ({test_n/final_rows*100:.2f}%)",
        flush=True,
    )

    cat_cols = ["hotel_city", "trip_type", "traveler_type", "nationality_group"]
    num_cols_full = [
        "Average_Score",
        "Additional_Number_of_Scoring",
        "Total_Number_of_Reviews",
        "Review_Total_Positive_Word_Counts",
        "Review_Total_Negative_Word_Counts",
        "Total_Number_of_Reviews_Reviewer_Has_Given",
        "lat_clean",
        "lng_clean",
        "review_year",
        "review_month",
        "review_quarter",
        "is_weekend_review",
        "stay_nights",
        "is_mobile_submission",
        "has_positive_review",
        "has_negative_review",
        "positive_word_share",
        "net_word_balance",
    ]

    indexers = [StringIndexer(inputCol=c, outputCol=f"{c}_idx", handleInvalid="keep") for c in cat_cols]
    encoders = [OneHotEncoder(inputCol=f"{c}_idx", outputCol=f"{c}_ohe") for c in cat_cols]
    num_assembler = VectorAssembler(inputCols=num_cols_full, outputCol="num_vec_raw")
    num_scaler = StandardScaler(inputCol="num_vec_raw", outputCol="num_vec_scaled", withMean=True, withStd=True)

    tokenizer = Tokenizer(inputCol="combined_review_text", outputCol="review_tokens")
    remover = StopWordsRemover(inputCol="review_tokens", outputCol="filtered_tokens")
    hashing_tf = HashingTF(inputCol="filtered_tokens", outputCol="raw_tf", numFeatures=32)
    idf = IDF(inputCol="raw_tf", outputCol="tfidf_vec", minDocFreq=100)

    final_assembler = VectorAssembler(
        inputCols=["num_vec_scaled"] + [f"{c}_ohe" for c in cat_cols] + ["tfidf_vec"],
        outputCol="features",
    )

    prep_pipeline = Pipeline(
        stages=indexers + encoders + [num_assembler, num_scaler, tokenizer, remover, hashing_tf, idf, final_assembler]
    )
    t_prep = time.time()
    prep_model = prep_pipeline.fit(train_df)
    train_feat = prep_model.transform(train_df).select("hotel_city", "high_satisfaction", "features").cache()
    test_feat = prep_model.transform(test_df).select("hotel_city", "high_satisfaction", "features").cache()
    train_feat.count()
    test_feat.count()
    vec_dim = len(train_feat.first()["features"])
    print(f"Feature Pipeline Fitted in {time.time() - t_prep:.1f}s | Feature Vector Dim: {vec_dim}", flush=True)

    eval_roc = BinaryClassificationEvaluator(
        labelCol="high_satisfaction", rawPredictionCol="rawPrediction", metricName="areaUnderROC"
    )
    eval_pr = BinaryClassificationEvaluator(
        labelCol="high_satisfaction", rawPredictionCol="rawPrediction", metricName="areaUnderPR"
    )
    eval_acc = MulticlassClassificationEvaluator(
        labelCol="high_satisfaction", predictionCol="prediction", metricName="accuracy"
    )
    eval_wf1 = MulticlassClassificationEvaluator(
        labelCol="high_satisfaction", predictionCol="prediction", metricName="f1"
    )
    eval_prec = MulticlassClassificationEvaluator(
        labelCol="high_satisfaction", predictionCol="prediction", metricName="weightedPrecision"
    )
    eval_rec = MulticlassClassificationEvaluator(
        labelCol="high_satisfaction", predictionCol="prediction", metricName="weightedRecall"
    )

    lr = LogisticRegression(featuresCol="features", labelCol="high_satisfaction", maxIter=25)
    dt = DecisionTreeClassifier(featuresCol="features", labelCol="high_satisfaction", seed=42, maxBins=32)
    rf = RandomForestClassifier(
        featuresCol="features", labelCol="high_satisfaction", seed=42, subsamplingRate=0.8, maxBins=32
    )
    gbt = GBTClassifier(
        featuresCol="features", labelCol="high_satisfaction", seed=42, subsamplingRate=0.8, maxBins=32
    )

    model_specs = [
        ("Logistic Regression", lr, ParamGridBuilder().addGrid(lr.regParam, [0.01, 0.1]).build()),
        ("Decision Tree Classifier", dt, ParamGridBuilder().addGrid(dt.maxDepth, [6, 10]).build()),
        (
            "Random Forest Classifier",
            rf,
            ParamGridBuilder().addGrid(rf.numTrees, [20]).addGrid(rf.maxDepth, [8, 10]).build(),
        ),
        (
            "Gradient-Boosted Trees (GBT)",
            gbt,
            ParamGridBuilder().addGrid(gbt.maxIter, [15, 20]).addGrid(gbt.maxDepth, [5]).build(),
        ),
    ]

    metrics_rows = []
    cm_rows = []
    roc_all = []
    best_model_name = None
    best_roc = -1.0
    best_fitted_model = None
    best_preds = None

    for name, est, grid in model_specs:
        tm0 = time.time()
        cv = CrossValidator(
            estimator=est,
            estimatorParamMaps=grid,
            evaluator=eval_roc,
            numFolds=2,
            parallelism=1,
            seed=42,
        )
        cv_model = cv.fit(train_feat)
        best_m = cv_model.bestModel
        preds = best_m.transform(test_feat).cache()
        train_sec = time.time() - tm0

        roc_auc = float(eval_roc.evaluate(preds))
        pr_auc = float(eval_pr.evaluate(preds))
        acc = float(eval_acc.evaluate(preds))
        wf1 = float(eval_wf1.evaluate(preds))
        wprec = float(eval_prec.evaluate(preds))
        wrec = float(eval_rec.evaluate(preds))

        cm_agg = preds.groupBy("high_satisfaction", "prediction").count().collect()
        cm = {(int(r[0]), int(r[1])): int(r[2]) for r in cm_agg}
        tn, fp = cm.get((0, 0), 0), cm.get((0, 1), 0)
        fn, tp = cm.get((1, 0), 0), cm.get((1, 1), 0)
        p1 = tp / (tp + fp) if (tp + fp) else 0.0
        r1 = tp / (tp + fn) if (tp + fn) else 0.0
        f1_1 = 2 * p1 * r1 / (p1 + r1) if (p1 + r1) else 0.0
        p0 = tn / (tn + fn) if (tn + fn) else 0.0
        r0 = tn / (tn + fp) if (tn + fp) else 0.0
        f1_0 = 2 * p0 * r0 / (p0 + r0) if (p0 + r0) else 0.0
        macro_f1 = (f1_0 + f1_1) / 2.0

        print(
            f"  [MODEL] {name:30s} | ROC-AUC={roc_auc:.4f} | PR-AUC={pr_auc:.4f} | "
            f"Acc={acc:.4f} | W-F1={wf1:.4f} | Macro-F1={macro_f1:.4f} | Time={train_sec:.1f}s",
            flush=True,
        )
        print(f"          Confusion Matrix -> TN={tn:,}, FP={fp:,}, FN={fn:,}, TP={tp:,}", flush=True)

        metrics_rows.append(
            {
                "model": name,
                "roc_auc": round(roc_auc, 4),
                "pr_auc": round(pr_auc, 4),
                "accuracy": round(acc, 4),
                "weighted_f1": round(wf1, 4),
                "macro_f1": round(macro_f1, 4),
                "weighted_precision": round(wprec, 4),
                "weighted_recall": round(wrec, 4),
                "train_time_sec": round(train_sec, 1),
            }
        )
        cm_rows.append({"model": name, "tn": tn, "fp": fp, "fn": fn, "tp": tp})
        roc_all.extend(compute_roc_points(preds, name, bins=40))

        if roc_auc > best_roc:
            best_roc = roc_auc
            best_model_name = name
            best_fitted_model = best_m
            best_preds = preds
        else:
            preds.unpersist()

    print(f"\n>>> BEST MODEL SELECTED: {best_model_name} (Test ROC-AUC = {best_roc:.4f}) <<<", flush=True)

    metrics_pdf = pd.DataFrame(metrics_rows)
    metrics_pdf.to_csv(RESULTS_DIR / "classification_model_comparison.csv", index=False)
    metrics_pdf.to_csv(EXPORTS_DIR / "12_classification_model_comparison.csv", index=False)

    cm_pdf = pd.DataFrame(cm_rows)
    cm_pdf.to_csv(RESULTS_DIR / "classification_confusion_matrices.csv", index=False)

    roc_pdf = pd.DataFrame(roc_all)
    roc_pdf.to_csv(RESULTS_DIR / "roc_curve_comparison.csv", index=False)
    roc_pdf.to_csv(EXPORTS_DIR / "14_roc_curve_comparison.csv", index=False)

    meta = train_feat.schema["features"].metadata
    attr_names = []
    for attr_type in ["numeric", "binary", "nominal"]:
        for attr in meta.get("ml_attr", {}).get("attrs", {}).get(attr_type, []):
            attr_names.append((attr["idx"], attr["name"]))
    idx_to_name = dict(attr_names)
    fi_vec = best_fitted_model.featureImportances.toArray()
    fi_records = []
    tfidf_total = 0.0
    for idx, val in enumerate(fi_vec):
        fname = idx_to_name.get(idx, f"feature_{idx}")
        if fname.startswith("tfidf_vec_"):
            tfidf_total += float(val)
        else:
            clean_name = num_cols_full[idx] if idx < len(num_cols_full) else fname.replace("num_vec_scaled_", "").replace("_ohe_", " = ")
            fi_records.append({"feature": clean_name, "importance": float(val)})
    fi_records.append({"feature": "Review Text TF-IDF (32-dim Combined)", "importance": tfidf_total})
    fi_pdf = (
        pd.DataFrame(fi_records)
        .sort_values("importance", ascending=False)
        .head(15)
        .reset_index(drop=True)
    )
    fi_pdf["importance_pct"] = (fi_pdf["importance"] * 100).round(2)
    fi_pdf["importance"] = fi_pdf["importance"].round(5)
    fi_pdf.to_csv(RESULTS_DIR / "feature_importance.csv", index=False)
    fi_pdf.to_csv(EXPORTS_DIR / "13_feature_importance.csv", index=False)
    print("\nTop 10 Features (Best Model):", flush=True)
    print(fi_pdf.head(10).to_string(index=False), flush=True)

    city_diag = (
        best_preds.groupBy("hotel_city")
        .agg(
            F.count("*").alias("test_reviews"),
            F.round(
                F.avg(F.when(F.col("high_satisfaction") == F.col("prediction"), 1.0).otherwise(0.0)) * 100, 2
            ).alias("accuracy_pct"),
            F.round(F.avg("high_satisfaction") * 100, 2).alias("actual_high_sat_pct"),
            F.round(F.avg("prediction") * 100, 2).alias("predicted_high_sat_pct"),
        )
        .orderBy(F.desc("test_reviews"))
    )
    save_df_csv(city_diag, EXPORTS_DIR / "15_city_model_diagnostics.csv")
    city_diag.toPandas().to_csv(RESULTS_DIR / "city_model_diagnostics.csv", index=False)

    print("\n--- STAGE 5: ABLATION CHECK (WITHOUT HOTEL Average_Score) ---", flush=True)
    num_cols_ablation = [c for c in num_cols_full if c != "Average_Score"]
    ab_assembler = VectorAssembler(inputCols=num_cols_ablation, outputCol="ab_num_raw")
    ab_scaler = StandardScaler(inputCol="ab_num_raw", outputCol="ab_num_scaled", withMean=True, withStd=True)
    ab_final = VectorAssembler(
        inputCols=["ab_num_scaled"] + [f"{c}_ohe" for c in cat_cols] + ["tfidf_vec"],
        outputCol="ab_features",
    )
    ab_pipe = Pipeline(
        stages=indexers + encoders + [ab_assembler, ab_scaler, tokenizer, remover, hashing_tf, idf, ab_final]
    )
    ab_prep = ab_pipe.fit(train_df)
    ab_train = ab_prep.transform(train_df).select("high_satisfaction", "ab_features").cache()
    ab_test = ab_prep.transform(test_df).select("high_satisfaction", "ab_features").cache()
    ab_gbt = GBTClassifier(
        featuresCol="ab_features", labelCol="high_satisfaction", maxIter=20, maxDepth=5, subsamplingRate=0.8, maxBins=32, seed=42
    )
    ab_model = ab_gbt.fit(ab_train)
    ab_preds = ab_model.transform(ab_test)
    ab_roc = float(eval_roc.evaluate(ab_preds))
    ab_pr = float(eval_pr.evaluate(ab_preds))
    ab_acc = float(eval_acc.evaluate(ab_preds))
    ab_wf1 = float(eval_wf1.evaluate(ab_preds))
    print(
        f"  [ABLATION] GBT without Average_Score | ROC-AUC={ab_roc:.4f} | PR-AUC={ab_pr:.4f} | "
        f"Acc={ab_acc:.4f} | W-F1={ab_wf1:.4f}",
        flush=True,
    )

    ab_pdf = pd.DataFrame(
        [
            metrics_pdf[metrics_pdf["model"] == best_model_name].iloc[0][
                ["model", "roc_auc", "pr_auc", "accuracy", "weighted_f1"]
            ].to_dict(),
            {
                "model": "GBT (Ablation: No Average_Score)",
                "roc_auc": round(ab_roc, 4),
                "pr_auc": round(ab_pr, 4),
                "accuracy": round(ab_acc, 4),
                "weighted_f1": round(ab_wf1, 4),
            },
        ]
    )
    ab_pdf.to_csv(RESULTS_DIR / "ablation_comparison.csv", index=False)

    print(f"\nPipeline completed successfully in {time.time() - t0:.1f}s.", flush=True)
    spark.stop()


if __name__ == "__main__":
    main()
