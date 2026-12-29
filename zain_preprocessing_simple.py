"""
Zain's part: data cleaning and the Spark preprocessing pipeline (the ONE pipeline of the project).

Run:  python zain_preprocessing_simple.py
Needs: data/bank-additional-full.csv      (pip install pyspark pandas)

What it does, in order:
  1. Read the csv file with Spark and count repeated rows
  2. Clean the data (remove 'duration', give every row an id, use Mariam's feature rules)
  3. Split into train (80%) and test (20%) with a hash of row_id, then check outliers (train only)
  4. Build the preprocessing pipeline and learn it from TRAIN only
  5. Apply the pipeline, save the ids, the Spark plan and the prepared data

How the group's parts fit together
  * Mariam's features.py gives the feature rules (previously_contacted, age_group, campaign_capped)
    and the lists of number and category columns. This script uses them.
  * Mariam's model_spark.py and Shafia's models.py call prepare() from this file, so every model
    gets the SAME rows, the SAME split and the SAME features from the SAME pipeline.
  * Mariam's eda.py reads the ids saved here (results/train_ids.csv, results/test_ids.csv).
"""

import os
import sys
import io
import glob
import contextlib

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "src"))

# ---------- Java and Hadoop setup (only needed on Windows) ----------
# Spark 3.5 needs Java 8, 11, 17 or 21. On Windows we look for a Java 17 folder, and for
# winutils.exe (needed when Spark saves files). On Colab, Linux or Mac nothing happens here,
# so the same file runs everywhere. To use your own Java folder, set an environment variable
# BANK_JAVA_HOME.
def find_java17():
    folders = [os.environ.get("BANK_JAVA_HOME", "")]
    folders += sorted(glob.glob(r"C:\Program Files\Java\jdk-17*"), reverse=True)
    folders += sorted(glob.glob(r"C:\Program Files\Eclipse Adoptium\jdk-17*"), reverse=True)
    for folder in folders:
        if folder and os.path.exists(os.path.join(folder, "bin", "java.exe")):
            return folder
    return None


if os.name == "nt":  # "nt" means Windows
    java_folder = find_java17()
    if java_folder:
        os.environ["JAVA_HOME"] = java_folder
        os.environ["PATH"] = os.path.join(java_folder, "bin") + os.pathsep + os.environ["PATH"]
    else:
        print("Note: Java 17 folder not found, using the Java already on this computer.")
    if os.path.exists(r"C:\hadoop\bin\winutils.exe"):
        os.environ["HADOOP_HOME"] = r"C:\hadoop"
        os.environ["PATH"] = r"C:\hadoop\bin" + os.pathsep + os.environ["PATH"]
    else:
        print("Note: winutils.exe not found in C:\\hadoop\\bin. Saving parquet files may fail on Windows.")
os.environ.setdefault("PYSPARK_PYTHON", sys.executable)          # tell Spark which Python to start
os.environ.setdefault("PYSPARK_DRIVER_PYTHON", sys.executable)

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.ml import Pipeline
from pyspark.ml.feature import (
    Imputer, StringIndexer, OneHotEncoder, VectorAssembler, StandardScaler
)

from common import DATA, RESULTS, detect_sep
from features import add_features, NUMERIC, CATEGORICAL     # Mariam's feature rules and column lists

# ---------- Settings ----------
TEST_SHARE = 0.20      # 20% of rows go to the test set

# Columns we keep after cleaning (the target y is kept so we can check it)
KEEP_COLS = ["row_id", "y", "label"] + NUMERIC + CATEGORICAL + ["campaign"]


def start_spark():
    """Start Spark on this laptop, using all its cores."""
    spark = (SparkSession.builder
             .master("local[*]")
             .appName("BankMarketing")
             .config("spark.sql.shuffle.partitions", "8")
             .config("spark.ui.showConsoleProgress", "false")
             .getOrCreate())
    spark.sparkContext.setLogLevel("ERROR")
    return spark


# ======================================================
# STEP 1: Read the data
# ======================================================
def read_raw(spark):
    df = (spark.read
          .option("header", True)             # first line has the column names
          .option("sep", detect_sep(DATA))    # the file uses ; or , (found automatically)
          .option("inferSchema", True)        # let Spark guess number or text
          .csv(DATA))
    # Spark cannot work with dots in column names, so replace '.' with '_'
    # Example: emp.var.rate  ->  emp_var_rate
    for name in df.columns:
        df = df.withColumnRenamed(name, name.replace(".", "_"))
    return df


def count_repeated_rows(raw):
    """Rows that are exactly the same in every column. We only REPORT them and keep them:
    there are very few, and two different customers can give the same answers, so we cannot
    be sure they are real duplicates."""
    total_rows = raw.count()
    extra_copies = total_rows - raw.dropDuplicates().count()
    return total_rows, extra_copies


# ======================================================
# STEP 2: Clean the data
# ======================================================
def clean(raw):
    # 2a. Give each row a number: 0, 1, 2, ... in file order.
    # coalesce(1) puts all rows in ONE partition first. Without it, the numbers depend on how many
    # pieces Spark cuts the file into (this depends on the computer's CPU cores), and then the
    # split would change from machine to machine.
    df = raw.coalesce(1).withColumn("row_id", F.monotonically_increasing_id())
    df = df.cache()          # keep the data in memory, so the ids do not change between steps
    df.count()

    # 2b. 'duration' is NOT kept: we only know it AFTER the call ends, so it would leak the
    #     answer (data leakage).
    df = df.drop("duration")

    # 2c. The target: yes -> 1.0, no -> 0.0 (Spark models need a number)
    df = df.withColumn("label", F.when(F.col("y") == "yes", 1.0).otherwise(0.0))

    # 2d. Mariam's feature rules (fixed rules, nothing is learned from the data):
    #     previously_contacted and pdays_clean (pdays = 999 means "never contacted", NOT 999 days),
    #     age_group and campaign_capped
    df = add_features(df)

    # 2e. Make all number columns the same type (double)
    for name in NUMERIC + ["campaign"]:
        df = df.withColumn(name, F.col(name).cast("double"))

    # 2f. Keep only the columns we need. The word 'unknown' is kept as its own category.
    return df.select(*KEEP_COLS)


# ======================================================
# STEP 3: Split into train and test
# ======================================================
def split_data(df):
    # We use the row_id to decide, so the split is EXACTLY the same on every computer
    # (laptop, Colab, teammate). hash() turns each row_id into a fixed number.
    # pmod(..., 100) makes it a number from 0 to 99.
    # If the number is below 20, the row goes to test (20%), otherwise to train.
    # Because the hash mixes the ids well, the yes-rate stays about 11% in both.
    bucket = F.pmod(F.hash("row_id"), F.lit(100))
    test = df.filter(bucket < int(TEST_SHARE * 100))
    train = df.filter(bucket >= int(TEST_SHARE * 100))
    return train, test


# ======================================================
# STEP 4: Build the preprocessing pipeline
# ======================================================
def build_pipeline():
    # (a) Fill empty numbers with the median
    filled_cols = [c + "_imp" for c in NUMERIC]
    imputer = Imputer(inputCols=NUMERIC, outputCols=filled_cols, strategy="median")

    # (b) Turn numbers into one vector, then scale (mean 0, spread 1)
    number_vector = VectorAssembler(inputCols=filled_cols, outputCol="num_raw")
    scaler = StandardScaler(inputCol="num_raw", outputCol="num_scaled",
                            withMean=True, withStd=True)

    # (c) Turn text categories into numbers, then one-hot columns
    #     Example: contact = cellular / telephone  ->  [1,0] / [0,1]
    stages = [imputer, number_vector, scaler]
    for c in CATEGORICAL:
        stages += [StringIndexer(inputCol=c, outputCol=c + "_idx", handleInvalid="keep"),
                   OneHotEncoder(inputCol=c + "_idx", outputCol=c + "_oh")]

    # (d) Put everything into one column called 'features'
    stages += [VectorAssembler(inputCols=["num_scaled"] + [c + "_oh" for c in CATEGORICAL],
                               outputCol="features")]
    return Pipeline(stages=stages)


# ======================================================
# prepare(): steps 1 to 4 in one call (this is what Mariam's and Shafia's models use)
# ======================================================
def prepare(spark):
    """Return (train, test, fitted_pipeline).
    train and test are the cleaned rows. Apply the pipeline with fitted_pipeline.transform(...).
    The pipeline is learned from the TRAIN rows only."""
    df = clean(read_raw(spark))
    train, test = split_data(df)
    fitted_pipeline = build_pipeline().fit(train)     # fit() learns from TRAIN only
    return train, test, fitted_pipeline


# ======================================================
# main(): the full script with checks and saved files
# ======================================================
def main():
    os.makedirs(RESULTS, exist_ok=True)
    spark = start_spark()

    print("Step 1: reading data")
    raw = read_raw(spark)
    total_rows, extra_copies = count_repeated_rows(raw)
    print("  rows:", total_rows)
    print("  repeated rows (extra copies):", extra_copies, "(reported, not deleted)")
    with open(os.path.join(RESULTS, "data_quality.txt"), "w", encoding="utf-8") as f:
        f.write(f"Rows read: {total_rows}\n")
        f.write(f"Repeated rows (extra copies): {extra_copies}\n")
        f.write("Decision: repeated rows are reported but not deleted.\n")

    print("Step 2: cleaning data")
    df = clean(raw)
    print("  target counts:")
    df.groupBy("y").count().show()

    print("Step 3: splitting into train and test")
    train, test = split_data(df)
    n_train, n_test = train.count(), test.count()
    print("  train rows:", n_train)
    print("  test rows:", n_test)

    # Safety checks: every row in exactly one part
    assert n_train + n_test == df.count(), "train + test must equal all rows"
    assert train.join(test, "row_id").count() == 0, "a row is in both parts"

    # Check the yes-rate in both parts (should be close to 11%)
    for part_name, part in [("train", train), ("test", test)]:
        rate = part.agg(F.avg("label")).first()[0]
        print(f"  {part_name} yes-rate: {rate:.3f}")

    # ---- Outlier check (TRAIN rows only). We only LOOK, we do not delete anything ----
    # Rule: a value is an outlier if it is more than 1.5 x IQR below Q1 or above Q3.
    # Q1 and Q3 are the 25% and 75% points. IQR = Q3 - Q1 = the spread of the middle half.
    import pandas as pd
    outlier_cols = ["age", "campaign", "pdays_clean", "previous", "emp_var_rate",
                    "cons_price_idx", "cons_conf_idx", "euribor3m", "nr_employed"]
    outlier_rows = []
    for c in outlier_cols:
        q1, q3 = train.approxQuantile(c, [0.25, 0.75], 0.0)  # 0.0 = exact answer
        iqr = q3 - q1
        low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        stats = train.agg(
            F.min(c).alias("min"),
            F.max(c).alias("max"),
            F.count(F.when((F.col(c) < low) | (F.col(c) > high), 1)).alias("n_outliers"),
            F.count(c).alias("n_values"),
        ).first()
        outlier_rows.append({
            "column": c, "min": stats["min"], "max": stats["max"],
            "lower_limit": round(low, 3), "upper_limit": round(high, 3),
            "n_outliers": stats["n_outliers"],
            "percent": round(100 * stats["n_outliers"] / stats["n_values"], 2),
        })
    outlier_table = pd.DataFrame(outlier_rows)
    outlier_table.to_csv(os.path.join(RESULTS, "outlier_report.csv"), index=False)
    print("  outlier check on train rows (nothing is removed):")
    print(outlier_table.to_string(index=False))
    print("  Note: pdays_clean counts only customers contacted before. For 'previous'")
    print("  most values are 0, so every value above 0 is flagged. This is expected.")

    # Save the ids (needed by the course checker, and read by Mariam's EDA)
    train.select("row_id").orderBy("row_id").toPandas().to_csv(
        os.path.join(RESULTS, "train_ids.csv"), index=False)
    test.select("row_id").orderBy("row_id").toPandas().to_csv(
        os.path.join(RESULTS, "test_ids.csv"), index=False)

    print("Step 4: building and fitting the pipeline (TRAIN only)")
    # IMPORTANT: fit() learns the medians, the scaling and the category lists.
    # We do this on TRAIN only, so the test data stays completely unseen.
    fitted_pipeline = build_pipeline().fit(train)

    print("Step 5: applying the pipeline and saving")
    # transform() only APPLIES what was learned. It does not learn anything new.
    train_ready = fitted_pipeline.transform(train)
    test_ready = fitted_pipeline.transform(test)
    keep = ["row_id", "y", "label", "features"]

    # Save the Spark plan of the prepared TEST data (course requirement)
    text_buffer = io.StringIO()
    with contextlib.redirect_stdout(text_buffer):
        test_ready.select(keep).explain(True)
    with open(os.path.join(RESULTS, "spark_plan.txt"), "w", encoding="utf-8") as f:
        f.write(text_buffer.getvalue())

    # Save the prepared data and the fitted pipeline. The models do not need these files
    # (they call prepare() themselves). On Windows, saving with Spark needs winutils.exe, so a
    # failure here only prints a warning.
    try:
        train_ready.select(keep).write.mode("overwrite").parquet(
            os.path.join(RESULTS, "train_prepared.parquet"))
        test_ready.select(keep).write.mode("overwrite").parquet(
            os.path.join(RESULTS, "test_prepared.parquet"))
        fitted_pipeline.write().overwrite().save(os.path.join(RESULTS, "preprocessing_pipeline"))
    except Exception as err:
        print("Warning: could not save the parquet files or the pipeline:", str(err)[:200])
        print("On Windows, put winutils.exe in C:\\hadoop\\bin. The rest of the project still works.")

    print("Done. Files are in the results folder.")
    spark.stop()


if __name__ == "__main__":
    main()
