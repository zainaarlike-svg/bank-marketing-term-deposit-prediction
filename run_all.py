"""
Bank Marketing project: runs everything, from the raw data file to results/, with no manual steps.

    python run_all.py

Steps (each is its own script, so each member can run and explain their own part):
  1. zain_preprocessing_simple.py   Zain    cleaning, the train/test split (results/train_ids.csv,
                                            results/test_ids.csv), outlier check, Spark pipeline,
                                            results/spark_plan.txt
  2. src/eda.py                     Mariam  the EDA figures (training rows only)
  3. src/model_spark.py             Mariam  Spark MLlib logistic regression and its coefficients
  4. src/models.py                  Shafia  all models on the same rows and features: baseline,
                                            Spark logistic regression, Spark GBT, scikit-learn boosting
  5. src/evaluation.py              Shafia  results/metrics.csv with 95% bootstrap intervals and the
                                            model comparison

Every random choice uses a fixed seed (SEED = 42 in src/common.py), and the split is a hash of
row_id, so the same numbers come out on every run.
"""
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)                                     # every script reads data/ and writes results/ from here

env = dict(os.environ)
env.setdefault("PYSPARK_PYTHON", sys.executable)  # Windows: tell Spark which Python to start
env.setdefault("PYSPARK_DRIVER_PYTHON", sys.executable)
env.setdefault("MPLBACKEND", "Agg")                # figures are saved, never shown

STEPS = [
    ("1/5 preprocessing and split (Zain)", "zain_preprocessing_simple.py"),
    ("2/5 exploratory analysis (Mariam)", os.path.join("src", "eda.py")),
    ("3/5 Spark logistic regression (Mariam)", os.path.join("src", "model_spark.py")),
    ("4/5 all models (Shafia)", os.path.join("src", "models.py")),
    ("5/5 evaluation and comparison (Shafia)", os.path.join("src", "evaluation.py")),
]

if not os.path.exists(os.path.join("data", "bank-additional-full.csv")):
    sys.exit("data/bank-additional-full.csv not found. Download it from "
             "https://archive.ics.uci.edu/dataset/222/bank+marketing and put it in data/.")

start = time.time()
for title, script in STEPS:
    print(f"\n{'=' * 70}\n{title}: python {script}\n{'=' * 70}", flush=True)
    t = time.time()
    result = subprocess.run([sys.executable, script], cwd=HERE, env=env)
    if result.returncode != 0:
        sys.exit(f"\nSTOPPED: {script} failed (exit code {result.returncode}). Fix it and run again.")
    print(f"-- finished in {time.time() - t:.0f} s", flush=True)

print(f"\nAll done in {time.time() - start:.0f} s. The checker reads results/metrics.csv, "
      "results/train_ids.csv, results/test_ids.csv and results/spark_plan.txt.")
