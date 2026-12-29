"""
Mariam's part, step 3: one machine-learning model trained with Spark MLlib.

Run:  python src/model_spark.py      (after zain_preprocessing_simple.py)

What it does, in order
  1. gets the cleaned train and test rows and the fitted preprocessing Pipeline from Zain's
     prepare() (same cleaning, same split, same features for every model in the project)
  2. checks that this split is the one saved in results/train_ids.csv and test_ids.csv
  3. trains a Spark MLlib LogisticRegression with class weights (the 'yes' class is only 11%)
  4. scores the test rows with macro F1 (the primary metric in project.json), with a 95% bootstrap
     interval, next to a majority-class baseline
  5. saves results/mariam_model_metrics.csv, results/mariam_coefficients.csv, results/mariam_spark_plan.txt
"""

import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))          # the project folder, where Zain's script lives

import zain_preprocessing_simple as zp              # Zain's cleaning, split and pipeline
from pyspark.sql import functions as F
from pyspark.ml.classification import LogisticRegression
from sklearn.metrics import f1_score

from common import RESULTS, SEED, make_split
from features import NUMERIC, CATEGORICAL

BOOTSTRAP = 1000
METRIC = "f1_macro"
os.makedirs(RESULTS, exist_ok=True)

# ------------------------------------------------------------------ 1. cleaned rows and the pipeline (Zain)
spark = zp.start_spark()
train, test, prep = zp.prepare(spark)       # the pipeline is fitted on the TRAINING rows only

# ------------------------------------------------------------------ 2. same split as the saved id files
saved_train, saved_test = make_split()
assert set(r["row_id"] for r in test.select("row_id").collect()) == set(saved_test.tolist()), \
    "the Spark split is not the split saved in results/test_ids.csv"
print(f"train rows: {train.count()}  test rows: {test.count()}")

train_p = prep.transform(train)
test_p = prep.transform(test)

with open(os.path.join(RESULTS, "mariam_spark_plan.txt"), "w", encoding="utf-8") as fh:
    fh.write(test_p._jdf.queryExecution().toString())          # contains "Physical Plan"

# ------------------------------------------------------------------ 3. the Spark MLlib model
# Class weights: each 'yes' row counts more, each 'no' row less, so the two classes weigh the same in total.
# Weights are computed from the TRAINING rows only.
n = train.count()
n_pos = train.filter(F.col("label") == 1.0).count()
w_pos, w_neg = n / (2.0 * n_pos), n / (2.0 * (n - n_pos))
train_w = train_p.withColumn("w", F.when(F.col("label") == 1.0, w_pos).otherwise(w_neg))

lr = LogisticRegression(featuresCol="features", labelCol="label", weightCol="w",
                        regParam=0.01, elasticNetParam=0.0, maxIter=100)
model = lr.fit(train_w)

pred = (model.transform(test_p).select("row_id", "label", "prediction").toPandas()
        .sort_values("row_id"))
y_true = pred["label"].to_numpy()
y_hat = pred["prediction"].to_numpy()


# ------------------------------------------------------------------ 4. evaluation
def score(y, yhat):
    return f1_score(y, yhat, average="macro", zero_division=0)


def bootstrap(y, yhat, b=BOOTSTRAP):
    r = np.random.default_rng(SEED)
    m = len(y)
    vals = [score(y[i], yhat[i]) for i in (r.integers(0, m, m) for _ in range(b))]
    return np.percentile(vals, [2.5, 97.5])


majority = float(pd.Series(train.select("label").toPandas()["label"]).mode()[0])
runs = {"majority_class": ("baseline", "other", np.full(len(y_true), majority)),
        "spark_logistic_weighted": ("linear", "spark", y_hat)}
rows = []
for name, (family, engine, yh) in runs.items():
    lo, hi = bootstrap(y_true, yh)
    rows.append({"model": name, "family": family, "engine": engine, "metric": METRIC,
                 "value": round(score(y_true, yh), 4), "ci_low": round(lo, 4), "ci_high": round(hi, 4)})
met = pd.DataFrame(rows)
met.to_csv(os.path.join(RESULTS, "mariam_model_metrics.csv"), index=False)
print(met.to_string(index=False))

# ------------------------------------------------------------------ 5. which features matter (for the report)
# category names, in the same order the Pipeline wrote them (labels by frequency; the extra 'unseen' slot is dropped)
idx_models = [s for s in prep.stages if type(s).__name__ == "StringIndexerModel"]
names = list(NUMERIC)
for c, im in zip(CATEGORICAL, idx_models):
    names += [f"{c}={lab}" for lab in im.labelsArray[0]]
coef = np.array(model.coefficients.toArray())
if len(names) == len(coef):
    out = (pd.DataFrame({"feature": names, "coefficient": coef})
           .assign(abs_coef=lambda d: d["coefficient"].abs())
           .sort_values("abs_coef", ascending=False).drop(columns="abs_coef"))
    out.to_csv(os.path.join(RESULTS, "mariam_coefficients.csv"), index=False)
    print("\nlargest coefficients:\n", out.head(10).to_string(index=False))
else:
    print(f"(coefficient names skipped: {len(names)} names but {len(coef)} coefficients)")

spark.stop()
