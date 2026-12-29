"""
Shafia's part, step 1: the machine-learning models.

Run:  python src/models.py        (after Zain's script has made results/train_ids.csv and test_ids.csv)

Trains every model of the project on the SAME rows and the SAME features, and saves each model's
predictions on the test rows, so that evaluation.py can score them all in one place.

  model                     family          engine    who
  majority_class            baseline        other     the trivial baseline: always say "no"
  spark_logistic_weighted   linear          spark     Mariam's model, same settings as src/model_spark.py
  spark_gbt_weighted        tree ensemble   spark     gradient-boosted trees, Spark MLlib
  sklearn_hist_gb_weighted  tree ensemble   sklearn   gradient boosting in scikit-learn, as a check
                                                      that does not depend on Spark

Steps, in order
  1. get the cleaned train and test rows and the fitted preprocessing Pipeline from Zain's prepare()
     (it drops 'duration', adds row_id, uses Mariam's feature rules, splits by a hash of row_id and
     fits the Pipeline on the TRAINING rows only: the same rows and features for every model)
  2. check that this split is the one saved in results/train_ids.csv and test_ids.csv
  3. train the models, all with class weights computed from the training rows only
  4. save results/test_predictions.csv  (one row per test row: label, prediction and P(yes) per model)
         results/model_info.csv        (family and engine of each model, read by evaluation.py)
         results/gbt_feature_importance.csv
"""
import os
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))          # the project folder, where Zain's script lives

import zain_preprocessing_simple as zp              # Zain's cleaning, split and pipeline
from pyspark.sql import functions as F
from pyspark.ml.classification import LogisticRegression, GBTClassifier
from pyspark.ml.functions import vector_to_array
from sklearn.ensemble import HistGradientBoostingClassifier

from common import RESULTS, SEED, make_split
from features import NUMERIC, CATEGORICAL

os.makedirs(RESULTS, exist_ok=True)
t0 = time.time()

# ------------------------------------------------------------------ 1. cleaned rows and the pipeline (Zain)
spark = zp.start_spark()
train, test, prep = zp.prepare(spark)       # the pipeline is fitted on the TRAINING rows only

# ------------------------------------------------------------------ 2. same split as the saved id files
saved_train, saved_test = make_split()
assert set(r["row_id"] for r in test.select("row_id").collect()) == set(saved_test.tolist()), \
    "the Spark split is not the split saved in results/test_ids.csv"
train, test = train.cache(), test.cache()
n_train, n_test = train.count(), test.count()
print(f"train rows: {n_train}  test rows: {n_test}")

# ------------------------------------------------------------------ 3. class weights and prepared rows
# Class weights: every 'yes' row counts n/(2*n_yes), every 'no' row n/(2*n_no), so the two classes
# weigh the same in total. Computed from the TRAINING rows only.
n_pos = train.filter(F.col("label") == 1.0).count()
w_pos, w_neg = n_train / (2.0 * n_pos), n_train / (2.0 * (n_train - n_pos))
print(f"class weights: yes {w_pos:.3f}, no {w_neg:.3f}")
train_p = (prep.transform(train)
           .withColumn("w", F.when(F.col("label") == 1.0, w_pos).otherwise(w_neg)).cache())
test_p = prep.transform(test).cache()

# The test rows in a fixed order (by row_id). Every model's predictions are lined up on this.
out = test_p.select("row_id", "label").toPandas().sort_values("row_id").reset_index(drop=True)


def spark_predictions(model, name):
    """Score the test rows with a fitted Spark model; add the 0/1 prediction and P(yes) to `out`."""
    p = (model.transform(test_p)
         .select("row_id", "prediction", vector_to_array("probability")[1].alias("p_yes"))
         .toPandas().sort_values("row_id").reset_index(drop=True))
    assert (p["row_id"].to_numpy() == out["row_id"].to_numpy()).all(), "test rows out of order"
    out["pred_" + name] = p["prediction"].astype(int)
    out["prob_" + name] = p["p_yes"].round(6)


# ------------------------------------------------------------------ 4. the models
info = []

# Baseline: the majority class of the TRAINING rows ("no"). It has no probability.
majority = int(round(train.agg(F.avg("label")).first()[0] >= 0.5))
out["pred_majority_class"] = majority
info.append(("majority_class", "baseline", "other"))

# Model 1, linear, Spark MLlib: Mariam's logistic regression, unchanged.
lr = LogisticRegression(featuresCol="features", labelCol="label", weightCol="w",
                        regParam=0.01, elasticNetParam=0.0, maxIter=100).fit(train_p)
spark_predictions(lr, "spark_logistic_weighted")
info.append(("spark_logistic_weighted", "linear", "spark"))
print(f"logistic regression done ({time.time() - t0:.0f}s)")

# Model 2, tree ensemble, Spark MLlib: gradient-boosted trees.
# 100 small trees (depth 4), each one corrects the errors of the trees before it.
# Trees can find what a straight line cannot: the U-shape in age, the month effects,
# and combinations such as 'previous success AND low euribor'. No subsampling, so with a fixed
# seed the result is the same on every run.
gbt = GBTClassifier(featuresCol="features", labelCol="label", weightCol="w",
                    maxIter=100, maxDepth=4, stepSize=0.1, subsamplingRate=1.0,
                    seed=SEED).fit(train_p)
spark_predictions(gbt, "spark_gbt_weighted")
info.append(("spark_gbt_weighted", "tree ensemble", "spark"))
print(f"gradient-boosted trees done ({time.time() - t0:.0f}s)")

# Model 3, tree ensemble, scikit-learn, on exactly the same prepared features and weights.
# If it agrees with the Spark GBT, the result does not depend on the engine.
def to_numpy(sdf, cols):
    p = sdf.select("row_id", vector_to_array("features").alias("x"), *cols).toPandas()
    p = p.sort_values("row_id").reset_index(drop=True)
    return p, np.vstack(p["x"].to_numpy())


tr_pd, X_train = to_numpy(train_p, ["label", "w"])
te_pd, X_test = to_numpy(test_p, ["label"])
hgb = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1, max_depth=None,
                                     random_state=SEED, early_stopping=False)
hgb.fit(X_train, tr_pd["label"].to_numpy(), sample_weight=tr_pd["w"].to_numpy())
out["pred_sklearn_hist_gb_weighted"] = hgb.predict(X_test).astype(int)
out["prob_sklearn_hist_gb_weighted"] = hgb.predict_proba(X_test)[:, 1].round(6)
info.append(("sklearn_hist_gb_weighted", "tree ensemble", "sklearn"))
print(f"scikit-learn boosting done ({time.time() - t0:.0f}s)")

# ------------------------------------------------------------------ 5. save
out["label"] = out["label"].astype(int)
out.to_csv(os.path.join(RESULTS, "test_predictions.csv"), index=False)
pd.DataFrame(info, columns=["model", "family", "engine"]).to_csv(
    os.path.join(RESULTS, "model_info.csv"), index=False)

# Which features the Spark GBT used most (for the report). Names in the order the Pipeline wrote
# them, as in Mariam's coefficient table.
idx_models = [s for s in prep.stages if type(s).__name__ == "StringIndexerModel"]
names = list(NUMERIC)
for c, im in zip(CATEGORICAL, idx_models):
    names += [f"{c}={lab}" for lab in im.labelsArray[0]]
imp = gbt.featureImportances.toArray()
if len(names) == len(imp):
    (pd.DataFrame({"feature": names, "importance": imp.round(5)})
       .sort_values("importance", ascending=False)
       .to_csv(os.path.join(RESULTS, "gbt_feature_importance.csv"), index=False))
    print("\nGBT, most used features:")
    print(pd.read_csv(os.path.join(RESULTS, "gbt_feature_importance.csv")).head(10).to_string(index=False))
else:
    print(f"(importance names skipped: {len(names)} names but {len(imp)} importances)")

print(f"\nsaved results/test_predictions.csv ({len(out)} test rows) in {time.time() - t0:.0f}s")
spark.stop()
