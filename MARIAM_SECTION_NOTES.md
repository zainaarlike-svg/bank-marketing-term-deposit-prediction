# Mariam's section: EDA, feature engineering, one Spark MLlib model

## Files
| File | What it does |
|---|---|
| `src/common.py` | Reads the raw file, adds `row_id`, and reads the group's ONE shared split from `results/train_ids.csv` and `results/test_ids.csv` (made by Zain's script, hash of `row_id`, 80/20) |
| `src/eda.py` | Makes 5 figures in `results/figures/` using the **training rows only** |
| `src/features.py` | Feature engineering (fixed rules, nothing learned from data) |
| `src/model_spark.py` | Gets the data and the pipeline from Zain's `prepare()`, then trains the Spark MLlib LogisticRegression + macro F1 with bootstrap interval |

## How to run
1. Python 3.10-3.12, Java 17 or 21, then `pip install pyspark==3.5.3 pandas numpy scikit-learn matplotlib`
2. Put `bank-additional-full.csv` in `data/`
3. `python src/eda.py`  then  `python src/model_spark.py`

Both scripts have been run. `model_spark.py` runs on Spark and gives the numbers in the next paragraph.

IMPORTANT: run Zain's preprocessing script FIRST. It creates `results/train_ids.csv` and `results/test_ids.csv`, which every script in this folder reads. The EDA findings below were first written for an older split (32,950 training rows). With the shared split there are 33,008 training rows, so the percentages move slightly. Re-run `src/eda.py` and copy the printed numbers into the report before submitting.

Spark result on the shared split (33,008 train, 8,180 test, with Zain's pipeline): macro F1 **0.6742** (95% interval 0.6609 to 0.6858) against **0.4690** for the majority baseline. The intervals do not overlap, so the model clearly beats the baseline. (The older split gave 0.6561.)

## EDA findings (first written on the older split; re-check each number after re-running eda.py)
- **Fig 1** The target is imbalanced (88.7% no). Yes-rate depends strongly on month: May 6.5% (11,017 calls), but March 51%, September 45%, October 45%, December 49% (each under 550 calls). Few calls in those months, so treat with care.
- **Fig 2** Customers who said yes in an earlier campaign (`poutcome = success`) say yes 64.6% of the time, against 8.9% for those never contacted. 63.4% for anyone contacted before. Only 3.7% of customers were contacted before.
- **Fig 3** Retired (25.7%) and student (32.2%) have the highest rates; blue-collar the lowest (7.0%). By age the pattern is U-shaped: 21% at 25 or under, 8.5% at 36-45, 49% at over 65. A straight line in age cannot capture this.
- **Fig 4** Low 3-month Euribor goes with a high yes-rate: 25.7% in the lowest quartile, 5.0-5.4% in the top two. `nr_employed` is lower for yes customers (median 5099 vs 5196).
- **Fig 5** Strongest correlations with the target: `nr_employed` -0.36, `euribor3m` -0.31, `emp_var_rate` -0.30, `previously_contacted` +0.32. The three economic columns are almost the same thing (correlation 0.95 to 0.97), so they carry one piece of information, not three. They describe WHEN the call was made, not who was called.

## Feature engineering (all in `features.py`, each linked to a figure)
| New column | Why |
|---|---|
| `previously_contacted` (0/1) and `pdays_clean` | `pdays = 999` means "never contacted", not 999 days (Fig 2) |
| `age_group` (5 groups) | Yes-rate is U-shaped in age (Fig 3) |
| `campaign_capped` (max 10) | `campaign` has a long tail (max 56) |

These are fixed rules, so they can be applied before the split. Anything that learns from data (median, scaling, category lists) is inside the Spark Pipeline and fitted on training rows only. That is requirement T3.

## The model
Spark MLlib `LogisticRegression`, with class weights so the 11% "yes" class counts as much as the 89% "no" class (weights computed from training rows only). Predicts "yes" when the probability is above 0.5. Primary metric: macro F1, as in `project.json`.

Check with scikit-learn (same features, same split, NOT the Spark result): macro F1 about 0.67 against 0.47 for the majority baseline. Expect the Spark number to be in that area.

## Questions to be ready for at the viva
- **Why is `duration` removed?** Known only after the call (leakage).
- **Why fit the pipeline on training rows only?** If the test rows influenced the median, scaler or category list, the test score would be too good.
- **What does `pdays_clean` do with the 999 rows?** Null, then filled with the training median by the Imputer. Safe because `previously_contacted` carries the real information.
- **Why class weights?** Without them the model would mostly say "no" and macro F1 would be low.
- **Why LogisticRegression?** Fast, can be explained, coefficients can be read.
- **Live change examples:** remove `euribor3m` (the economic columns overlap, so the drop should be small); change `regParam` (larger = more shrinkage); use a time-based split (expect a lower score, see Zain's section 9).
- **Lazy evaluation:** nothing runs until an action such as `count()` or `toPandas()`; `fit()` on the Pipeline triggers the learning.

## Joining with the group
- The group uses ONE split: Zain's (33,008 train / 8,180 test). This code only reads his id files and never writes them. Mariam's spark plan is saved as `results/mariam_spark_plan.txt`, so it does not overwrite Zain's `results/spark_plan.txt`.
- `results/mariam_model_metrics.csv` holds the baseline and Spark rows. Shafia's models must go into the same final `results/metrics.csv` (columns: model, family, engine, metric, value, ci_low, ci_high), and `run_all.py` must call everything with no manual steps.
- Remember a second model family is needed besides Spark logistic regression (G5), plus the report and slides (G1).


## Notes for the report
- `default=yes` has a large coefficient, but only 3 rows in the whole file have `default = yes` (and 18 have `education = illiterate`). Do not read meaning into those coefficients.
- The model predicts yes above probability 0.5. A threshold chosen on a validation part of the TRAINING rows may raise macro F1; never choose it on the test rows.
- `campaign` is capped at 10 for the models. Zain's data section keeps outliers in the cleaned data and does not delete rows, so say this once, the same way, in both sections.
