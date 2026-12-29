# Shafia's section: machine-learning models, evaluation and model comparison

## Files
| File | What it does |
|---|---|
| `src/models.py` | Trains every model on the SAME split and the SAME features. It gets the cleaned rows and the fitted Spark Pipeline from Zain's `prepare()` (Mariam's `features.py` rules are used inside it), so there is only ONE pipeline in the project. Saves each model's test predictions to `results/test_predictions.csv`. |
| `src/evaluation.py` | Scores every model on macro F1 with a 95% bootstrap interval → `results/metrics.csv` (the checker's file). Also the paired comparison, the extra metrics and Fig 6. Fits nothing. |
| `run_all.py` | The entry point. Runs Zain's script, Mariam's two scripts, then the two above, in order, and stops if one fails. |

## The models
| model | family | engine | settings |
|---|---|---|---|
| `majority_class` | baseline | other | always "no" (the training majority) |
| `spark_logistic_weighted` | linear | spark | **Mariam's model**, the same settings as `src/model_spark.py` (regParam 0.01, class weights) |
| `spark_gbt_weighted` | tree ensemble | spark | Spark MLlib GBTClassifier, 100 trees of depth 4, step 0.1, class weights, seed 42 |
| `sklearn_hist_gb_weighted` | tree ensemble | sklearn | HistGradientBoostingClassifier, 200 trees, the same features and the same weights |

All models use the same class weights (yes rows count n/(2·n_yes), no rows n/(2·n_no), from training rows only) and predict "yes" when P(yes) > 0.5.

## How to run
1. `pip install pyspark==3.5.3 pandas numpy scikit-learn matplotlib`, Java 17 or 21
2. `python run_all.py`  (takes a few minutes; GBT is the slowest step)
3. `python check_project.py . --rerun`  (the official checker from LMS; it is not in this folder). `report.pdf` and `slides.pdf` are included now, so G1 can pass.
4. Open `results/comparison.txt` and copy its numbers into the report.

## About the data file
The copy in `data/` uses commas (the UCI original uses `;`) so the course checker can count the columns. All code now finds the separator by itself (`detect_sep` in `src/common.py`, used by Zain's script too), so either file works and gives the same split.

## Results (from the full run, copy any number from `results/comparison.txt`)

| model | macro F1 | 95% interval |
|---|---|---|
| sklearn_hist_gb_weighted | 0.6929 | 0.6789 to 0.7053 |
| spark_gbt_weighted | 0.6842 | 0.6698 to 0.6961 |
| spark_logistic_weighted | 0.6742 | 0.6609 to 0.6858 |
| majority_class | 0.4690 | 0.4671 to 0.4710 |

Careful with two sentences: scikit-learn boosting is ahead of Spark boosting by 0.009 (paired interval +0.002 to +0.015, excludes 0), so say "close, but slightly higher", not "practically the same". The tree models beat the logistic regression by about 1 to 2 points (+0.010 and +0.019), not 2 to 3.

---

## Text for the report (fill in the [numbers] from `results/comparison.txt`)

### Models
We compare a linear model with a tree ensemble, plus a trivial baseline. The linear model is a Spark MLlib logistic regression (see Mariam's section). It is fast, and its coefficients can be read. Its weakness is that it adds up one effect per feature. The EDA showed effects that are not straight lines: the U-shape in age (Fig 3), the strong month effects (Fig 1), and the economic columns that only matter at low Euribor (Fig 4). Gradient-boosted trees can learn these shapes and combinations without us writing them by hand. So the second family is a Spark MLlib GBTClassifier (100 trees, depth 4). To check that the result does not depend on Spark, the same features and weights are also given to scikit-learn's HistGradientBoostingClassifier. All models use the same Spark Pipeline, which is fitted on training rows only. They also use the same class weights, computed from the training rows, so the 11% "yes" class counts as much as the "no" class. The baseline always predicts the training majority ("no").

### Evaluation
The primary metric is macro F1, registered in `project.json` before any results were seen. Accuracy would be misleading here: the baseline gets 88% accuracy by never saying "yes". Each model is scored on the 8,180 test rows. Its 95% interval comes from 1,000 bootstrap resamples of the test rows, with seed 42. All models are scored on the **same** resamples, so differences between models can be bootstrapped too (a paired comparison).

Results: [table from metrics.csv] and Fig 6 (`results/figures/fig6_model_intervals.png`).

### Comparison (T6)
Every model beats the majority baseline by a wide margin. The best model is [best], with macro F1 [x] against 0.469, and the paired 95% interval of the difference is far from 0.

**The two best models**, [best] ([lo–hi]) and [second] ([lo–hi]), have intervals that **[overlap / do not overlap]**. The paired difference is [d] (95% interval [lo] to [hi]). [If it contains 0:] So we cannot say one is better than the other: the gap is smaller than the uncertainty in the estimates. Spark GBT and scikit-learn boosting give practically the same answer, so the result does not depend on the engine.

**Linear against tree ensemble:** the best tree model ([x]) against the logistic regression ([y]). The separate intervals [overlap slightly / do not overlap]. The paired interval of the difference, [lo] to [hi], [does not contain 0]. So the tree ensemble is better by more than the uncertainty. Note that overlapping separate intervals do not prove "no difference". Both models are scored on the same test rows, so their errors move together, and the paired interval is the sharper test.

What this means: the gain from trees is real but modest (about 2 to 3 points of macro F1). The trees find the non-linear patterns from the EDA, but the logistic regression is easier to explain to the bank. The tree models still miss about a third of the "yes" customers (recall for yes ≈ 0.64 to 0.66), and only about 1 in 3 of their "yes" predictions are right (precision ≈ 0.37 to 0.39; see `results/extra_metrics.csv`).

### Reflection (T7)
What went wrong / limitations
1. **Threshold fixed at 0.5.** With class weights, 0.5 gives high recall for "yes" but low precision. A threshold chosen on a validation part of the TRAINING rows could raise macro F1. My scikit-learn check suggests about +0.03. We did not do this, to keep every model on the same rule.
2. **The random split ignores time.** The data runs from May 2008 to November 2010, and the economic columns (`euribor3m`, `nr_employed`) mostly describe *when* the call was made. A random split lets the model learn from calls in the same months as the test calls. A split by time (train on early calls, test on later ones) would be more honest for a bank that wants to predict future campaigns. We expect it to give a lower score.
3. **Small hyperparameter search.** The GBT settings (100 trees, depth 4) were chosen by hand, not by cross-validation on the training rows. Spark's `CrossValidator` could tune `maxDepth`, `maxIter` and `stepSize`.
4. **Rare categories.** `default = yes` has 3 rows and `education = illiterate` has 18, so the models learn little from them.

What the data cannot tell us
- **Why** a customer subscribes. These are associations, not causes. A high yes-rate in March does not mean calling everyone in March would work.
- How the model would do in a different economy. Almost all "yes" answers come from the low-Euribor period after 2008.
- `duration` was removed (leakage), so the model cannot use how the call went, only what was known before it.

---

## Questions to be ready for at the viva (your own area)
- **What does `models.py` do, block by block?** Gets the cleaned rows and the Pipeline (fitted on train only) from Zain's `prepare()` → checks the split equals the saved id files → computes class weights from train → trains LR, GBT and scikit-learn boosting → saves the test predictions.
- **Why GBT as the second family?** EDA shows non-linear patterns (age U-shape, months, Euribor). Trees learn these and their combinations. Logistic regression needs them written by hand.
- **How does GBT work?** It builds trees one after another. Each new tree is fitted to the errors (gradients of the loss) of the trees so far, and its output is added with a small step (0.1). Depth 4 lets a tree combine up to 4 features.
- **Why also scikit-learn?** It is a check that the result does not depend on the engine. Same features, same weights, about the same score.
- **Why class weights?** Without them, a model can score 88% accuracy by mostly saying "no", and macro F1 would be poor. The weights make both classes count equally.
- **How is the interval made?** Resample the 8,180 test rows with replacement, score, repeat 1,000 times, and take the 2.5% and 97.5% points. Seed 42, so the result is the same every run.
- **Why paired?** All models are scored on the same resamples, so we can bootstrap the *difference*. That is a sharper test than checking whether two separate intervals overlap.
- **Why macro F1 and not accuracy?** Classes are 89/11. Accuracy rewards saying "no". Macro F1 gives the yes class equal weight.
- **Is anything fitted on test rows?** No. The Pipeline, the weights and the models use training rows only. `evaluation.py` only scores.

### Live-change predictions
- **Remove class weights** → recall for yes falls a lot, precision rises. Macro F1 most likely **drops** for LR (the model says "no" much more often at 0.5). GBT may drop less.
- **GBT maxDepth 4 → 2** → simpler trees, fewer feature combinations. Small **drop** (about 0.01).
- **GBT maxIter 100 → 20** → fewer trees, underfits a little. Small **drop**.
- **Remove `euribor3m`** → very small change, because `emp_var_rate` and `nr_employed` carry the same information (correlation 0.95 to 0.97).
- **Remove `poutcome` and `previously_contacted`** → noticeable **drop**, because previous success is one of the strongest signals (64.8% yes, Fig 2).
- **Test share 20% → 30%** → about the same score, a **narrower** interval (more test rows), slightly less training data.
- **Bootstrap 1000 → 200** → the same point values, the interval ends move a little.
