# Bank Marketing project: how the parts fit together

Predict whether a bank customer subscribes to a term deposit, using only information known BEFORE the call.
Primary metric: macro F1 (registered in project.json).

## Run everything
1. Install Java 17 or 21, then: `pip install pyspark==3.5.3 pandas numpy scikit-learn matplotlib`
2. Put `bank-additional-full.csv` in `data/` (comma or semicolon version, both work)
3. `python run_all.py`   (about 4 minutes, fixed seeds, the same numbers every time)

On Windows, Spark also needs `winutils.exe` and `hadoop.dll` in `C:\hadoop\bin` to SAVE parquet files.
If they are missing, the script prints a warning and everything else still runs.

## Who owns what and how the files connect
| Step | File | Owner | Uses |
|---|---|---|---|
| 1 | `zain_preprocessing_simple.py` | Zain | `src/features.py` (Mariam's rules). Writes the split ids, spark_plan.txt, outlier and quality reports. Its `prepare()` is used by steps 3 and 4 |
| 2 | `src/eda.py` | Mariam | `results/train_ids.csv` (training rows only) |
| 3 | `src/model_spark.py` | Mariam | `prepare()` from step 1. Spark logistic regression, coefficients |
| 4 | `src/models.py` | Shafia | `prepare()` from step 1. Baseline, Spark logistic regression, Spark GBT, scikit-learn boosting |
| 5 | `src/evaluation.py` | Shafia | test predictions from step 4. Writes `results/metrics.csv`, comparison, Figure 6 |

There is ONE cleaning, ONE split and ONE pipeline (Zain's), so every model sees the same rows and features.

## Files the checker reads
`results/metrics.csv`, `results/train_ids.csv`, `results/test_ids.csv`, `results/spark_plan.txt`, `project.json`, `report.pdf`, `slides.pdf`.

## Notes
`MARIAM_SECTION_NOTES.md` and `SHAFIA_SECTION_NOTES.md` hold each member's explanations and viva questions.
`report.pdf` and `slides.pdf` are drafts of the final report and slides built from the real results. Read them, change
what you want, and be able to explain every number.
