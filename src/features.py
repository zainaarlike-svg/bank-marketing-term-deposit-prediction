"""
Mariam's part, step 2: feature engineering.

Every new column here is a fixed rule applied row by row (no number is learned from the data),
so it is safe to apply before the split and cannot leak test information.
Anything that DOES learn from data (median, scaling, category lists) lives in the Spark Pipeline
in Zain's zain_preprocessing_simple.py (build_pipeline) and is fitted on training rows only.
"""
from pyspark.sql import functions as F

# Raw columns, by kind (duration is dropped: it is only known after the call, see Zain's section 4.2)
RAW_NUMERIC = ["age", "campaign", "previous", "pdays",
               "emp_var_rate", "cons_price_idx", "cons_conf_idx", "euribor3m", "nr_employed"]
RAW_CATEGORICAL = ["job", "marital", "education", "default", "housing", "loan",
                   "contact", "month", "day_of_week", "poutcome"]

# Columns after feature engineering
NUMERIC = ["age", "campaign_capped", "previous", "previously_contacted", "pdays_clean",
           "emp_var_rate", "cons_price_idx", "cons_conf_idx", "euribor3m", "nr_employed"]
CATEGORICAL = RAW_CATEGORICAL + ["age_group"]


def add_features(df):
    return (df
            # Fig 2: pdays = 999 means "never contacted before", not 999 days.
            # Two honest columns replace it: a 0/1 flag and the real number of days (null if never).
            .withColumn("previously_contacted", F.when(F.col("pdays") == 999, 0.0).otherwise(1.0))
            .withColumn("pdays_clean", F.when(F.col("pdays") == 999, F.lit(None).cast("double"))
                                        .otherwise(F.col("pdays").cast("double")))
            # Fig 3b: the yes-rate is not a straight line in age (high for <=25 and 65+, low in the middle),
            # so a plain numeric age cannot express it. Age groups can.
            .withColumn("age_group",
                        F.when(F.col("age") <= 25, "up_to_25")
                         .when(F.col("age") <= 35, "26_35")
                         .when(F.col("age") <= 55, "36_55")
                         .when(F.col("age") <= 65, "56_65")
                         .otherwise("over_65"))
            # campaign (calls to this customer) has a long tail (max 56). Capping at 10 stops a few
            # extreme rows from dominating the scaler. A fixed rule, not a learned limit.
            .withColumn("campaign_capped", F.least(F.col("campaign").cast("double"), F.lit(10.0))))
