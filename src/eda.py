"""
Mariam's part, step 1: exploratory data analysis (EDA).

Run:  python src/eda.py   (uses the training rows only)
Writes 5 figures to results/figures/ and prints the numbers behind each
finding, so every sentence in the report can be checked against the data.

EDA uses pandas (the file is small). It only LOOKS at the data; it never
fits anything, so it cannot leak test information into the model.
"""
import os
import sys
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import ROOT, load_raw, make_split

FIG = os.path.join(ROOT, "results", "figures")
os.makedirs(FIG, exist_ok=True)

df = load_raw()
train_ids, _ = make_split(df)
# EDA uses the TRAINING rows only, so the test rows play no part in any choice we make from the figures.
df = df[df["row_id"].isin(train_ids)].copy()
df = df.drop(columns=["duration"])            # leakage, see Zain's section 4.2
overall = df["subscribed"].mean()
print(f"training rows={len(df)}  overall yes-rate={overall:.3%}")

BLUE, GREY, RED = "#2c6fbb", "#b8b8b8", "#c0392b"


def rate_bar(ax, series_rate, series_n, title, order=None, rot=0):
    r = series_rate if order is None else series_rate.reindex(order)
    ax.bar(r.index.astype(str), r.values * 100, color=BLUE)
    ax.axhline(overall * 100, color=RED, ls="--", lw=1.2, label=f"overall {overall:.1%}")
    ax.set_ylabel("Subscribed (%)")
    ax.set_title(title, fontsize=11)
    ax.tick_params(axis="x", rotation=rot)
    ax.legend(frameon=False)


# ---- Figure 1: class balance and rate by month --------------------------------
months = ["mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]
g = df.groupby("month")["subscribed"].agg(["mean", "size"])
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
cnt = df["subscribed"].value_counts().sort_index()
ax[0].bar(["no", "yes"], cnt.values, color=[GREY, BLUE])
for i, v in enumerate(cnt.values):
    ax[0].text(i, v, f"{v:,}\n({v/len(df):.1%})", ha="center", va="bottom", fontsize=9)
ax[0].set_title("Fig 1a. The target is imbalanced", fontsize=11)
ax[0].set_ylim(0, cnt.max() * 1.18)
rate_bar(ax[1], g["mean"], g["size"], "Fig 1b. Yes-rate by month of call", order=months)
plt.tight_layout(); plt.savefig(os.path.join(FIG, "fig1_balance_and_month.png"), dpi=150); plt.close()
print("\n[Fig 1] yes-rate by month (n):")
print(g.reindex(months).assign(mean=lambda x: (x["mean"] * 100).round(1)).to_string())

# ---- Figure 2: previous campaign outcome -------------------------------------
df["previously_contacted"] = (df["pdays"] != 999).astype(int)
p = df.groupby("poutcome")["subscribed"].agg(["mean", "size"])
c = df.groupby("previously_contacted")["subscribed"].agg(["mean", "size"])
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
rate_bar(ax[0], p["mean"], p["size"], "Fig 2a. Yes-rate by outcome of previous campaign",
         order=["nonexistent", "failure", "success"])
rate_bar(ax[1], c["mean"].rename({0: "never contacted", 1: "contacted before"}), c["size"],
         "Fig 2b. Yes-rate: contacted in an earlier campaign?")
plt.tight_layout(); plt.savefig(os.path.join(FIG, "fig2_previous_campaign.png"), dpi=150); plt.close()
print("\n[Fig 2] by poutcome:"); print(p.assign(mean=(p["mean"] * 100).round(1)).to_string())
print("by previously_contacted:"); print(c.assign(mean=(c["mean"] * 100).round(1)).to_string())

# ---- Figure 3: customer profile (job, age band) -------------------------------
jr = df.groupby("job")["subscribed"].agg(["mean", "size"]).sort_values("mean", ascending=False)
df["age_band"] = pd.cut(df["age"], [0, 25, 35, 45, 55, 65, 120],
                        labels=["<=25", "26-35", "36-45", "46-55", "56-65", "65+"])
ar = df.groupby("age_band", observed=True)["subscribed"].agg(["mean", "size"])
fig, ax = plt.subplots(1, 2, figsize=(12, 4.3))
rate_bar(ax[0], jr["mean"], jr["size"], "Fig 3a. Yes-rate by job", rot=60)
rate_bar(ax[1], ar["mean"], ar["size"], "Fig 3b. Yes-rate by age band")
plt.tight_layout(); plt.savefig(os.path.join(FIG, "fig3_customer_profile.png"), dpi=150); plt.close()
print("\n[Fig 3] by job:"); print(jr.assign(mean=(jr["mean"] * 100).round(1)).to_string())
print("by age band:"); print(ar.assign(mean=(ar["mean"] * 100).round(1)).to_string())

# ---- Figure 4: economy (euribor3m) -------------------------------------------
# quartile bands: the rates are bunched (many calls at ~4.9, many below 2), so
# fixed-width bands leave some bands almost empty
df["euribor_band"] = pd.qcut(df["euribor3m"], 4, duplicates="drop").astype(str)
er = df.groupby("euribor_band")["subscribed"].agg(["mean", "size"])
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
rate_bar(ax[0], er["mean"], er["size"], "Fig 4a. Yes-rate by 3-month Euribor quartile", rot=15)
ax[1].boxplot([df.loc[df.subscribed == 0, "nr_employed"], df.loc[df.subscribed == 1, "nr_employed"]])
ax[1].set_xticklabels(["no", "yes"])
ax[1].set_title("Fig 4b. Employees (nr_employed) by outcome", fontsize=11)
plt.tight_layout(); plt.savefig(os.path.join(FIG, "fig4_economy.png"), dpi=150); plt.close()
print("\n[Fig 4] by euribor band:"); print(er.assign(mean=(er["mean"] * 100).round(1)).to_string())
print("median nr_employed  no/yes:", df.groupby("subscribed")["nr_employed"].median().to_dict())

# ---- Figure 5: correlations between numeric columns ---------------------------
num = ["age", "campaign", "previous", "previously_contacted", "emp_var_rate",
       "cons_price_idx", "cons_conf_idx", "euribor3m", "nr_employed", "subscribed"]
corr = df[num].corr()
fig, ax = plt.subplots(figsize=(7.5, 6.3))
im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
ax.set_xticks(range(len(num))); ax.set_xticklabels(num, rotation=60, ha="right", fontsize=8)
ax.set_yticks(range(len(num))); ax.set_yticklabels(num, fontsize=8)
for i in range(len(num)):
    for j in range(len(num)):
        ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=6.5)
fig.colorbar(im, shrink=0.8)
ax.set_title("Fig 5. Correlations between numeric columns", fontsize=11)
plt.tight_layout(); plt.savefig(os.path.join(FIG, "fig5_correlations.png"), dpi=150); plt.close()
print("\n[Fig 5] correlation with target:")
print(corr["subscribed"].drop("subscribed").sort_values().round(3).to_string())
print("euribor3m vs emp_var_rate:", round(corr.loc["euribor3m", "emp_var_rate"], 3),
      " euribor3m vs nr_employed:", round(corr.loc["euribor3m", "nr_employed"], 3))
