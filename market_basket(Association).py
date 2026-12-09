"""
Task 3 - ASSOCIATION RULES: Product Recommendation System (UCI Online Retail)

Sections follow the doctor's sheet:
  A dataset | B preprocessing | C train/test split | D predict new values
  E predicted vs actual | F metrics (Support, Confidence, Lift) | G visualizations

Run from the project root (next to data_loader.py), cell by cell using the "# %%" markers
or run the whole file. Charts and tables are saved in outputs/.
"""
# %% 0. Imports & settings
import time
import warnings
warnings.filterwarnings("ignore")
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from mlxtend.frequent_patterns import apriori, association_rules
from data_loader import load_retail

OUT = Path("outputs")
OUT.mkdir(exist_ok=True)

RANDOM_STATE = 42
COUNTRY = "United Kingdom"   # most of the sales; keeps the data small enough for a laptop
TOP_ITEMS = 150              # keep only the most frequent products (speed + memory)
MIN_SUPPORT = 0.02           # lower (0.01) = more rules but slower
MIN_CONFIDENCE = 0.30
MIN_LIFT = 1.2
MAX_LEN = 3                  # max items in an itemset (antecedent + consequent)
ALGORITHM = "apriori"        # "apriori" or "fpgrowth" (same rules, fpgrowth is faster)
OUTLIER_PCT = 0.999          # Quantity / UnitPrice above this percentile are treated as outliers
N_EVAL = 2000                # test invoices used to evaluate the recommender

# sns.set_theme(style="whitegrid")


def short(text, n=28):
    return text if len(text) <= n else text[: n - 1] + "…"


def label(items):
    return ", ".join(sorted(items))


# %% A. Dataset
df = load_retail()
print(df.shape)
print(df.head())
df.info()

# %% B1. Data quality report (before cleaning)
inv = df["InvoiceNo"].astype(str)
code = df["StockCode"].astype(str)
quality = pd.Series({
    "rows": len(df),
    "exact duplicate rows": int(df.duplicated().sum()),
    "missing Description": int(df["Description"].isna().sum()),
    "missing CustomerID (not needed for rules)": int(df["CustomerID"].isna().sum()),
    "cancelled invoices (InvoiceNo starts with C)": int(inv.str.startswith("C").sum()),
    "Quantity <= 0": int((df["Quantity"] <= 0).sum()),
    "UnitPrice <= 0": int((df["UnitPrice"] <= 0).sum()),
    "non-product rows (POST, DOT, M, BANK CHARGES...)": int((~code.str.match(r"^\d{5}")).sum()),
})
print(quality.to_string())

# %% B2. Outlier detection (boxplots, log scale because the data is very right-skewed)
pos = df[(df["Quantity"] > 0) & (df["UnitPrice"] > 0)]
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
sns.boxplot(y=pos["Quantity"], ax=ax[0])
ax[0].set_yscale("log")
ax[0].set_title("Quantity (log scale)")
sns.boxplot(y=pos["UnitPrice"], ax=ax[1])
ax[1].set_yscale("log")
ax[1].set_title("UnitPrice (log scale)")
plt.tight_layout()
plt.savefig(OUT / "retail_outliers_boxplot.png", dpi=150, bbox_inches="tight")
plt.show()
for c in ["Quantity", "UnitPrice"]:
    q1, q3 = pos[c].quantile([0.25, 0.75])
    iqr = q3 - q1
    n_out = int(((pos[c] < q1 - 1.5 * iqr) | (pos[c] > q3 + 1.5 * iqr)).sum())
    print(f"{c}: {n_out} IQR outliers | {OUTLIER_PCT:.1%} percentile = {pos[c].quantile(OUTLIER_PCT):.1f}")

# %% B3. Cleaning (every step is logged, so you can put the table in the report)
steps = [("raw data", len(df))]


def log(name, d):
    steps.append((name, len(d)))
    return d


df = log("remove duplicates", df.drop_duplicates())
df = log("remove missing Description", df.dropna(subset=["Description"]))
df["InvoiceNo"] = df["InvoiceNo"].astype(str)
df["StockCode"] = df["StockCode"].astype(str)
df = log("remove cancelled invoices", df[~df["InvoiceNo"].str.startswith("C")])
df = log("keep Quantity > 0 and UnitPrice > 0", df[(df["Quantity"] > 0) & (df["UnitPrice"] > 0)])
df = log("remove non-product rows", df[df["StockCode"].str.match(r"^\d{5}")])

q_hi, p_hi = df["Quantity"].quantile(OUTLIER_PCT), df["UnitPrice"].quantile(OUTLIER_PCT)
df = log(f"remove extreme outliers (> {OUTLIER_PCT:.1%} percentile)",
         df[(df["Quantity"] <= q_hi) & (df["UnitPrice"] <= p_hi)])
df = log(f"country = {COUNTRY}", df[df["Country"] == COUNTRY])

# one clean name per product (the same StockCode can appear with slightly different descriptions)
name_of = df.groupby("StockCode")["Description"].agg(lambda s: s.str.strip().mode().iat[0])
df["Item"] = df["StockCode"].map(name_of)

item_counts = df.groupby("Item")["InvoiceNo"].nunique().sort_values(ascending=False)
df = log(f"keep top {TOP_ITEMS} products", df[df["Item"].isin(item_counts.head(TOP_ITEMS).index)])

# %% B4. Encoding: invoices x products table of True/False (the format Apriori needs)
basket = (df.groupby(["InvoiceNo", "Item"])["Quantity"].sum().unstack(fill_value=0) > 0)
basket = basket[basket.sum(axis=1) >= 2]     # one-item invoices cannot produce a rule
steps.append(("invoices with 2+ products (final basket rows)", len(basket)))

print(pd.DataFrame(steps, columns=["step", "rows"]).to_string(index=False))
print("Basket shape (invoices x products):", basket.shape)
print("Scaling, feature selection and class imbalance do not apply to association rules "
      "(no features / no target), so they are not used here.")

# %% G1. Exploration charts
plt.figure(figsize=(9, 5))
item_counts.head(10).sort_values().rename(index=lambda s: short(s, 40)).plot(kind="barh")
plt.title("Top 10 products (number of invoices)")
plt.tight_layout()
plt.savefig(OUT / "retail_top_products.png", dpi=150, bbox_inches="tight")
plt.show()

plt.figure(figsize=(6, 4))
sns.histplot(basket.sum(axis=1), bins=30)
plt.title("Number of products per invoice")
plt.xlabel("Distinct products")
plt.savefig(OUT / "retail_items_per_invoice.png", dpi=150, bbox_inches="tight")
plt.show()

# %% C. Split the INVOICES 80/20 (rules are learned on train, checked on test)
train_b, test_b = train_test_split(basket, test_size=0.2, random_state=RANDOM_STATE)
print("train invoices:", len(train_b), "| test invoices:", len(test_b))

# %% Mining: frequent itemsets -> association rules (train only)
t0 = time.time()
if ALGORITHM == "fpgrowth":
    from mlxtend.frequent_patterns import fpgrowth
    freq = fpgrowth(train_b, min_support=MIN_SUPPORT, use_colnames=True, max_len=MAX_LEN)
else:
    freq = apriori(train_b, min_support=MIN_SUPPORT, use_colnames=True, max_len=MAX_LEN)
print(f"{ALGORITHM}: {len(freq)} frequent itemsets in {time.time() - t0:.1f}s")

try:   # newer mlxtend versions need num_itemsets
    rules = association_rules(freq, num_itemsets=len(train_b), metric="lift", min_threshold=MIN_LIFT)
except TypeError:
    rules = association_rules(freq, metric="lift", min_threshold=MIN_LIFT)
rules = rules[rules["confidence"] >= MIN_CONFIDENCE]
rules = rules.sort_values(["lift", "confidence"], ascending=False).reset_index(drop=True)
rules["rule"] = rules["antecedents"].apply(label) + "  ->  " + rules["consequents"].apply(label)
print("Rules after filtering (confidence >= %.2f, lift >= %.2f): %d" % (MIN_CONFIDENCE, MIN_LIFT, len(rules)))
if rules.empty:
    raise SystemExit("No rules found. Lower MIN_SUPPORT / MIN_CONFIDENCE or raise TOP_ITEMS.")

# %% F. Metrics: Support, Confidence, Lift
cols = [c for c in ["support", "confidence", "lift", "leverage", "conviction"] if c in rules.columns]
print(rules[cols].describe().round(3))
print("\nTop 10 rules by lift:")
print(rules[["rule", "support", "confidence", "lift"]].head(10).round(3).to_string(index=False))
rules[["rule"] + cols].to_csv(OUT / "retail_rules.csv", index=False)

# %% G2. Visualizations of the rules
plt.figure(figsize=(7, 5))
sc = plt.scatter(rules["support"], rules["confidence"], c=rules["lift"], cmap="viridis", alpha=0.75)
plt.colorbar(sc, label="Lift")
plt.xlabel("Support")
plt.ylabel("Confidence")
plt.title("Rules: support vs confidence (colour = lift)")
plt.savefig(OUT / "retail_rules_scatter.png", dpi=150, bbox_inches="tight")
plt.show()

top = rules.head(10).copy()
top["rule_short"] = top["rule"].apply(lambda s: short(s, 70))
top.sort_values("lift").plot(x="rule_short", y="lift", kind="barh", legend=False, figsize=(11, 5),
                             title="Top 10 rules by lift")
plt.ylabel("")
plt.tight_layout()
plt.savefig(OUT / "retail_top_rules.png", dpi=150, bbox_inches="tight")
plt.show()

single = rules[(rules["antecedents"].apply(len) == 1) & (rules["consequents"].apply(len) == 1)].copy()
if len(single) >= 4:
    single["a"] = single["antecedents"].apply(lambda s: short(next(iter(s)), 24))
    single["c"] = single["consequents"].apply(lambda s: short(next(iter(s)), 24))
    keep = single.groupby("a")["lift"].max().nlargest(12).index
    pivot = single[single["a"].isin(keep)].pivot_table(index="a", columns="c", values="lift")
    pivot = pivot.loc[:, pivot.notna().sum().nlargest(12).index]
    plt.figure(figsize=(11, 6))
    sns.heatmap(pivot, annot=True, fmt=".1f", cmap="YlGnBu", cbar_kws={"label": "Lift"})
    plt.title("Lift between products (rows = bought, columns = recommended)")
    plt.xlabel("")
    plt.ylabel("")
    plt.tight_layout()
    plt.savefig(OUT / "retail_lift_heatmap.png", dpi=150, bbox_inches="tight")
    plt.show()


# %% D. Recommendation function = "predict new values" for association rules
def recommend(items, rules_df=rules, n=5):
    """Given the products in a basket, return up to n products to recommend (highest lift first)."""
    items = set(items)
    cand = rules_df[rules_df["antecedents"].apply(lambda a: a.issubset(items))]
    recs = []
    for _, r in cand.sort_values(["lift", "confidence"], ascending=False).iterrows():
        for c in sorted(r["consequents"]):
            if c not in items and c not in recs:
                recs.append(c)
        if len(recs) >= n:
            break
    return recs[:n]


# New baskets. Replace the product names with any names from basket.columns.
NEW_BASKETS = [
    sorted(rules.loc[0, "antecedents"]),                       # basket taken from the strongest rule
    sorted(rules.loc[min(5, len(rules) - 1), "antecedents"]),  # another rule
    [item_counts.index[0], item_counts.index[1]],              # two best sellers
]
for b in NEW_BASKETS:
    print("\nCustomer bought :", b)
    print("We recommend    :", recommend(b))

# %% E. Predicted vs actual: hide one product of each test invoice and try to predict it
rng = np.random.default_rng(RANDOM_STATE)
test_sample = test_b[test_b.sum(axis=1) >= 2]
test_sample = test_sample.sample(n=min(N_EVAL, len(test_sample)), random_state=RANDOM_STATE)
popular = train_b.mean().sort_values(ascending=False).index.tolist()   # baseline: best sellers
KS = [1, 3, 5, 10]

rows = []
for _, row in test_sample.iterrows():
    items = row.index[row.values].tolist()
    hidden = items[rng.integers(len(items))]                  # the "actual" product
    given = [i for i in items if i != hidden]
    recs = recommend(given, n=max(KS))                         # the "predicted" products
    base = [p for p in popular if p not in given][:max(KS)]
    rows.append({"given": given, "actual": hidden, "predicted": recs, "baseline": base})
ev = pd.DataFrame(rows)

hit_rules = {k: np.mean([a in p[:k] for a, p in zip(ev["actual"], ev["predicted"])]) for k in KS}
hit_base = {k: np.mean([a in p[:k] for a, p in zip(ev["actual"], ev["baseline"])]) for k in KS}
coverage = np.mean([len(p) > 0 for p in ev["predicted"]])
print(f"Test invoices evaluated: {len(ev)} | invoices where the rules gave a recommendation: {coverage:.1%}")
print(pd.DataFrame({"rules": hit_rules, "best-sellers baseline": hit_base}).rename_axis("top-K").round(3))

examples = pd.DataFrame({
    "bought (shown)": ev["given"].apply(lambda g: short(" | ".join(g[:3]), 60)),
    "actual hidden product": ev["actual"],
    "predicted": ev["predicted"].apply(lambda p: " | ".join(p[:3])),
    "hit@3": [a in p[:3] for a, p in zip(ev["actual"], ev["predicted"])],
}).head(10)
print(examples.to_string(index=False))
examples.to_csv(OUT / "retail_predicted_vs_actual.csv", index=False)

plot_df = pd.DataFrame({"Rules (our recommender)": hit_rules, "Best-sellers baseline": hit_base})
plot_df.plot(kind="bar", rot=0, figsize=(7, 4), title="Hit-rate@K on test invoices (actual vs predicted)")
plt.xlabel("K (number of recommended products)")
plt.ylabel("Hit-rate")
plt.savefig(OUT / "retail_hit_rate.png", dpi=150, bbox_inches="tight")
plt.show()