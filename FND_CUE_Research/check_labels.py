"""Check what the labels mean and how much the subreddit / domain leaks the label.

Run in the folder with the original TSVs:  python check_labels.py
Paste the whole output back.
"""
import pandas as pd

L2, L6 = "2_way_label", "6_way_label"
df = pd.read_csv("multimodal_train.tsv", sep="\t")

print("columns:", df.columns.tolist())
print(f"\nrows: {len(df)}")
print(f"\n{L2} counts:\n{df[L2].value_counts().to_string()}")

if L6 in df.columns:
    print(f"\n{L2} (rows) vs {L6} (columns):")
    print(pd.crosstab(df[L2], df[L6]).to_string())

if "subreddit" in df.columns:
    print(f"\nShare of {L2}==1 inside well-known subreddits (satire and edited-image subs should be one value, ordinary photo subs the other):")
    probe = ["theonion", "photoshopbattles", "fakehistoryporn", "pareidolia", "mildlyinteresting", "pics", "nottheonion", "usnews", "neutralnews"]
    sub = df[df["subreddit"].isin(probe)].groupby("subreddit")[L2].agg(["mean", "size"])
    print(sub.round(3).to_string() if len(sub) else "  none of the probe subreddits found")

print("\nHow much does the group alone determine the label? (1.0 = fully, 0.5 = not at all)")
for c in ["subreddit", "domain", "author"]:
    if c in df.columns:
        g = df.groupby(c)[L2]
        top = g.agg(lambda s: s.value_counts(normalize=True).iloc[0])
        w = g.size()
        print(f"  {c:<10} weighted purity {(top * w).sum() / w.sum():.3f} | groups: {len(w)}")

for name in ["multimodal_validate", "multimodal_test_public"]:
    d = pd.read_csv(f"{name}.tsv", sep="\t", usecols=["id"])
    print(f"\n{name}: {len(d)} rows")